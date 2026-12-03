"""Real RGB-D PnP checks for a bounded bridge-plus-latest mapper mailbox."""
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import threading
import time
import unittest

import cv2
import numpy as np

from attue.live_mapping import MappingInput, MappingWorker, MAX_STEP_S
from test_live_mapping import BINDING, H, W, MOUNT
from test_perception import BBOX
from test_vio_independent_delivery import wait_until, row


ROOT = Path(__file__).resolve().parents[1]


def source_hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ("attue/live_mapping.py", "attue/live_frontend.py", "attue/live_session.py")}


class BridgeRig:
    """Only Event waits wrap the actual production feature extraction and PnP."""
    period = 1./30

    def __init__(self):
        options=dict(visual_only=True)
        if "bridge_pending" in inspect.signature(MappingWorker).parameters:
            options["bridge_pending"]=True
        self.worker = MappingWorker(MOUNT, **options)
        self.processed, self.publications, self.publication_errors = [], [], []
        self.packets, self.gates = {}, {}
        self.lock = threading.Lock()
        self.last_source = None
        self.texture = cv2.GaussianBlur(
            np.random.default_rng(23).integers(0,256,(H,W),dtype=np.uint8),(3,3),.7)
        self.depth = np.full((H,W),2000,np.uint16)
        x,y,r,b = np.rint(np.asarray(BBOX)*[W,H,W,H]).astype(int)
        self.region = (slice(y,b),slice(x,r))
        self.depth[self.region] = 1400
        self.depth.flags.writeable = False
        actual = self.worker.mapper.process

        def process(packet):
            gate = self.gates.get((packet.camera_generation,packet.cap))
            if gate is not None:
                gate[0].set()
                if not gate[1].wait(5.):
                    raise RuntimeError("bridge test did not release processing gate")
            result = actual(packet)
            with self.lock:
                self.processed.append((packet,result))
            return result

        self.worker.mapper.process = process
        self.worker.set_on_ready(self._published)

    def _published(self):
        packet,result,history = self.worker.publication()
        if result is not None:
            with self.lock:
                self.publications.append(result)
                source = self.packets.get((result.camera_generation,result.cap))
                if (packet is not source or packet.color_exposure_s != result.color_exposure_s
                        or packet.depth_exposure_s != result.depth_exposure_s
                        or len(history)>64):
                    self.publication_errors.append(row(result))

    def start(self):
        self.worker.start()
        return self

    def gate(self,cap,generation=1):
        pair = threading.Event(),threading.Event()
        self.gates[generation,cap] = pair
        return pair

    def packet(self,cap,*,generation=1,stamp=None,device_us=None):
        if stamp is None:
            if self.last_source is not None:
                time.sleep(max(0.,self.last_source+self.period-time.monotonic()))
            stamp = time.monotonic()
        self.last_source = stamp
        image = cv2.cvtColor(self.texture,cv2.COLOR_GRAY2BGR)
        image[self.region] = 18+cap%17
        image.flags.writeable = False
        device_us = round(stamp*1e6) if device_us is None else device_us
        packet = MappingInput(cap,generation,device_us,device_us+200,stamp,stamp+.0002,
                              image,self.depth,BINDING,(tuple(BBOX),),hub_ready_s=time.monotonic())
        self.packets[generation,cap] = packet
        return packet

    def emit(self,cap,**kwargs):
        packet = self.packet(cap,**kwargs)
        if not self.worker.submit(packet):
            raise AssertionError("fixture input unexpectedly rejected")
        return packet

    def result(self,cap,generation=1):
        wait_until(lambda:self.worker.latest() is not None and
                   (self.worker.latest().camera_generation,self.worker.latest().cap)==(generation,cap),
                   description=f"published generation {generation} CAP {cap}")
        return self.worker.latest()

    def warmup(self):
        self.emit(1)
        self.result(1)
        self.emit(2)
        result = self.result(2)
        if result.pose is None or result.inliers<25:
            raise AssertionError("texture fixture did not produce real PnP tracking")
        return result

    def close(self):
        for _,release in self.gates.values():
            release.set()
        self.worker.close()


@contextmanager
def rig():
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    instance = BridgeRig()
    try:
        yield instance.start()
    finally:
        instance.close()
        cv2.setNumThreads(previous)


def audit_bridge_stall():
    with rig() as r:
        tracking = r.warmup()
        held,release = r.gate(3)
        final_entered,final_release = r.gate(20)
        third = r.emit(3)
        wait_until(held.is_set,description="actual mapper CAP3 held by Event")
        blocked_at = time.monotonic()
        producer_errors = []

        def produce():
            try:
                for cap in range(4,21):
                    r.emit(cap)
            except Exception as exc:
                producer_errors.append(repr(exc))

        producer = threading.Thread(target=produce,name="synthetic-rgbd-30hz",daemon=True)
        producer.start()
        producer.join(2.)
        if producer.is_alive() or producer_errors:
            raise AssertionError("30Hz source producer failed: "+repr(producer_errors))
        blocked_until = time.monotonic()
        backlog = vars(r.worker.statistics())
        release.set()
        wait_until(final_entered.is_set,description="latest CAP20 entered real mapper")
        packet,visible,history = r.worker.publication()
        with r.lock:
            intermediate = [(p,o) for p,o in r.processed if 3<p.cap<20]
            visible_callbacks = [p.cap for p in r.publications]
        while_final_held = dict(publication=row(visible),packet_cap=packet.cap if packet else None,
                                history_caps=[p.cap for p in history],callback_caps=visible_callbacks,
                                statistics=vars(r.worker.statistics()),
                                processed_bridge_caps=[p.cap for p,_ in intermediate])
        final_release.set()
        after = r.result(20)
        with r.lock:
            processed = list(r.processed)
            publications = list(r.publications)
        source_stamps = [p.color_exposure_s for p in r.packets.values()]
        source_gaps = [b-a for a,b in zip(source_stamps,source_stamps[1:])]
        mapper_gaps = [b.color_exposure_s-a.color_exposure_s
                       for (a,_),(b,_) in zip(processed,processed[1:])]
        return dict(scenario="30hz_source_mapper_event_567ms",source_hashes=source_hashes(),
            clock="time.monotonic host source, matching device microseconds",source_hz=30,
            blocked_wall_s=blocked_until-blocked_at,latest_gap_from_held_s=
            r.packets[1,20].color_exposure_s-third.color_exposure_s,
            max_source_gap_s=max(source_gaps),max_processed_gap_s=max(mapper_gaps),
            initial_tracking=row(tracking),after=row(after),
            processed=[dict(**row(o),input_device_us=p.color_device_us) for p,o in processed],
            publications=[row(p) for p in publications],while_final_held=while_final_held,
            backlog_statistics=backlog,final_statistics=vars(r.worker.statistics()),
            mailbox_bound_checks=mailbox_checks([backlog],r.packets),
            publication_pairing_errors=list(r.publication_errors),worker_error=r.worker.error,
            kept_epoch=(after.pose is not None and after.epoch==tracking.epoch),
            bridge_hidden=(visible is not None and visible.cap==3 and
                           all(cap not in visible_callbacks for cap in while_final_held["processed_bridge_caps"])))


def audit_gap_policy(*,held_to_latest,bridge_host_s=None,bridge_device_s=None):
    """Replay individually timed real frame exposures around the 350ms gates.

    Planned host exposures are waited for on the wall clock. Device offsets may
    differ by 2ms in the boundary cases; RGB/depth remain exact registered pairs.
    No pose or vision result is replaced.
    """
    with rig() as r:
        tracking=r.warmup()
        entered,release=r.gate(3)
        final_entered,final_release=r.gate(5)
        base=r.emit(3)
        wait_until(entered.is_set,description="gap-policy real mapper gate")
        if bridge_host_s is not None:
            time.sleep(max(0.,base.color_exposure_s+bridge_host_s-time.monotonic()))
            r.emit(4,stamp=base.color_exposure_s+bridge_host_s,
                   device_us=base.color_device_us+round(bridge_device_s*1e6))
        time.sleep(max(0.,base.color_exposure_s+held_to_latest-time.monotonic()))
        r.emit(5,stamp=base.color_exposure_s+held_to_latest,
               device_us=base.color_device_us+round(held_to_latest*1e6))
        pending=vars(r.worker.statistics())
        release.set()
        wait_until(final_entered.is_set,description="gap-policy latest selected")
        _,visible,history=r.worker.publication()
        with r.lock:
            bridges=[p.cap for p,_ in r.processed if 3<p.cap<5]
        final_release.set()
        after=r.result(5)
        return dict(held_to_latest_s=held_to_latest,bridge_host_s=bridge_host_s,
            bridge_device_s=bridge_device_s,pending_statistics=pending,
            initial_tracking=row(tracking),after=row(after),bridge_processed_caps=bridges,
            publication_while_latest_held=row(visible),history_caps=[p.cap for p in history],
            processed=[row(o) for _,o in r.processed],
            publication_pairing_errors=list(r.publication_errors),worker_error=r.worker.error)


def audit_short_latest_and_long_reset():
    """30Hz live source stays bounded for short and unbridgeable long stalls."""
    reports={}
    for name,final_cap in (("short",9),("over_700ms",28)):
        with rig() as r:
            tracking=r.warmup()
            entered,release=r.gate(3)
            final_entered,final_release=r.gate(final_cap)
            base=r.emit(3)
            wait_until(entered.is_set,description=name+" mapper gate")
            bounds=[]
            for cap in range(4,final_cap+1):
                r.emit(cap)
                bounds.append(vars(r.worker.statistics()))
            release.set()
            wait_until(final_entered.is_set,description=name+" latest selected")
            _,visible,_=r.worker.publication()
            with r.lock:
                bridges=[p.cap for p,_ in r.processed if 3<p.cap<final_cap]
            final_release.set()
            after=r.result(final_cap)
            reports[name]=dict(initial_tracking=row(tracking),after=row(after),
                held_to_latest_s=r.packets[1,final_cap].color_exposure_s-base.color_exposure_s,
                processed_caps=[p.cap for p,_ in r.processed],bridge_processed_caps=bridges,
                publication_while_latest_held=row(visible),statistics_samples=bounds,
                mailbox_bound_checks=mailbox_checks(bounds,r.packets),
                publication_pairing_errors=list(r.publication_errors),worker_error=r.worker.error)
    return reports


def audit_generation_isolation():
    with rig() as r:
        tracking=r.warmup()
        entered,release=r.gate(3)
        r.emit(3)
        wait_until(entered.is_set,description="old-generation in-flight PnP")
        for cap in range(4,20):
            r.emit(cap)
        r.emit(1,generation=2)
        r.emit(2,generation=2)
        packet,visible,history=r.worker.publication()
        cleared=packet is None and visible is None and not history
        changed_at=time.monotonic()
        pending=vars(r.worker.statistics())
        release.set()
        reset=r.result(2,generation=2)
        r.emit(3,generation=2)
        recovered=r.result(3,generation=2)
        with r.lock:
            stale=[row(p) for p in r.publications if p.camera_generation==1 and p.published_at>=changed_at]
            old_bridge=[p.cap for p,_ in r.processed if p.camera_generation==1 and p.cap>3]
        return dict(initial_tracking=row(tracking),generation_reset=row(reset),recovered=row(recovered),
            cleared_publication=cleared,pending_statistics=pending,old_generation_bridges=old_bridge,
            stale_generation_publications=stale,final_statistics=vars(r.worker.statistics()),
            publication_pairing_errors=list(r.publication_errors),worker_error=r.worker.error)


def audit_additional_cases():
    policy={}
    for name,host,device in (("both_349ms",.349,.349),
                             ("host_351ms_device_349ms",.351,.349),
                             ("host_349ms_device_351ms",.349,.351)):
        policy[name]=audit_gap_policy(held_to_latest=.60,bridge_host_s=host,bridge_device_s=device)
    policy["missing_bridge"]=audit_gap_policy(held_to_latest=.60)
    return dict(clock_boundaries=policy,live_stall_lengths=audit_short_latest_and_long_reset(),
                generation=audit_generation_isolation())


def mailbox_checks(samples,packets):
    """The public snapshot exposes only one bridge slot plus one latest slot."""
    bounds=True
    clocks=True
    for snapshot in samples:
        pending=snapshot.get("pending")
        bridge=snapshot.get("bridge_pending")
        inflight=snapshot.get("inflight")
        bounds &= ("bridge_pending" in snapshot and
                   (pending is None or len(pending)==3) and
                   (bridge is None or len(bridge)==3))
        if bridge is not None:
            bounds &= pending is not None and bridge[:2] != pending[:2]
            if inflight is not None:
                base=packets[tuple(inflight[:2])]
                kept=packets[tuple(bridge[:2])]
                clocks &= (base.camera_generation==kept.camera_generation and base.cap<kept.cap and
                    0<(kept.color_device_us-base.color_device_us)*1e-6<=MAX_STEP_S and
                    0<(kept.depth_device_us-base.depth_device_us)*1e-6<=MAX_STEP_S and
                    0<kept.color_exposure_s-base.color_exposure_s<=MAX_STEP_S and
                    0<kept.depth_exposure_s-base.depth_exposure_s<=MAX_STEP_S)
    return dict(max_one_bridge_plus_one_latest=bool(bounds),
                kept_bridge_within_all_four_source_clocks=bool(clocks))


def additional_checks(report):
    cases=report["clock_boundaries"]
    short=report["live_stall_lengths"]["short"]
    long=report["live_stall_lengths"]["over_700ms"]
    gen=report["generation"]
    both=cases["both_349ms"]
    checks=dict(
        both_clocks_within_350ms_bridge=(both["after"]["pose"] is not None and
            both["after"]["epoch"]==both["initial_tracking"]["epoch"] and both["bridge_processed_caps"]==[4]),
        short_uses_latest_directly=(not short["bridge_processed_caps"] and short["after"]["pose"] is not None
            and short["after"]["epoch"]==short["initial_tracking"]["epoch"]),
        true_over_700ms_gap=long["held_to_latest_s"]>.70,
        over_700ms_resets=(long["after"]["pose"] is None and
            long["after"]["epoch"]>long["initial_tracking"]["epoch"]),
        generation_clears_publication=gen["cleared_publication"],
        generation_discards_old_bridge=not gen["old_generation_bridges"],
        generation_rejects_old_inflight=gen["final_statistics"]["rejected_results"]>=1,
        generation_no_stale_publication=not gen["stale_generation_publications"],
        generation_resets=(gen["generation_reset"]["pose"] is None and
            gen["generation_reset"]["epoch"]>gen["initial_tracking"]["epoch"]),
        generation_recovers_real_pnp=gen["recovered"]["pose"] is not None and gen["recovered"]["inliers"]>=25)
    for name,case in report["live_stall_lengths"].items():
        for check,passed in case["mailbox_bound_checks"].items():
            checks[name+"_"+check]=passed
    for name in ("host_351ms_device_349ms","host_349ms_device_351ms","missing_bridge"):
        case=cases[name]
        checks[name+"_resets"]=(not case["bridge_processed_caps"] and case["after"]["pose"] is None
            and case["after"]["epoch"]>case["initial_tracking"]["epoch"])
    for name,case in list(cases.items())+list(report["live_stall_lengths"].items())+[("generation",gen)]:
        checks[name+"_pairing"]=not case["publication_pairing_errors"]
        checks[name+"_no_error"]=case["worker_error"] is None
        if "publication_while_latest_held" in case:
            checks[name+"_bridge_not_fresh"]=case["publication_while_latest_held"]["cap"]==3
    return checks


class BridgeMailboxTests(unittest.TestCase):
    def test_real_30hz_pnp_bridges_bounded_half_second_mapper_stall(self):
        report = audit_bridge_stall()
        self.assertLess(report["max_source_gap_s"],.10,report)
        self.assertGreater(report["latest_gap_from_held_s"],MAX_STEP_S,report)
        self.assertTrue(report["kept_epoch"],report)
        self.assertTrue(report["while_final_held"]["processed_bridge_caps"],report)
        self.assertTrue(report["bridge_hidden"],report)
        self.assertEqual(report["while_final_held"]["statistics"]["bridged"],1,report)
        self.assertEqual(len(report["while_final_held"]["processed_bridge_caps"]),1,report)
        for name,passed in report["mailbox_bound_checks"].items():
            with self.subTest(check=name):
                self.assertTrue(passed,report)
        self.assertLessEqual(report["max_processed_gap_s"],MAX_STEP_S,report)
        self.assertFalse(report["publication_pairing_errors"],report)
        self.assertIsNone(report["worker_error"],report)

    def test_independent_clock_limits_true_loss_latest_only_and_generation(self):
        report=audit_additional_cases()
        for name,passed in additional_checks(report).items():
            with self.subTest(check=name):
                self.assertTrue(passed,report)


if __name__=="__main__":
    unittest.main()
