"""Bounded late-mask admission through real sensor/frontend/mapper threads."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
from pathlib import Path
import threading
import time
import unittest

import cv2
import numpy as np

from attue.live_frontend import LiveFrontend
from attue.live_mapping import MappingWorker
from attue.live_sensor import LiveSensorHub
from test_live_mapping import BINDING,H,W,MOUNT
from test_perception import BBOX,target
from test_vio_independent_delivery import Trace,wait_until,row


ROOT=Path(__file__).resolve().parents[1]


def source_hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ("attue/live_sensor.py","attue/live_frontend.py","attue/live_mapping.py")}


class LateVisualRig:
    def __init__(self):
        self.hub=LiveSensorHub(MOUNT)
        self.hub.calibration(dict(BINDING,depth_profile=dict(BINDING["depth_profile"],fps=30)))
        self.hub.operator(None)
        self.worker=MappingWorker(MOUNT,visual_only=True)
        self.visuals=[]
        self.lock=threading.Lock()
        self.sources={}
        self.texture=cv2.GaussianBlur(np.random.default_rng(23).integers(0,256,(H,W),dtype=np.uint8),(3,3),.7)
        self.depth=np.full((H,W),2000,np.uint16)
        self.depth.flags.writeable=False
        def visual(packet):
            with self.lock:
                self.visuals.append((time.monotonic(),packet))
            return self.worker.submit(packet)
        self.front=LiveFrontend(self.hub,MOUNT,Trace(),raw_fanout=True,on_visual=visual)

    def start(self):
        self.worker.start()
        self.front.start()
        return self

    def image(self,cap,stamp,gen=1):
        image=cv2.cvtColor(self.texture,cv2.COLOR_GRAY2BGR)
        image.flags.writeable=False
        self.hub.image(cap,stamp,gen,image)
        self.sources[gen,cap]=(stamp,image,self.depth)
        return image

    def frame(self,cap,*,gen=1,stamp=None,masks=False):
        stamp=time.monotonic() if stamp is None else stamp
        self.image(cap,stamp,gen)
        if masks:
            self.person(cap,stamp)
        device=round(stamp*1e6)
        self.hub.imu(gen,"gyro",1,device,stamp,"system",time.monotonic(),(.1,.2,.3))
        clocks=dict(capture_generation=gen,source_monotonic=stamp,
            color_capture_monotonic=stamp,depth_capture_monotonic=stamp+.0002,
            timestamp_source="color:global,depth:global",color_device_us=device,depth_device_us=device+200)
        count=self.front.statistics().raw_received
        self.hub.depth(stamp,gen,self.depth,clocks)
        wait_until(lambda:self.front.statistics().raw_received>count,description="raw RGBD ingest")
        return stamp

    def person(self,cap,stamp,*,empty=False):
        event=target(cap,stamp)
        if empty:
            event["target"].update(detected=False,status="searching",bbox=None,reason="no_real_detection")
            event["candidates"]=[]
        self.hub.target(event["target"],event["candidates"])
        return time.monotonic()

    def grid(self,cap,gen=1):
        wait_until(lambda:self.front.peek_ready()[0] is not None and
                   (self.front.peek_ready()[0].camera_generation,self.front.peek_ready()[0].cap)==(gen,cap),
                   description="real current-depth projection")
        return self.front.peek_ready()[0]

    def count(self):
        with self.lock:
            return len(self.visuals)

    def close(self):
        self.front.close()
        self.worker.close()


@contextmanager
def rig(*,start=True):
    previous=cv2.getNumThreads()
    cv2.setNumThreads(1)
    instance=LateVisualRig()
    try:
        yield instance.start() if start else instance
    finally:
        instance.close()
        cv2.setNumThreads(previous)


def packet_preserved(original,late):
    fields=("cap","camera_generation","color_device_us","depth_device_us","color_exposure_s",
            "depth_exposure_s","gyro_samples","hub_ready_s","capture_source_s")
    return (all(getattr(original,name,None)==getattr(late,name,None) for name in fields)
            and original.image is late.image and original.depth_mm is late.depth_mm
            and original.binding is late.binding)


def audit_same_cap_late():
    with rig() as r:
        stamp=r.frame(1)
        before=r.count()
        time.sleep(.015)
        target_at=r.person(1,stamp)
        grid=r.grid(1)
        deadline=time.monotonic()+.18
        while r.count()==0 and time.monotonic()<deadline:
            time.sleep(.002)
        r.person(1,stamp)
        time.sleep(.025)
        with r.lock:
            visuals=list(r.visuals)
        latest=r.worker.latest()
        late=visuals[0][1] if visuals else None
        return dict(scenario="same_cap_late_detection_real_hub_frontend",source_hashes=source_hashes(),
            prior_visual_count=before,visual_count=len(visuals),raw_received=r.front.statistics().raw_received,
            grids_prepared=r.front.statistics().prepared,grid_mask_unknown=grid.person_boxes is None,
            grid_before_target=grid.grid_finished_s<=target_at,
            grid_started_before_target=grid.grid_started_s<=target_at,
            grid_latency_s=grid.grid_finished_s-grid.hub_ready_s,
            late_dispatch_delay_s=visuals[0][0]-grid.hub_ready_s if visuals else None,
            target_arrival_delay_s=target_at-grid.hub_ready_s,
            original_source_key=getattr(grid,"capture_source_s",None),expected_source_key=stamp,
            original_gyro_count=len(grid.gyro_samples),
            late_mask=late.person_boxes if late else None,
            preserved_original_packet=packet_preserved(grid,late) if late else False,
            mapper=row(latest),frontend_error=repr(r.front.error) if r.front.error else None,
            worker_error=r.worker.error,
            passed=(before==0 and len(visuals)==1 and r.front.statistics().prepared==1
                    and grid.person_boxes is None and late is not None
                    and late.person_boxes==(tuple(BBOX),) and packet_preserved(grid,late)
                    and getattr(grid,"capture_source_s",None)==stamp
                    and visuals[0][0]-grid.hub_ready_s<=.100))


def raw_packet(r,cap,stamp=10.5,gen=1):
    r.image(cap,stamp,gen)
    device=round(stamp*1e6)
    clocks=dict(capture_generation=gen,source_monotonic=stamp,
        color_capture_monotonic=stamp,depth_capture_monotonic=stamp+.0002,
        timestamp_source="color:global,depth:global",color_device_us=device,depth_device_us=device+200)
    r.hub.depth(stamp,gen,r.depth,clocks)
    packet=r.hub.take_frame()
    if packet is None:
        raise AssertionError("fixture failed to join registered raw RGBD")
    return packet


def audit_hub_causal_selection():
    checks={}
    with rig(start=False) as r:
        packet=raw_packet(r,5)
        visual_for=getattr(r.hub,"visual_for",None)
        if visual_for is None:
            return dict(supported=False,checks={"visual_for_available":False})
        checks["unknown_stays_unknown"]=visual_for(packet) is None and packet.person_boxes is None
        checks["missing_original_source_not_guessed"]=visual_for(replace(packet,capture_source_s=None)) is None
        r.image(6,10.499)
        r.person(6,10.499)
        checks["future_cap_rejected"]=visual_for(packet) is None
        r.image(4,10.501)
        r.person(4,10.501)
        checks["future_source_rejected"]=visual_for(packet) is None
        r.image(4,10.249999)
        r.person(4,10.249999)
        checks["over_250ms_rejected"]=visual_for(packet) is None
        r.image(4,10.25)
        r.person(4,10.25)
        before=(tuple(r.hub.images),tuple(r.hub.depths),tuple(r.hub.targets),
                r.hub._mapping,r.hub._last_map,r.hub.frame_ready.is_set(),
                r.hub.people_ready.is_set(),r.hub.visual_ready.is_set())
        selected=visual_for(packet)
        again=visual_for(packet)
        after=(tuple(r.hub.images),tuple(r.hub.depths),tuple(r.hub.targets),
               r.hub._mapping,r.hub._last_map,r.hub.frame_ready.is_set(),
               r.hub.people_ready.is_set(),r.hub.visual_ready.is_set())
        checks["exact_250ms_previous_cap_accepted"]=(selected is not None and selected.person_boxes==(tuple(BBOX),))
        checks["selection_preserves_original_packet"]=selected is not None and packet_preserved(packet,selected)
        checks["selection_read_only"]=before==after and again is not None and packet_preserved(packet,again)
        r.image(1,10.6,2)
        checks["generation_rejected"]=visual_for(packet) is None
    with rig(start=False) as r:
        packet=raw_packet(r,1)
        event=target(1,10.5)
        r.hub.target(event["target"],[dict(track_id=5,bbox=None,ambiguous=False)])
        checks["invalid_candidates_not_empty"]=r.hub.visual_for(packet) is None
        r.hub.target(event["target"],None)
        checks["missing_candidates_not_empty"]=r.hub.visual_for(packet) is None
        r.person(1,10.5,empty=True)
        selected=r.hub.visual_for(packet)
        checks["explicit_completed_empty_is_tuple"]=(selected is not None and selected.person_boxes==())
    # The physical pair's host fit may predate the capture's exact join key.
    with rig(start=False) as r:
        source=10.5
        r.image(5,source)
        device=round(source*1e6)
        clocks=dict(capture_generation=1,source_monotonic=source,
            color_capture_monotonic=source+.003,depth_capture_monotonic=source,
            arrival_monotonic=source+.01,timestamp_source="color:global,depth:global",
            color_device_us=device,depth_device_us=device+200)
        r.hub.depth(source,1,r.depth,clocks)
        packet=r.hub.take_frame()
        if packet is None:
            raise AssertionError("fixture expected accepted independent host clock alignment")
        r.image(4,source-.0001)
        r.person(4,source-.0001)
        selected=r.hub.visual_for(packet)
        checks["capture_join_source_survives_host_fit"]=(packet.capture_source_s==source and
            packet.color_exposure_s<source-.0001 and selected is not None and
            selected.capture_source_s==source and packet_preserved(packet,selected))
    return dict(supported=True,checks=checks)


def visual_keys(r):
    with r.lock:
        return [[p.camera_generation,p.cap] for _,p in r.visuals]


def audit_frontend_admission():
    cases={}
    with rig() as r:
        previous=time.monotonic()-.033
        r.image(1,previous)
        source=r.frame(2)
        time.sleep(.015)
        r.person(1,previous)
        wait_until(lambda:r.count()>0,timeout=.25,description="previous CAP causal mask supplement")
        grid=r.grid(2)
        cases["previous_cap"] = dict(keys=visual_keys(r),grid_mask_unknown=grid.person_boxes is None,
            original_preserved=packet_preserved(grid,r.visuals[0][1]),source_delta_s=source-previous,
            visual_delay_s=r.visuals[0][0]-grid.hub_ready_s)
    with rig() as r:
        source=r.frame(1)
        grid=r.grid(1)
        time.sleep(max(0.,grid.hub_ready_s+.115-time.monotonic()))
        arrived=r.person(1,source)
        time.sleep(.04)
        cases["expired"] = dict(keys=visual_keys(r),arrival_delay_s=arrived-grid.hub_ready_s,
                                 grid_count=r.front.statistics().prepared)
    with rig() as r:
        stamps=[]
        samples=[]
        for cap in range(1,7):
            stamps.append(r.frame(cap))
            samples.append(vars(r.front.statistics()))
        wait_until(lambda:r.front.statistics().late_visual_pending==4,
                   timeout=.08,description="bounded four late visual slots")
        samples.append(vars(r.front.statistics()))
        arrived=r.person(1,stamps[0])
        time.sleep(.06)
        cases["four_packet_limit"] = dict(keys=visual_keys(r),statistics_samples=samples,
            first_to_target_s=arrived-stamps[0],raw_received=r.front.statistics().raw_received)
    with rig() as r:
        source=r.frame(1,masks=True)
        wait_until(lambda:r.count()>0,description="already-known mask immediate dispatch")
        grid=r.grid(1)
        r.person(1,source)
        r.person(1,source)
        # A repeated SDK callback for the exact physical pair is not a new CAP.
        r.hub.image(1,source,1,r.sources[1,1][1])
        device=round(source*1e6)
        r.hub.depth(source,1,r.depth,dict(capture_generation=1,source_monotonic=source,
            color_capture_monotonic=source,depth_capture_monotonic=source+.0002,
            timestamp_source="color:global,depth:global",color_device_us=device,depth_device_us=device+200))
        time.sleep(.035)
        cases["same_source_deduplicated"] = dict(keys=visual_keys(r),
            raw_received=r.front.statistics().raw_received,grids=r.front.statistics().prepared,
            dispatch_delay_s=r.visuals[0][0]-grid.hub_ready_s)
    with rig() as r:
        old=r.frame(1)
        time.sleep(.010)
        r.frame(2,masks=True)
        wait_until(lambda:r.count()>0,description="newer usable CAP accepted")
        r.person(1,old)
        time.sleep(.05)
        cases["no_old_replay_after_newer"] = dict(keys=visual_keys(r))
    with rig() as r:
        old=r.frame(1)
        source=r.frame(1,gen=2)
        r.person(1,old)
        time.sleep(.015)
        before=visual_keys(r)
        r.person(1,source)
        wait_until(lambda:r.count()>0,timeout=.25,description="new-generation late target")
        cases["generation_clears_waiting"] = dict(before=before,keys=visual_keys(r))
    with rig() as r:
        source=r.frame(1)
        before=r.count()
        time.sleep(.015)
        r.person(1,source,empty=True)
        wait_until(lambda:r.count()>0,timeout=.25,description="explicit empty detector evidence")
        cases["empty_detection"] = dict(before=before,keys=visual_keys(r),
            boxes=r.visuals[0][1].person_boxes)
    return cases


def audit_reader_and_publication_deadlines():
    cases={}
    with rig() as r:
        stamp=time.monotonic()
        r.image(1,stamp)
        entered,release=threading.Event(),threading.Event()
        def reader(generation,source):
            entered.set()
            if not release.wait(1.):
                raise RuntimeError("test registered reader gate was not released")
            device=round(source*1e6)
            r.hub.depth(source,generation,r.depth,dict(capture_generation=generation,
                source_monotonic=source,color_capture_monotonic=source,depth_capture_monotonic=source+.0002,
                timestamp_source="color:global,depth:global",color_device_us=device,depth_device_us=device+200))
        r.hub.set_registered_reader(reader)
        first_ready=time.monotonic()
        r.hub.registered(1,stamp)
        try:
            wait_until(entered.is_set,description="real registered reader entered")
            time.sleep(max(0.,first_ready+.075-time.monotonic()))
            r.hub.registered(1,stamp)
            time.sleep(max(0.,first_ready+.090-time.monotonic()))
        finally:
            release.set()
        wait_until(lambda:r.front.statistics().raw_received==1,description="registered read delivered once")
        raw_delivered=time.monotonic()
        time.sleep(max(0.,first_ready+.115-time.monotonic()))
        arrived=r.person(1,stamp)
        grid=r.grid(1)
        time.sleep(.035)
        cases["reader_90ms"] = dict(keys=visual_keys(r),first_registered_at=first_ready,
            original_hub_ready_s=grid.hub_ready_s,reader_delivery_delay_s=raw_delivered-first_ready,
            target_delay_s=arrived-first_ready,grids=r.front.statistics().prepared,
            pending=r.front.statistics().late_visual_pending)
    for close_instead in (False,True):
        with rig() as r:
            source=r.frame(1)
            # Keep a real retry waiting outside the frontend/hub locks, then
            # let its admission condition expire before it acquires publication.
            publish=r.front._visual_publish_lock
            entered=threading.Event()
            actual=r.front._deliver_visual
            def observe_attempt(packet,**kwargs):
                entered.set()
                return actual(packet,**kwargs)
            r.front._deliver_visual=observe_attempt
            publish.acquire()
            closer=None
            try:
                r.person(1,source)
                wait_until(entered.is_set,timeout=.08,description="retry waiting for publication lock")
                grid=r.grid(1)
                if close_instead:
                    closer=threading.Thread(target=r.front.close,name="test-late-frontend-close",daemon=True)
                    closer.start()
                    wait_until(r.front.closed.is_set,description="frontend close invalidates pending retry")
                    pending_at_close=r.front.statistics().late_visual_pending
                else:
                    time.sleep(max(0.,grid.hub_ready_s+.115-time.monotonic()))
            finally:
                publish.release()
            if closer is not None:
                closer.join(1.)
                if closer.is_alive():
                    raise AssertionError("frontend close did not join retry worker")
            time.sleep(.025)
            cases["close_waiting_retry" if close_instead else "publication_lock_deadline"] = dict(
                keys=visual_keys(r),statistics=vars(r.front.statistics()),
                pending_at_close=pending_at_close if close_instead else None,
                closed=r.front.closed.is_set())
    return cases


def late_checks(hub,frontend):
    checks=dict(hub["checks"])
    previous=frontend["previous_cap"]
    expired=frontend["expired"]
    bound=frontend["four_packet_limit"]
    dedup=frontend["same_source_deduplicated"]
    checks.update(previous_cap_causal=(previous["keys"]==[[1,2]] and previous["source_delta_s"]<=.25
        and previous["visual_delay_s"]<=.10 and previous["original_preserved"] and previous["grid_mask_unknown"]),
        after_100ms_expired=(expired["arrival_delay_s"]>.10 and not expired["keys"] and expired["grid_count"]==1),
        max_four_waiting=(0<len(bound["keys"])<=4 and
            all(gen==1 and 3<=cap<=6 for gen,cap in bound["keys"])),
        max_four_public_statistics=(max(p["late_visual_pending"] for p in bound["statistics_samples"])==4
            and all(0<=p["late_visual_pending"]<=4 for p in bound["statistics_samples"])
            and bound["statistics_samples"][-1]["late_visual_overwritten"]>=2),
        bounded_case_within_100ms=bound["first_to_target_s"]<.10,
        exact_source_once=(dedup["keys"]==[[1,1]] and dedup["raw_received"]==1 and dedup["grids"]==1),
        already_known_immediate=dedup["dispatch_delay_s"]<.05,
        never_replay_older_after_newer=frontend["no_old_replay_after_newer"]["keys"]==[[1,2]],
        generation_clears_waiting=(not frontend["generation_clears_waiting"]["before"] and
            frontend["generation_clears_waiting"]["keys"]==[[2,1]]),
        only_explicit_empty_usable=(frontend["empty_detection"]["before"]==0 and
            frontend["empty_detection"]["keys"]==[[1,1]] and frontend["empty_detection"]["boxes"]==()))
    return checks


def deadline_checks(cases):
    reader=cases["reader_90ms"]
    expired=cases["publication_lock_deadline"]
    closed=cases["close_waiting_retry"]
    return dict(registered_reader_really_delayed=reader["reader_delivery_delay_s"]>=.085,
        original_registered_deadline_kept=abs(reader["original_hub_ready_s"]-reader["first_registered_at"])<.010,
        delayed_reader_does_not_extend_window=(reader["target_delay_s"]>.100 and not reader["keys"]
            and reader["grids"]==1 and reader["pending"]==0),
        publication_lock_wait_rechecks_deadline=(not expired["keys"] and
            expired["statistics"]["late_visual_skipped"]>=1 and expired["statistics"]["late_visual_pending"]==0),
        close_clears_pending_retry=(closed["closed"] and closed["pending_at_close"]==0
            and closed["statistics"]["late_visual_pending"]==0 and not closed["keys"]))


class LateVisualTests(unittest.TestCase):
    def test_same_cap_late_mask_only_supplements_vio_and_preserves_depth_packet(self):
        report=audit_same_cap_late()
        self.assertTrue(report["passed"],report)
        self.assertTrue(report["grid_started_before_target"],report)
        self.assertIsNone(report["frontend_error"],report)
        self.assertIsNone(report["worker_error"],report)

    def test_hub_read_only_causal_masks_limits_and_source_key(self):
        report=audit_hub_causal_selection()
        for name,passed in report["checks"].items():
            with self.subTest(check=name):
                self.assertTrue(passed,report)

    def test_frontend_bounded_expiring_deduplicated_and_generation_scoped(self):
        hub=audit_hub_causal_selection()
        frontend=audit_frontend_admission()
        for name,passed in late_checks(hub,frontend).items():
            with self.subTest(check=name):
                self.assertTrue(passed,dict(hub=hub,frontend=frontend))

    def test_registered_reader_and_publication_wait_cannot_extend_deadline(self):
        report=audit_reader_and_publication_deadlines()
        for name,passed in deadline_checks(report).items():
            with self.subTest(check=name):
                self.assertTrue(passed,report)


if __name__=="__main__":
    unittest.main()
