"""CPU-only reproduction of navigation-independent RGB-D VIO delivery.

The image/depth joins, mask binding, frontend threads, mapper thread, feature
tracking and PnP are production code. Events delay only consumers; no estimated
pose is substituted. Source/device clocks advance with real monotonic time.
"""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

from attue.live_mapping import MappingWorker, MAX_STEP_S
from attue.live_sensor import LiveSensorHub
from attue.live_session import Navigation
from test_live_mapping import BINDING, H, W, MOUNT
from test_perception import BBOX, target


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = ("attue/live_frontend.py", "attue/live_session.py", "attue/live_mapping.py")


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in SOURCE_FILES}


def wait_until(predicate, timeout=3., description="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.002)
    raise AssertionError("timed out waiting for " + description)


def row(result):
    if result is None:
        return None
    return dict(generation=result.camera_generation, cap=result.cap, epoch=result.epoch,
                exposure=result.depth_exposure_s, published=result.published_at,
                pose=result.pose, quality=result.quality, reason=result.reason,
                inliers=result.inliers, source=result.source)


class Trace:
    def __init__(self):
        self.rows = []
        self.lock = threading.Lock()

    def emit(self, name, **fields):
        with self.lock:
            self.rows.append((name, fields))


class GraphProbe:
    """Any graph lifecycle or submission call violates this live-mode contract."""
    def __init__(self):
        self.calls = []

    def forbidden(self, name):
        self.calls.append(name)
        raise AssertionError("graphless navigation called graph." + name)

    def start(self):
        return self.forbidden("start")

    def poll(self):
        return self.forbidden("poll")

    def submit(self, packet, result):
        return self.forbidden("submit")

    def latest_snapshot(self):
        return self.forbidden("latest_snapshot")

    def close(self):
        return self.forbidden("close")


class StationaryWheels:
    def motion(self, left, right):
        if left != 0 or right != 0:
            raise ValueError("fixture supplies measured standstill only")
        return 0., 0.


def stationary_since(wheels, start, end, model, **_):
    rows = [r for r in wheels if start - .15 <= r[0] <= end]
    if (not rows or rows[0][0] > start or end - rows[-1][0] > .15
            or any(not r[3] or r[1] != 0 or r[2] != 0 for r in rows)
            or any(b[0] - a[0] > .30 for a, b in zip(rows, rows[1:]))):
        raise ValueError("unobserved wheel interval")
    return (0., 0., 0.), (0., 0.)


class DeliveryRig:
    """Production Navigation.start owns all worker startup and shutdown."""
    period = .09

    def __init__(self, folder):
        self.hub = LiveSensorHub(MOUNT)
        self.hub.calibration(BINDING)
        self.hub.operator(None)
        self.log = Trace()
        self.worker = MappingWorker(MOUNT, visual_only=True)
        self.graph = GraphProbe()
        self.nav = Navigation(self.hub, MOUNT, self.log, folder, mapper=self.worker,
                              graph=self.graph, wheel_model=StationaryWheels(),
                              motion_since=stationary_since)
        self.lock = threading.Lock()
        self.publications, self.processed, self.emitted = [], [], {}
        self.publication_pairs, self.navigation_pairs = [], []
        self.publication_pair_failures, self.publication_history_failures = [], []
        self.navigation_history_failures = []
        self.arm, self.entered, self.release = (threading.Event() for _ in range(3))
        self.process_key = None
        self.process_entered, self.process_release = threading.Event(), threading.Event()
        self.view_done = threading.Event()
        self.view_calls = []
        self.last_source = None
        self.texture = cv2.GaussianBlur(
            np.random.default_rng(23).integers(0, 256, (H, W), dtype=np.uint8),
            (3, 3), .7)
        self.depth = np.full((H, W), 2000, np.uint16)
        left, top, right, bottom = np.rint(np.asarray(BBOX) * [W, H, W, H]).astype(int)
        self.depth[top:bottom, left:right] = 1400
        self.person_pixels = (slice(top, bottom), slice(left, right))
        publication = getattr(self.worker, "publication", None)
        if callable(publication):
            def observed_publication():
                packet, result, history = publication()
                if threading.current_thread() is self.nav.thread and result is not None:
                    with self.lock:
                        if not self.navigation_pairs or self.navigation_pairs[-1][1] is not result:
                            self.navigation_pairs.append((packet, result))
                            if not self.valid_history(result, history):
                                self.navigation_history_failures.append(row(result))
                return packet, result, history
            self.worker.publication = observed_publication
        process = self.worker.mapper.process

        def actual_process(packet):
            if (packet.camera_generation, packet.cap) == self.process_key:
                self.process_entered.set()
                if not self.process_release.wait(4.):
                    raise RuntimeError("test failed to release real mapper processing")
            result = process(packet)
            with self.lock:
                self.processed.append((packet, result))
            return result

        self.worker.mapper.process = actual_process
        observe = self.nav.current.observe

        def delayed_view(*args, **kwargs):
            if self.arm.is_set() and not self.entered.is_set():
                self.entered.set()
                if not self.release.wait(4.):
                    raise RuntimeError("test failed to release navigation consumer")
            result = observe(*args, **kwargs)
            self.view_calls.append(args[0].cap)
            self.view_done.set()
            return result

        self.nav.current.observe = delayed_view

    def start(self):
        self.nav.start()

        def published():
            publication = getattr(self.worker, "publication", None)
            if publication is not None:
                packet, result, history = publication()
                if result is not None:
                    if not self.valid_pair(packet, result):
                        self.publication_pair_failures.append(row(result))
                    if not self.valid_history(result, history):
                        self.publication_history_failures.append(row(result))
                    with self.lock:
                        self.publication_pairs.append((packet, result))
            else:
                result = self.worker.latest()
            if result is not None:
                with self.lock:
                    self.publications.append(result)
            self.nav.frontend.updated.set()

        self.worker.set_on_ready(published)
        return self

    def emit(self, cap, *, generation=1, known_masks=True, pace=True):
        if pace and self.last_source is not None:
            time.sleep(max(0., self.last_source + self.period - time.monotonic()))
        stamp = time.monotonic()
        self.last_source = stamp
        # Each CAP carries a new immutable image allocation. This textured plane
        # is stationary; the independently moving person region is masked.
        image = cv2.cvtColor(self.texture, cv2.COLOR_GRAY2BGR)
        image[self.person_pixels] = 18 + cap % 17
        image.flags.writeable = False
        depth = self.depth.copy()
        depth.flags.writeable = False
        self.emitted[generation, cap] = (stamp, image, depth, known_masks)
        self.hub.wheel(dict(timestamp=stamp, left_rpm=0, right_rpm=0), accepted=True)
        self.hub.infrared(None, stamp)
        self.hub.image(cap, stamp, generation, image)
        if known_masks:
            event = target(cap, stamp)
            self.hub.target(event["target"], event["candidates"])
        before = self.nav.frontend.statistics().raw_received
        clocks = dict(capture_generation=generation, source_monotonic=stamp,
                      color_capture_monotonic=stamp, depth_capture_monotonic=stamp + .0002,
                      timestamp_source="color:global,depth:global",
                      color_device_us=round(stamp * 1e6), depth_device_us=round(stamp * 1e6) + 200)
        self.hub.depth(stamp, generation, depth, clocks)
        wait_until(lambda:self.nav.frontend.statistics().raw_received > before,
                   description=f"ingest generation {generation} CAP {cap}")
        return stamp

    def result(self, cap, generation=1):
        wait_until(lambda: self.worker.latest() is not None and
                   (self.worker.latest().camera_generation, self.worker.latest().cap) == (generation, cap),
                   description=f"mapper generation {generation} CAP {cap}")
        return self.worker.latest()

    def warmup(self):
        self.emit(1)
        first = self.result(1)
        self.emit(2)
        second = self.result(2)
        if second.pose is None or second.inliers < 25:
            raise AssertionError("real PnP fixture failed to track: " + str(row(second)))
        wait_until(lambda: 2 in self.view_calls, description="production CurrentView.observe")
        return first, second

    def valid_pair(self, packet, result):
        key = result.camera_generation, result.cap
        source = self.emitted.get(key)
        return (packet is not None and (packet.camera_generation, packet.cap) == key
            and source is not None and packet.image is source[1] and packet.depth_mm is source[2]
            and packet.color_exposure_s == result.color_exposure_s == source[0]
            and packet.depth_exposure_s == result.depth_exposure_s == source[0] + .0002
            and packet.color_device_us == result.color_device_us == round(source[0] * 1e6)
            and packet.depth_device_us == result.depth_device_us == round(source[0] * 1e6) + 200)

    @staticmethod
    def valid_history(result, history):
        return (bool(history) and history[-1] is result and len(history) <= 64
            and all((item.camera_generation, item.epoch) == (result.camera_generation, result.epoch)
                    for item in history)
            and all(a.cap < b.cap and a.color_exposure_s < b.color_exposure_s
                    and a.depth_exposure_s < b.depth_exposure_s for a, b in zip(history, history[1:])))

    def navigation_consumed(self, cap, generation=1):
        visual = self.nav.visual
        with self.lock:
            return (visual is not None and (visual.camera_generation, visual.cap) == (generation, cap)
                    and any(result is visual for _, result in self.navigation_pairs))

    def assert_pairing(self):
        with self.lock:
            pairs = tuple(self.navigation_pairs)
        return [dict(result=row(result), packet_cap=getattr(packet, "cap", None))
                for packet, result in pairs if not self.valid_pair(packet, result)]

    def close(self):
        self.process_release.set()
        self.release.set()
        self.nav.close()


@contextmanager
def rig():
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix="vio-independent-") as folder:
        instance = DeliveryRig(folder)
        try:
            yield instance.start()
        finally:
            instance.close()
            cv2.setNumThreads(old_threads)


def audit_navigation_stall():
    """Return evidence even when the independence assertions fail on baseline."""
    with rig() as r:
        first, tracking = r.warmup()
        r.arm.set()
        r.emit(3)
        wait_until(r.entered.is_set, description="Event-held Navigation.step / CurrentView")
        before = r.worker.latest()
        blocked_at = time.monotonic()
        for cap in range(4, 11):
            r.emit(cap)
        # Give the real mapper a normal single-frame processing allowance while
        # navigation remains blocked. Exposure clocks are never fast-forwarded.
        time.sleep(.06)
        blocked_until = time.monotonic()
        with r.lock:
            during = [p for p in r.publications if blocked_at <= p.published_at <= blocked_until]
        blocked_latest = r.worker.latest()
        pending = vars(r.worker.statistics())
        frontend = vars(r.nav.frontend.statistics())
        r.release.set()
        after = r.result(10)
        wait_until(lambda:r.navigation_consumed(10),
                   description="navigation consumes completion")
        with r.lock:
            processed = list(r.processed)
            published = list(r.publications)
        stamps = [packet.color_exposure_s for packet, _ in processed
                  if packet.camera_generation == 1]
        gaps = [b-a for a, b in zip(stamps, stamps[1:])]
        emitted = [v[0] for v in r.emitted.values()]
        source_gaps = [b-a for a, b in zip(emitted, emitted[1:])]
        return dict(source_hashes=source_hashes(), scenario="blocked_current_view_real_rgbd_pnp",
            clock="time.monotonic for hub, RGB, depth, mapping and navigation",
            source_period_s=r.period, max_source_gap_s=max(source_gaps),
            blocked_wall_s=blocked_until-blocked_at,
            first=row(first), initial_tracking=row(tracking), before_block=row(before),
            blocked_latest=row(blocked_latest), after_resume=row(after),
            publications_during_block=[row(p) for p in during],
            all_publications=[row(p) for p in published],
            processed_caps=[p.cap for p, _ in processed], max_mapper_input_gap_s=max(gaps),
            mapper_statistics_while_blocked=pending, frontend_statistics_while_blocked=frontend,
            known_mask_inputs=all(p.person_boxes == (tuple(BBOX),) for p, _ in processed),
            atomic_publication_supported=hasattr(r.worker,"publication"),
            publication_pair_failures=list(r.publication_pair_failures),
            publication_history_failures=list(r.publication_history_failures),
            navigation_history_failures=list(r.navigation_history_failures),
            navigation_consumed=row(r.nav.visual),
            graph_disabled=r.nav.graph is False, graph_calls=r.graph.calls,
            pairing_failures=r.assert_pairing(), navigation_error=repr(r.nav.error) if r.nav.error else None,
            worker_error=r.worker.error,
            independent=(len(during) >= 4 and all(p.pose is not None and p.epoch == before.epoch for p in during)
                         and after.pose is not None and after.epoch == before.epoch
                         and max(gaps) <= MAX_STEP_S))


def audit_bounded_inbox_and_resets():
    """Backlog loss and real source silence must still create new pose epochs."""
    with rig() as r:
        _, tracking = r.warmup()
        r.arm.set()
        r.emit(3)
        wait_until(r.entered.is_set, description="navigation held for inbox/generation audit")
        r.process_key = (1, 4)
        r.emit(4)
        wait_until(r.process_entered.is_set, description="independently dispatched real mapper CAP 4")
        for cap in range(5, 9):
            r.emit(cap)
        wait_until(lambda:r.worker.statistics().pending is not None and
                   r.worker.statistics().pending[:2] == (1, 8),
                   description="single latest pending CAP 8")
        backlog = vars(r.worker.statistics())
        r.process_release.set()
        backlog_reset = r.result(8)
        r.emit(9)
        recovered = r.result(9)

        # Let a real old-generation operation finish after new-generation raw
        # frames have already been accepted. Its actual pose must be suppressed.
        r.process_key = (1, 10)
        r.process_entered.clear()
        r.process_release.clear()
        r.emit(10)
        wait_until(r.process_entered.is_set, description="old-generation in-flight real PnP")
        r.emit(11)
        r.emit(12)
        r.emit(1, generation=2)
        r.emit(2, generation=2)
        wait_until(lambda:r.worker.statistics().pending is not None and
                   r.worker.statistics().pending[:2] == (2, 2),
                   description="new generation supersedes pending input")
        generation_accepted_at = time.monotonic()
        prior_result_cleared = r.worker.latest() is None
        generation_pending = vars(r.worker.statistics())
        r.process_release.set()
        generation_reset = r.result(2, generation=2)
        r.emit(3, generation=2)
        generation_tracking = r.result(3, generation=2)
        r.release.set()
        wait_until(lambda:r.navigation_consumed(3, generation=2),
                   description="navigation pairs new-generation pose with exact image/depth")

        # A physically missing input interval is actual elapsed wall time,
        # measured with the same clock; do not alter packet clock fields.
        time.sleep(MAX_STEP_S + .06)
        r.emit(4, generation=2)
        silence_reset = r.result(4, generation=2)
        r.emit(5, generation=2)
        silence_recovered = r.result(5, generation=2)
        with r.lock:
            processed = list(r.processed)
            publications = list(r.publications)
        source_by_key = {key: value[0] for key, value in r.emitted.items()}
        actual_backlog_gap = source_by_key[1, 8] - source_by_key[1, 4]
        actual_silence_gap = source_by_key[2, 4] - source_by_key[2, 3]
        stale_published = [row(p) for p in publications if p.camera_generation == 1
                           and p.published_at >= generation_accepted_at]
        return dict(source_hashes=source_hashes(), scenario="bounded_latest_true_gap_generation_and_pairing",
            backlog_statistics=backlog, actual_backlog_input_gap_s=actual_backlog_gap,
            backlog_reset=row(backlog_reset), backlog_recovered=row(recovered),
            initial_tracking=row(tracking), generation_pending_statistics=generation_pending,
            prior_generation_result_cleared=prior_result_cleared,
            generation_reset=row(generation_reset), generation_tracking=row(generation_tracking),
            stale_generation_publications=stale_published,
            silence_input_gap_s=actual_silence_gap, silence_reset=row(silence_reset),
            silence_recovered=row(silence_recovered), final_statistics=vars(r.worker.statistics()),
            processed_keys=[[p.camera_generation, p.cap] for p, _ in processed],
            publication_pairs=[[p.camera_generation, p.cap, o.camera_generation, o.cap]
                               for p, o in r.publication_pairs],
            navigation_pairs=[[p.camera_generation, p.cap, o.camera_generation, o.cap]
                              for p, o in r.navigation_pairs],
            graph_disabled=r.nav.graph is False, graph_calls=r.graph.calls,
            pairing_failures=r.assert_pairing(),
            publication_pair_failures=list(r.publication_pair_failures),
            publication_history_failures=list(r.publication_history_failures),
            navigation_history_failures=list(r.navigation_history_failures),
            known_mask_inputs=all(p.person_boxes == (tuple(BBOX),) for p, _ in processed),
            navigation_error=repr(r.nav.error) if r.nav.error else None, worker_error=r.worker.error)


def reset_checks(report):
    """Named checks shared by the unittest and the saved command-line audit."""
    return dict(
        latest_pending=tuple(report["backlog_statistics"]["pending"][:2]) == (1, 8),
        one_inflight=tuple(report["backlog_statistics"]["inflight"][:2]) == (1, 4),
        overwritten_not_queued=report["backlog_statistics"]["overwritten"] >= 3,
        actual_backlog_gap=report["actual_backlog_input_gap_s"] > MAX_STEP_S,
        backlog_reset=(report["backlog_reset"]["pose"] is None and
                       report["backlog_reset"]["epoch"] > report["initial_tracking"]["epoch"]),
        backlog_recovers=report["backlog_recovered"]["pose"] is not None,
        prior_generation_cleared=report["prior_generation_result_cleared"],
        generation_reset=(report["generation_reset"]["pose"] is None and
                          report["generation_reset"]["epoch"] > report["backlog_reset"]["epoch"]),
        generation_recovers=report["generation_tracking"]["pose"] is not None,
        in_flight_old_generation_rejected=report["final_statistics"]["rejected_results"] >= 1,
        no_stale_generation_published=not report["stale_generation_publications"],
        actual_source_silence=report["silence_input_gap_s"] > MAX_STEP_S,
        source_silence_resets=(report["silence_reset"]["pose"] is None and
                              report["silence_reset"]["epoch"] > report["generation_tracking"]["epoch"]),
        source_silence_recovers=report["silence_recovered"]["pose"] is not None,
        known_masks=report["known_mask_inputs"],
        no_worker_error=report["worker_error"] is None,
        no_navigation_error=report["navigation_error"] is None,
        no_stale_navigation_pairing=not report["pairing_failures"],
        new_generation_consumed=[2, 3, 2, 3] in report["navigation_pairs"],
        graph_disabled=report["graph_disabled"],
        no_graph_calls=not report["graph_calls"],
        exact_atomic_packet_result=not report["publication_pair_failures"],
        history_contains_only_current_epoch=not report["publication_history_failures"],
        navigation_received_consistent_history=not report["navigation_history_failures"],
        unique_processed_inputs=len(report["processed_keys"]) == len(set(map(tuple,report["processed_keys"]))),
    )


class IndependentDeliveryTests(unittest.TestCase):
    def test_current_view_stall_keeps_real_visual_pnp_epoch_continuous(self):
        report = audit_navigation_stall()
        self.assertLess(report["max_source_gap_s"], .20, report)
        self.assertTrue(report["known_mask_inputs"], report)
        self.assertIsNone(report["worker_error"], report)
        self.assertIsNone(report["navigation_error"], report)
        self.assertFalse(report["pairing_failures"], report)
        self.assertTrue(report["atomic_publication_supported"], report)
        self.assertFalse(report["publication_pair_failures"], report)
        self.assertFalse(report["publication_history_failures"], report)
        self.assertFalse(report["navigation_history_failures"], report)
        self.assertEqual((report["navigation_consumed"]["generation"],
                          report["navigation_consumed"]["cap"]), (1, 10), report)
        self.assertTrue(report["graph_disabled"], report)
        self.assertFalse(report["graph_calls"], report)
        self.assertTrue(report["independent"], report)

    def test_latest_inbox_real_loss_and_generation_reset_without_stale_frame_pairing(self):
        report = audit_bounded_inbox_and_resets()
        for name, passed in reset_checks(report).items():
            with self.subTest(check=name):
                self.assertTrue(passed, report)


if __name__ == "__main__":
    unittest.main()
