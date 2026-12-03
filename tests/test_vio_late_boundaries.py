"""CPU-only regressions for late-mask arrival, shutdown and mailbox boundaries.

The hub, frontend and mapper mailbox are production code. A controlled
monotonic clock and Events select the interleavings; no vision result is
substituted, and no sensor or motor is opened.
"""
from dataclasses import replace
import threading
import unittest

import numpy as np

from attue.live_frontend import LiveFrontend
from attue.live_mapping import MappingWorker
from attue.live_sensor import LiveSensorHub
from test_live_mapping import BINDING, H, W, MOUNT
from test_perception import BBOX, target


class Clock:
    def __init__(self, value=10.):
        self.value = value

    def __call__(self):
        return self.value


class Log:
    def emit(self, *args, **kwargs):
        pass


class LateVisualBoundaryTests(unittest.TestCase):
    source = 9.9

    @classmethod
    def setUpClass(cls):
        cls.image = np.zeros((H, W, 3), np.uint8)
        cls.depth = np.full((H, W), 2000, np.uint16)
        cls.image.flags.writeable = cls.depth.flags.writeable = False

    def hub(self, clock):
        hub = LiveSensorHub(MOUNT, clock=clock)
        hub.calibration(BINDING)
        hub.image(1, self.source, 1, self.image)
        return hub

    def depth_into(self, hub):
        us = round(self.source * 1e6)
        hub.depth(self.source, 1, self.depth, dict(
            capture_generation=1, source_monotonic=self.source,
            color_capture_monotonic=self.source,
            depth_capture_monotonic=self.source + .0002,
            timestamp_source="color:global,depth:global",
            color_device_us=us, depth_device_us=us + 200))

    def detector_into(self, hub):
        event = target(1, self.source)
        hub.target(event["target"], event["candidates"])

    def evict_registration(self, hub, clock):
        for index in range(1, 25):
            clock.value = 10. + index / 30
            hub.registered(1, self.source + index / 30)
        self.assertNotIn((1, self.source), hub._registered_arrivals)
        self.assertLessEqual(len(hub._registered_arrivals), 24)

    def assert_original_source(self, packet):
        self.assertEqual((packet.camera_generation, packet.cap), (1, 1))
        self.assertEqual(packet.capture_source_s, self.source)
        self.assertEqual(packet.color_exposure_s, self.source)
        self.assertEqual(packet.depth_exposure_s, self.source + .0002)
        self.assertIs(packet.image, self.image)
        self.assertIs(packet.depth_mm, self.depth)

    def test_ingest_cannot_refill_waiting_queue_after_close_clears_it(self):
        clock = Clock()
        hub = self.hub(clock)
        self.depth_into(hub)
        entered, release, close_joining = (threading.Event() for _ in range(3))
        failures, sent = [], []

        def gated_clock():
            entered.set()
            if not release.wait(2.):
                raise TimeoutError("ingest clock gate was not released")
            return clock()

        front = LiveFrontend(hub, MOUNT, Log(), clock=gated_clock,
                             raw_fanout=True, on_visual=sent.append)

        def run(work):
            try:
                work()
            except BaseException as exc:
                failures.append(exc)

        class IngestThread(threading.Thread):
            def join(self, *args, **kwargs):
                # close() reaches join only after it has cleared the queue.
                close_joining.set()
                return super().join(*args, **kwargs)

        ingest = IngestThread(target=lambda: run(front._ingest), daemon=True)
        front.threads.append(ingest)
        closer = threading.Thread(target=lambda: run(front.close), daemon=True)
        ingest.start()
        try:
            self.assertTrue(entered.wait(1.), "ingest did not reach the enqueue gate")
            closer.start()
            self.assertTrue(close_joining.wait(1.), "close did not finish clearing the queue")
            self.assertTrue(front.closed.is_set())
        finally:
            release.set()
            if closer.ident is not None:
                closer.join(2.)
            ingest.join(2.)
        self.assertFalse(ingest.is_alive())
        self.assertFalse(closer.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(sent, [])
        self.assertEqual(len(front._visual_wait), 0)
        self.assertEqual(front.statistics().late_visual_pending, 0)

    def test_evicted_registered_source_cannot_gain_a_new_arrival(self):
        clock = Clock()
        hub = self.hub(clock)
        hub.registered(1, self.source)
        self.evict_registration(hub, clock)
        clock.value = 10.9
        hub.registered(1, self.source)  # A duplicate cannot restore a forgotten timestamp.
        self.assertNotIn((1, self.source), hub._registered_arrivals)
        self.depth_into(hub)
        packet = hub.take_frame()
        self.assertIsNotNone(packet)
        self.assert_original_source(packet)
        self.assertIsNone(packet.hub_ready_s)
        self.assertIsNone(packet.visual_deadline_s)
        self.detector_into(hub)
        self.assertIsNone(hub.visual_for(packet))
        self.assertIsNone(packet.person_boxes)

    def test_inflight_registered_reader_retains_first_arrival_after_eviction(self):
        clock = Clock()
        hub = self.hub(clock)
        entered, release = threading.Event(), threading.Event()
        packets, failures = [], []

        def reader(generation, stamp):
            if (generation, stamp) != (1, self.source):
                raise AssertionError("reader received a different registered source")
            entered.set()
            if not release.wait(2.):
                raise TimeoutError("registered reader gate was not released")
            self.depth_into(hub)

        def read():
            try:
                packets.append(hub.take_frame())
            except BaseException as exc:
                failures.append(exc)

        hub.set_registered_reader(reader)
        hub.registered(1, self.source)
        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        try:
            self.assertTrue(entered.wait(1.), "registered reader did not start")
            self.evict_registration(hub, clock)
            clock.value = 10.9
        finally:
            release.set()
            thread.join(2.)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(len(packets), 1)
        packet = packets[0]
        self.assertIsNotNone(packet)
        self.assert_original_source(packet)
        self.assertEqual(packet.hub_ready_s, 10.)
        self.detector_into(hub)
        self.assertIsNone(hub.visual_for(packet))

    def test_delayed_ingest_cannot_reclassify_expired_late_mask_as_immediate(self):
        clock = Clock()
        hub = self.hub(clock)
        hub.registered(1, self.source)
        self.depth_into(hub)
        clock.value = 10.15
        self.detector_into(hub)
        clock.value = 10.20
        sent = []
        front = LiveFrontend(hub, MOUNT, Log(), clock=clock,
                             raw_fanout=True, on_visual=sent.append)
        try:
            front._ingest()
            front._retry_visual()
            self.assertEqual(sent, [])
            self.assertEqual(front.statistics().raw_received, 1)
            self.assertEqual(front.statistics().late_visual_pending, 0)
            packet = front._pending_grid
            self.assert_original_source(packet)
            self.assertEqual(packet.hub_ready_s, 10.)
            self.assertIsNone(packet.person_boxes)
        finally:
            front.close()

    def test_mask_already_cached_at_registered_arrival_remains_immediate(self):
        clock = Clock(9.99)
        hub = self.hub(clock)
        self.detector_into(hub)
        clock.value = 10.
        hub.registered(1, self.source)
        self.depth_into(hub)
        clock.value = 10.20
        sent = []
        front = LiveFrontend(hub, MOUNT, Log(), clock=clock,
                             raw_fanout=True, on_visual=sent.append)
        try:
            front._ingest()
            self.assertEqual(sent, [])
            front._retry_visual()
            self.assertEqual(len(sent), 1)
            self.assert_original_source(sent[0])
            self.assertEqual(sent[0].person_boxes, (tuple(BBOX),))
            self.assertIsNone(sent[0].visual_deadline_s)
        finally:
            front.close()

    def test_mapper_rechecks_late_deadline_after_frontend_callback_delay(self):
        clock = Clock()
        hub = self.hub(clock)
        hub.registered(1, self.source)
        self.depth_into(hub)
        clock.value = 10.02
        self.detector_into(hub)
        clock.value = 10.05
        worker = MappingWorker(MOUNT, clock=clock, visual_only=True).start()
        received, accepted = [], []

        def delayed_mailbox(packet):
            received.append(packet)
            clock.value = 10.20  # Startup or mailbox contention crosses the original deadline.
            result = worker.submit(packet)
            accepted.append(result)
            return result

        front = LiveFrontend(hub, MOUNT, Log(), clock=clock,
                             raw_fanout=True, on_visual=delayed_mailbox)
        try:
            front._ingest()
            self.assertEqual(received, [])
            front._retry_visual()
            self.assertEqual(len(received), 1)
            self.assert_original_source(received[0])
            self.assertEqual(received[0].hub_ready_s, 10.)
            self.assertEqual(received[0].visual_deadline_s, 10. + .100)
            self.assertEqual(accepted, [False])
            self.assertEqual(worker.statistics().accepted, 0)
            self.assertIsNone(worker.statistics().pending)
            self.assertIsNone(worker.latest())
            self.assertEqual(front.statistics().visual_rejected, 1)
        finally:
            front.close()
            worker.close()

    def test_mapper_rejects_deadline_that_extends_original_arrival_window(self):
        clock = Clock()
        hub = self.hub(clock)
        hub.registered(1, self.source)
        self.depth_into(hub)
        clock.value = 10.02
        self.detector_into(hub)
        packet = hub.take_frame()
        self.assertIsNotNone(packet)
        clock.value = 10.05
        worker = MappingWorker(MOUNT, clock=clock, visual_only=True).start()
        try:
            extended = replace(packet, visual_deadline_s=10.20)
            self.assertFalse(worker.submit(extended))
            self.assertEqual(worker.statistics().accepted, 0)
            self.assertIsNone(worker.statistics().pending)
        finally:
            worker.close()


if __name__ == "__main__":
    unittest.main()
