"""Metric results arriving during grid/pose work reach the same checked motor cycle."""
import threading
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from attue.live_frontend import LiveFrontend
from attue.live_handoff import CurrentView
from attue.live_mapping import MappingInput, MappingResult, ORIGIN
from attue.live_sensor import Person
from attue.perception import GRID_SHAPE, RESOLUTION
import test_active_search_pipeline as pipeline
from test_perception import BBOX, H, MOUNT, W, binding, target


class LateMetricHandoffTest(unittest.TestCase):
    def test_thread_handoff_interval_is_scoped_to_the_board_session(self):
        from attue.live_board import observation_thread_scheduling
        previous = sys.getswitchinterval()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            with observation_thread_scheduling():
                self.assertAlmostEqual(sys.getswitchinterval(), .001)
                raise RuntimeError("closed")
        self.assertAlmostEqual(sys.getswitchinterval(), previous)

    def test_take_people_does_not_consume_a_new_frame_or_hide_a_failure(self):
        hub = Mock()
        frontend = LiveFrontend(hub, MOUNT, Mock())
        frame = object()
        person = Person(5, 1, 10., 10.1, (1, 3, 5), (3., 0.), "valid", (), 10.1, None)
        with frontend.lock:
            frontend.frames.append(frame)
            frontend.people[(1, 5)] = person
            frontend.updated.set()
        self.assertEqual(frontend.take_people(), (person,))
        self.assertEqual(frontend.take_people(), ())
        self.assertEqual(tuple(frontend.frames), (frame,))
        self.assertTrue(frontend.updated.is_set())
        frontend.error = ValueError("metric projection failed")
        with self.assertRaisesRegex(RuntimeError, "perception frontend failed"):
            frontend.take_people()
        self.assertEqual(tuple(frontend.frames), (frame,))

    def setup_inflight(self, *, foreign=False, distance=2.2):
        f = pipeline.ActiveSearchPipelineTest()
        f.setUp()
        f.cycle(.5)
        f.clock.tick = 7
        stamp = 10.2
        cap = 100
        f.depth.fill(round(distance*1000))
        f.hub.image(cap, stamp, 1, f.image)
        f.hub.depth(stamp, 1, f.depth, dict(capture_generation=1, source_monotonic=stamp,
                    color_capture_monotonic=stamp, depth_capture_monotonic=stamp,
                    color_device_us=10200000, depth_device_us=10200000,
                    timestamp_source="color:global,depth:global"))
        event = target(cap, stamp)
        box = [.35, .2, .65, .8]
        event["target"]["bbox"] = box
        event["candidates"][0]["bbox"] = box
        if foreign:
            event["target"]["binding"] = 4
            event["target"]["track_id"] = 7
            event["candidates"][0]["track_id"] = 7
        f.hub.target(event["target"], event["candidates"])
        f.hub.range(dict(capture_id=cap, sampled_at=stamp, roi_timestamp=stamp,
                         session_id=1, binding=event["target"]["binding"],
                         source_bbox=box, longitudinal_qualified=True, distance_m=distance))
        f.hub.infrared(None, f.clock())
        grid = np.zeros(GRID_SHAPE, np.int8)
        dynamic = np.zeros_like(grid, bool)
        f.mapper.result = MappingResult(cap, 1, 1, 10200000, 10200000, stamp, stamp, 10.3,
                         (0., 0., 0.), (0., 0., 0.), "tracking", "simulated", 80, .1, None,
                         grid, grid.copy(), dynamic)
        packet = MappingInput(103, 1, 10300000, 10300000, 10.3, 10.3,
                              f.image, f.depth, binding(), (), prepared_layers=(
                                  grid, grid.copy(), dynamic, np.empty((0,3))))
        front = LiveFrontend(f.hub, MOUNT, f.log, f.clock)
        front.frames.append(packet)
        f.nav.frontend = front
        f.nav.current = CurrentView(MOUNT, f.ctl.model, f.ctl.motion_since, f.clock)
        readings = [(10.15+i*.05, 0., 0., True) for i in range(5)]
        f.nav.wheels.extend(readings)
        f.ctl.history.extend(readings)
        return f, front

    def deliver_during_pose(self, f, front, during=None):
        entered, delivered = threading.Event(), threading.Event()
        failure = []
        def worker():
            if not entered.wait(2.):
                failure.append("no pose callback")
                return
            try:
                front._people()
                if during:
                    during()
            except BaseException as exc:
                failure.append(exc)
            finally:
                delivered.set()
        thread = threading.Thread(target=worker)
        thread.start()
        original = f.nav.current.observe
        def overlap(*args, **kwargs):
            result = original(*args, **kwargs)
            entered.set()
            self.assertTrue(delivered.wait(2.))
            return result
        try:
            with patch.object(f.nav.current, "observe", side_effect=overlap):
                f.nav.step()
        finally:
            entered.set()
            delivered.set()
            thread.join(2.)
        self.assertFalse(thread.is_alive())
        self.assertFalse(failure)
        f.ctl.tick()
        return f.motor.pair

    def test_late_metric_is_used_without_waiting_for_next_grid_or_renewing_source(self):
        f, front = self.setup_inflight()
        pair = self.deliver_during_pose(f, front)
        self.assertGreater(max(pair), 0)
        plan = f.nav.route.plan
        self.assertEqual(plan.cap, 103)
        self.assertAlmostEqual(plan.map_stamp, 10.3)
        self.assertAlmostEqual(plan.target_stamp, 10.2)
        self.assertLessEqual(plan.valid_until, 10.55+1e-9)
        self.assertEqual(front.take_people(), ())

    def test_pause_and_new_identity_during_projection_still_govern_same_cycle(self):
        f, front = self.setup_inflight()
        self.assertEqual(self.deliver_during_pose(f, front,
                         during=lambda: f.hub.operator("gesture_paused")), (0, 0))
        self.assertEqual(f.motor.commands[-1].reason, "gesture_paused")
        f, front = self.setup_inflight(foreign=True)
        pair = self.deliver_during_pose(f, front)
        self.assertGreater(max(pair), 0)
        self.assertEqual(f.nav.route.plan.target_id, (1, 4, 7))
        self.assertAlmostEqual(f.nav.route.plan.target_stamp, 10.2)

    def test_replaced_owner_cannot_borrow_the_result_completed_for_previous_person(self):
        f, front = self.setup_inflight()
        def change_owner():
            stamp = 10.3
            f.hub.image(104, stamp, 1, f.image)
            event = target(104, stamp)
            event["target"].update(binding=4, track_id=7)
            event["candidates"][0]["track_id"] = 7
            f.hub.target(event["target"], event["candidates"])
        self.assertEqual(self.deliver_during_pose(f, front, during=change_owner), (0, 0))
        self.assertEqual(f.motor.commands[-1].reason, "owner_or_camera_changed")

    def test_frame_arriving_during_pose_preparation_stays_queued(self):
        f, front = self.setup_inflight()
        next_frame = object()
        def enqueue_next_frame():
            with front.lock:
                front.frames.append(next_frame)
                front.updated.set()
        self.assertGreater(max(self.deliver_during_pose(f, front, during=enqueue_next_frame)), 0)
        self.assertEqual(front.poll().frames, (next_frame,))

    def test_new_measurement_at_follow_distance_replaces_the_older_forward_request(self):
        f, front = self.setup_inflight(distance=1.4)
        self.assertGreater(max(f.motor.pair), 0)
        self.assertEqual(self.deliver_during_pose(f, front), (0, 0))
        self.assertAlmostEqual(f.nav.route.plan.target_stamp, 10.2)
        self.assertEqual(f.nav.route.plan.reason, "following_distance")

    def test_new_measured_contact_cannot_be_hidden_by_a_ready_metric(self):
        f, front = self.setup_inflight()
        frame = front.frames[-1]
        column = int(np.floor((1.10-ORIGIN[0])/RESOLUTION))
        row = int(np.floor(-ORIGIN[1]/RESOLUTION))
        frame.prepared_layers[0][row-2:row+2,column] = 1
        frame.prepared_layers[1][row-2:row+2,column] = 1
        self.assertEqual(self.deliver_during_pose(f, front), (0, 0))
        self.assertTrue(f.motor.commands[-1].stop)
