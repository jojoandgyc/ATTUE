"""Exercise ATTUE's real target, planning and wheel-write gates with a memory motor."""
import sys
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from attue.live_control import Executor
from attue.live_mapping import MappingResult, ORIGIN
from attue.live_sensor import LiveSensorHub
from attue.live_session import Navigation
from attue.perception import GRID_SHAPE, RESOLUTION
from test_live_pipeline import Clock, DelayedMapper, LEGACY, Motor, Trace
from test_perception import W, H, MOUNT, binding, target


@unittest.skipUnless((LEGACY / "continuous_follow/navigation_runtime.py").is_file(),
                     "uses the board's wheel model and intent type")
class ActiveSearchPipelineTest(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(LEGACY))
        try:
            from continuous_follow.navigation_runtime import WheelModel, motion_since
            from continuous_follow.types import MotionIntent
        finally:
            sys.path.remove(str(LEGACY))
        self.clock = Clock()
        self.hub = LiveSensorHub(MOUNT, self.clock)
        self.hub.calibration(binding())
        self.hub.operator(None)
        self.mapper = DelayedMapper()
        self.log = Trace()
        self.nav = Navigation(self.hub, MOUNT, self.log, ".", mapper=self.mapper, graph=False, clock=self.clock)
        self.nav.planner.warmup(ORIGIN, RESOLUTION)
        self.motor = Motor(self.clock)
        cfg = SimpleNamespace(max_rpm=80, acceleration_rpm_s=80, deceleration_rpm_s=120)
        self.ctl = Executor(self.motor, WheelModel(.816814, 1., 1., 80), cfg,
                            self.nav, self.log, threading.Event(), MotionIntent, motion_since, clock=self.clock)
        self.motor.guard = self.ctl.guard
        self.image = np.zeros((H, W), np.uint8)
        self.depth = np.full((H, W), 2200, np.uint16)
        self.grid = np.zeros(GRID_SHAPE, np.int8)
        self.last_seen = None
        self.cap = 0
        self.mapping_epoch = 1

    def cycle(self, center=None, *, infrared=None, callback=True, map_updated=True, feedback=(0, 0)):
        self.cap += 1
        t = self.clock()
        us = round(t * 1e6)
        timing = dict(capture_generation=1, source_monotonic=t, color_capture_monotonic=t,
                      depth_capture_monotonic=t, timestamp_source="color:global,depth:global",
                      color_device_us=us, depth_device_us=us)
        self.hub.image(self.cap, t, 1, self.image)
        self.hub.depth(t, 1, self.depth, timing)
        self.hub.infrared(infrared, t)
        if callback:
            event = target(self.cap, t)
            person = event["target"]
            if center is None:
                person.update(last_seen_at=self.last_seen, detected=False, status="searching",
                              bbox=None, reason="no_real_detection")
                self.hub.target(person, [])
            else:
                self.last_seen = t
                box = [center - .08, .2, center + .08, .8]
                person["bbox"] = box
                event["candidates"][0]["bbox"] = box
                self.hub.target(person, event["candidates"])
                self.hub.range(dict(capture_id=self.cap, session_id=1, binding=3, sampled_at=t,
                                    roi_timestamp=t, source_bbox=box, longitudinal_qualified=True,
                                    distance_m=2.2))
        if map_updated:
            # Completed poses are synthetic in this fixture, but use the real
            # mapper result contract consumed by the local-frame declaration.
            self.mapper.result = MappingResult(self.cap, 1, self.mapping_epoch, us, us, t, t, t, (0.,0.,0.),
                (0.,0.,0.), "tracking", "estimated", 60, .1, .1, self.grid, self.grid,
                np.zeros(GRID_SHAPE, bool))
        self.nav.step()
        self.ctl.history.append((t, *feedback, True))
        self.ctl.tick()
        self.clock.tick += 1
        return self.motor.pair

    def test_exit_each_side_searches_that_side_and_reacquires(self):
        for center in (.15, .85):
            with self.subTest(center=center):
                self.cycle(.50)
                self.cycle(center)
                left, right = self.cycle()
                self.assertLess(left * right, 0)
                self.assertEqual(left < right, center < .5)
                self.assertEqual(self.motor.commands[-1].behavior, "SEARCH")
                self.assertEqual(self.motor.commands[-1].session_id, 1)
                self.assertGreater(min(self.cycle(.5)), 0)
                self.assertEqual(self.motor.commands[-1].behavior, "FOLLOW")

    def test_write_revalidates_loss_and_new_map_before_wheels(self):
        self.cycle(.15)
        self.cycle()
        route = self.nav.route
        intent = self.motor.commands[-1]
        self.assertEqual(intent.behavior, "SEARCH")
        self.ctl.pending = route
        self.hub.operator("gesture_paused")
        with self.assertRaises(RuntimeError):
            self.ctl.guard(intent)
        self.assertEqual(self.cycle(), (0, 0))
        self.hub.operator(None)
        self.cycle(.15)
        self.cycle()
        self.ctl.pending = self.nav.route
        current_intent = self.motor.commands[-1]
        # A newer episode can have the very same owner and turn direction.
        self.assertNotEqual(route.plan.search_anchor, self.ctl.pending.plan.search_anchor)
        self.ctl.pending = route
        with self.assertRaises(RuntimeError):
            self.ctl.guard(current_intent)
        self.ctl.pending = None
        self.assertEqual(self.cycle(infrared="front_ir"), (0, 0))

    def test_centered_departure_keeps_side_until_a_real_new_sighting(self):
        self.cycle(.50)
        left, right = self.cycle()
        self.assertLess(left, right)
        self.grid[88,31] = 1
        left, right = self.cycle()
        self.assertLessEqual(left, right)
        self.cycle(.50)
        left, right = self.cycle()
        self.assertGreater(left, right)
        self.grid.fill(1)
        self.assertEqual(self.cycle(), (0, 0))

    def test_frozen_map_and_stale_detector_cannot_renew_the_search_action_budget(self):
        self.cycle(.85)
        self.assertNotEqual(self.cycle(), (0, 0))
        for _ in range(8):
            pair = self.cycle(map_updated=False)
        self.assertNotEqual(pair,(0,0))
        for _ in range(160):
            pair = self.cycle(map_updated=False)
        self.assertEqual(pair, (0, 0))
        self.cycle(.85)
        for _ in range(160):
            pair = self.cycle(callback=False)
        self.assertEqual(pair, (0, 0))
        self.cycle(.85)
        for _ in range(160):
            pair = self.cycle()
        self.assertEqual(pair, (0, 0))
        self.assertGreater(min(self.cycle(.50)), 0)
