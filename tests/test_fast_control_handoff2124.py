"""Drive ready frontend observations through the normal executor while route work is delayed.

The source hub, frontend publication caches, Navigation.read, Executor and paired
write guards are real. Only instantaneous raster cells and motor feedback are
deterministic fixtures. No device adapter is started.
"""
from dataclasses import replace
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from attue.live_control import Executor, Route
from attue.live_frontend import LiveFrontend
from attue.live_mapping import MappingResult, ORIGIN
from attue.live_sensor import LiveSensorHub
from attue.live_session import Navigation
from attue.perception import GRID_SHAPE, RESOLUTION
from test_live_pipeline import DelayedMapper, LEGACY, Trace
from test_perception import H, W, MOUNT, binding, target


class Clock:
    def __init__(self):
        self.now = 10.

    def __call__(self):
        return self.now

    def advance(self):
        self.now = round(self.now + .05, 8)


class PairedMemoryMotor:
    def __init__(self, clock):
        self.clock = clock
        self.commands = []
        self.feedback_pair = (0, 0)
        self.confirmed_pair = (0, 0)
        self.guard = None
        self.between_registers = None

    def feedback(self):
        return dict(timestamp=self.clock(), left_rpm=self.feedback_pair[0],
                    right_rpm=self.feedback_pair[1])

    def write(self, intent):
        if not intent.stop:
            self.guard(intent, pair_start=True)
            if self.between_registers:
                callback, self.between_registers = self.between_registers, None
                callback()
            self.guard(intent)
        self.commands.append(intent)
        self.confirmed_pair = (intent.left_rpm, intent.right_rpm)
        return dict(kind="stop" if intent.stop else "speed", dispatched=True,
                    acknowledged=True, completed_at=self.clock(), source="memory_only")


@unittest.skipUnless((LEGACY / "continuous_follow/navigation_runtime.py").is_file(),
                     "requires the board's pure wheel model")
class FastControlHandoffTest(unittest.TestCase):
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
        self.model = WheelModel(.816814, 1., 1., 80)
        self.nav = Navigation(self.hub, MOUNT, self.log, ".", mapper=self.mapper,
                              graph=False, clock=self.clock, wheel_model=self.model,
                              motion_since=motion_since)
        self.frontend = LiveFrontend(self.hub, MOUNT, self.log, self.clock)
        self.frontend.wheel_model = self.model
        self.nav.frontend = self.frontend
        self.nav.start_continuation()
        self.addCleanup(self.nav._continuations.close)
        self.frontend.on_ready = self.nav._queue_continuation
        self.motor = PairedMemoryMotor(self.clock)
        cfg = SimpleNamespace(max_rpm=80, acceleration_rpm_s=80,
                              deceleration_rpm_s=120)
        self.ctl = Executor(self.motor, self.model, cfg, self.nav, self.log,
                            threading.Event(), MotionIntent, motion_since, clock=self.clock)
        self.motor.guard = self.ctl.guard
        self.image = np.zeros((H, W), np.uint8)
        self.grid = np.zeros(GRID_SHAPE, np.int8)
        self.cap = 0
        self.generation = 1
        self.last_seen = None
        self.ctl.feedback()
        self.offer()
        stamp = self.clock()
        self.mapper.result = MappingResult(self.cap, self.generation, 1, int(stamp*1e6),
            int(stamp*1e6), stamp, stamp, stamp, (0., 0., 0.), (0., 0., 0.),
            "tracking", "test_pair", 60, .1, .1, self.grid.copy(), self.grid.copy(),
            np.zeros(GRID_SHAPE, bool))
        self.nav.step()
        self.base = self.nav.route
        self.assertIsNotNone(self.base)
        self.assertEqual(self.base.plan.action, "straight")

    def offer(self, *, raw=True, metric=True, distance=2.2, target_detected=True,
              owner=(1, 3, 5), infrared=None, cells=None, wait=True,
              box=(.42, .2, .58, .8), publish_range=True):
        """Publish independent ready caches exactly as the two frontend workers do."""
        self.cap += 1
        now = self.clock()
        self.hub.image(self.cap, now, self.generation, self.image)
        if raw:
            clocks = dict(capture_generation=self.generation, source_monotonic=now,
                color_capture_monotonic=now, depth_capture_monotonic=now,
                timestamp_source="color:global,depth:global",
                color_device_us=round(now*1e6), depth_device_us=round(now*1e6))
            self.hub.depth(now, self.generation,
                           np.full((H, W), round(distance*1000), np.uint16), clocks)
        if metric:
            event = target(self.cap, now)
            event["target"].update(session_id=owner[0], binding=owner[1], track_id=owner[2])
            event["candidates"][0]["track_id"] = owner[2]
            event["target"]["bbox"] = list(box)
            event["candidates"][0]["bbox"] = event["target"]["bbox"]
            if target_detected:
                self.last_seen = now
            else:
                event["target"].update(detected=False, status="searching",
                                      reason="no_real_detection", bbox=None,
                                      last_seen_at=self.last_seen)
                event["candidates"] = []
            self.hub.target(event["target"], event["candidates"])
            if target_detected and raw and publish_range:
                self.hub.range(dict(capture_id=self.cap, roi_timestamp=now, sampled_at=now,
                    session_id=owner[0], binding=owner[1], source_bbox=event["target"]["bbox"],
                    longitudinal_qualified=True, distance_m=distance))
        self.hub.infrared(infrared, now)
        current = self.grid.copy() if cells is None else cells
        layers = (current, current.copy(), np.zeros(GRID_SHAPE, bool),
                  np.empty((0, 3)))
        with patch("attue.live_frontend.prepare_current", return_value=layers):
            self.frontend._grid()
        self.frontend._people()
        if wait:
            self.wait_for_continuation()

    def wait_for_continuation(self):
        """Only the fixture waits for CPU production; motor reads never wait."""
        key = self.nav._queue_continuation()
        if key is None:
            return
        deadline = time.monotonic()+2.
        while time.monotonic() < deadline:
            result = self.nav._continuations.latest()
            if result is not None and result.key == key:
                if result.error:
                    raise result.error
                return
            time.sleep(.001)
        self.fail("continuation producer did not finish the fixture observation")

    def tick(self, **offer):
        self.clock.advance()
        self.ctl.feedback()
        self.offer(**offer)
        self.ctl.tick()
        return self.motor.confirmed_pair

    def test_ready_raw_and_metric_continue_with_navigation_worker_blocked(self):
        before = self.base.plan
        pairs = [self.tick() for _ in range(9)]
        self.assertGreater(min(pairs[-1]), 0)
        route, reason = self.nav.read(self.clock())
        self.assertIsNone(reason)
        self.assertGreater(route.plan.map_stamp, before.map_stamp)
        self.assertGreater(route.plan.target_stamp, before.target_stamp)
        self.assertEqual(before.map_stamp, 10.)
        self.assertLessEqual(route.plan.valid_until, route.plan.map_stamp + .25)
        self.assertLessEqual(route.plan.valid_until, route.plan.target_stamp + .35)

    def test_new_exact_range_reuses_unexpired_checked_view_while_grid_is_pending(self):
        self.clock.advance()
        self.ctl.feedback()
        with patch.object(self.frontend, "_grid"), patch.object(self.nav.planner, "plan") as plan:
            self.offer(distance=2.1)
            route, reason = self.nav.read(self.clock())
            self.assertIsNone(reason)
            self.assertEqual(route.plan.reason, "fresh_remaining_route")
            self.assertEqual(route.plan.cap, self.base.plan.cap)
            self.assertIs(route.observation, self.base.observation)
            self.assertIs(route.cells, self.base.cells)
            self.assertEqual(route.plan.map_stamp, self.base.plan.map_stamp)
            self.assertEqual(route.plan.target_stamp, self.clock())
            self.assertEqual(route.plan.valid_until, self.base.plan.map_stamp + .25)
            self.ctl.tick()
            self.assertGreater(min(self.motor.confirmed_pair), 0)
            plan.assert_not_called()

        self.clock.now = route.plan.valid_until
        self.ctl.feedback()
        with patch.object(self.frontend, "_grid"):
            self.offer(distance=2.1)
        self.assertIsNone(self.nav._queue_continuation())
        self.assertIsNot(self.nav.read(self.clock())[0], route)

    def test_close_target_can_stop_via_existing_fresh_view(self):
        self.clock.advance()
        self.ctl.feedback()
        self.ctl.tick()
        self.assertGreater(min(self.motor.confirmed_pair), 0)
        self.clock.advance()
        self.ctl.feedback()
        with patch.object(self.frontend, "_grid"):
            self.offer(distance=1.4)
        route, reason = self.nav.read(self.clock())
        self.assertIsNone(reason)
        self.assertIs(route.observation, self.base.observation)
        self.assertEqual(route.plan.action, "hold")
        self.assertEqual(route.plan.reason, "following_distance")
        self.ctl.tick()
        self.assertEqual(self.motor.confirmed_pair, (0, 0))

    def publish_following_distance_hold(self):
        self.clock.advance()
        self.ctl.feedback()
        self.offer(distance=1.4)
        self.nav.step()
        hold = self.nav.route
        self.assertEqual((hold.plan.action,hold.plan.reason), ("hold","following_distance"))
        return hold

    def new_metric_on_same_view(self, **kwargs):
        with patch.object(self.frontend, "_grid"):
            self.offer(distance=2.2, **kwargs)

    def test_distance_hold_stops_before_same_view_restarts(self):
        self.ctl.tick()
        self.assertGreater(min(self.motor.confirmed_pair), 0)
        hold = self.publish_following_distance_hold()
        self.clock.now = 10.06
        self.new_metric_on_same_view()
        self.assertIsNone(self.nav._queue_continuation())
        self.assertIs(self.nav.execution_read(self.clock())[0], hold)
        self.assertEqual(self.ctl.urgent_stop_reason(self.clock()), "following_distance")
        self.ctl.tick(force_hold_reason="following_distance")
        self.assertEqual(self.motor.confirmed_pair, (0,0))
        self.assertGreater(self.ctl.not_before, hold.plan.map_stamp)

        self.clock.now = 10.10
        with patch.object(self.nav.planner, "plan", side_effect=AssertionError("route publisher is blocked")):
            self.new_metric_on_same_view()
            self.assertIsNone(self.nav._queue_continuation())
            self.ctl.feedback()
            self.wait_for_continuation()
            route, hazard = self.nav.execution_read(self.clock())
            self.assertIsNone(hazard)
            self.assertEqual((route.plan.action,route.plan.reason),
                             ("straight","fresh_route_after_following_distance"))
            self.assertIs(route.observation, hold.observation)
            self.assertIs(route.cells, hold.cells)
            self.assertEqual(route.plan.map_stamp, hold.plan.map_stamp)
            self.assertEqual(route.plan.target_stamp, 10.10)
            self.assertEqual(route.plan.valid_until, hold.plan.valid_until)
            self.ctl.tick()
            self.assertGreater(min(self.motor.confirmed_pair), 0)

    def test_distance_hold_replan_requires_stationary_feedback_from_the_map(self):
        self.publish_following_distance_hold()
        self.ctl.tick()
        self.clock.advance()
        self.motor.feedback_pair=(4,4)
        self.ctl.feedback()
        self.new_metric_on_same_view()
        self.assertIsNone(self.nav._queue_continuation())
        self.clock.advance()
        self.motor.feedback_pair=(0,0)
        self.ctl.feedback()
        self.new_metric_on_same_view()
        self.assertIsNone(self.nav._continuations.latest().route)
        self.ctl.tick()
        self.assertEqual(self.motor.confirmed_pair, (0,0))

    def test_distance_hold_cannot_use_a_prior_stop_or_undispatched_ack(self):
        self.clock.now = 10.
        self.ctl.tick(force_hold_reason="requested")
        self.assertEqual(self.motor.confirmed_pair, (0,0))
        hold = self.publish_following_distance_hold()
        # This is a deduplicated zero, so it leaves the preceding ACK intact.
        self.ctl.tick()
        self.assertEqual(len(self.motor.commands), 1)
        self.clock.now = 10.11
        self.ctl.feedback()
        self.new_metric_on_same_view()
        self.assertIsNone(self.nav._queue_continuation())
        self.assertIs(self.nav.execution_read(self.clock())[0],hold)

        # A missing physical side-dispatch never constitutes a new STOP ACK.
        self.ctl.last_write=9.80
        with patch.object(self.motor,"write", return_value=dict(kind="stop",dispatched=False,
                acknowledged=True,completed_at=self.clock())):
            self.ctl.tick(force_hold_reason="following_distance")
        self.clock.now = 10.15
        self.ctl.feedback()
        self.new_metric_on_same_view()
        self.assertIsNone(self.nav._queue_continuation())
        self.assertEqual(self.motor.confirmed_pair, (0,0))

    def test_distance_hold_replan_does_not_cross_pause_ir_or_expiry(self):
        hold = self.publish_following_distance_hold()
        self.ctl.tick()
        self.clock.advance()
        self.ctl.feedback()
        self.new_metric_on_same_view()
        ready, hazard = self.nav.execution_read(self.clock())
        self.assertIsNone(hazard)
        self.assertEqual(ready.plan.reason, "fresh_route_after_following_distance")
        self.hub.infrared("front_ir", self.clock())
        self.assertEqual(self.nav.execution_read(self.clock())[1], "front_ir")
        self.hub.operator("gesture_paused")
        self.ctl.tick()
        self.assertEqual(self.motor.confirmed_pair, (0,0))
        self.hub.operator(None)
        self.hub.infrared(None, self.clock())
        self.assertFalse(self.ctl._fresh_candidate(ready,self.clock()))
        self.clock.now = hold.plan.valid_until
        self.assertIsNone(self.nav._queue_continuation())
        self.assertFalse(self.ctl._fresh_candidate(ready,self.clock()))

    def test_same_map_hold_revokes_restart_during_pair_geometry(self):
        hold = self.publish_following_distance_hold()
        self.clock.now = 10.06
        self.ctl.tick()
        self.clock.now = 10.10
        self.ctl.feedback()
        self.new_metric_on_same_view()
        ready, _ = self.nav.execution_read(self.clock())
        self.assertEqual(ready.plan.reason, "fresh_route_after_following_distance")
        self.clock.now = 10.12
        committed = replace(hold,observation=replace(hold.observation),
                            plan=replace(hold.plan,target_stamp=10.11,decision_stamp=self.clock()))
        previous_acks = len(self.motor.commands)
        sweep = self.ctl._preview_sweep

        def superseded(*args):
            self.nav._publish(committed)
            return sweep(*args)

        with patch.object(self.ctl,"_preview_sweep",side_effect=superseded):
            with self.assertRaisesRegex(RuntimeError,"new_action_revoked_pair"):
                self.ctl.tick()
        self.assertEqual(len(self.motor.commands),previous_acks)
        self.assertEqual(self.motor.confirmed_pair,(0,0))

    def test_same_map_reaches_its_expiry_before_the_first_restart_write(self):
        hold = self.publish_following_distance_hold()
        self.clock.now = 10.06
        self.ctl.tick()
        self.clock.now = 10.10
        self.ctl.feedback()
        self.new_metric_on_same_view()
        ready, _ = self.nav.execution_read(self.clock())
        self.assertEqual(ready.plan.reason, "fresh_route_after_following_distance")
        self.clock.now = hold.plan.valid_until-.03
        self.ctl.feedback()
        self.hub.infrared(None, self.clock())
        previous_acks = len(self.motor.commands)
        # This candidate is now rejected before entering the wire guard.
        self.ctl.tick()
        rejects=[fields for event,fields in self.log.rows if event=="attue_candidate_not_admitted"]
        self.assertEqual(rejects[-1]["reason"],"insufficient_pair_window")
        self.assertTrue(all(intent.stop for intent in self.motor.commands[previous_acks:]))
        self.assertEqual(self.motor.confirmed_pair,(0,0))

    def test_same_map_can_still_expire_during_the_first_restart_write_checks(self):
        hold = self.publish_following_distance_hold()
        self.clock.now = 10.06
        self.ctl.tick()
        self.clock.now = 10.10
        self.ctl.feedback()
        self.new_metric_on_same_view()
        self.clock.now = hold.plan.valid_until-.12
        self.ctl.feedback()
        self.hub.infrared(None,self.clock())
        previous_acks = len(self.motor.commands)
        sweep = self.ctl._preview_sweep

        def expires(*args):
            self.clock.now = hold.plan.valid_until
            return sweep(*args)

        with patch.object(self.ctl,"_preview_sweep",side_effect=expires):
            with self.assertRaisesRegex(RuntimeError,"following_distance_view_expired"):
                self.ctl.tick()
        self.assertEqual(len(self.motor.commands),previous_acks)
        self.assertEqual(self.motor.confirmed_pair,(0,0))

    def test_clipped_bearing_drives_stationary_turn_then_new_metric_resumes_follow(self):
        self.assertGreater(min(self.tick()), 0)
        self.nav.step()
        self.clock.advance()
        self.ctl.feedback()
        self.offer(box=(0., .1, .30, .9), publish_range=False)
        self.nav.step()
        self.assertEqual(self.nav.route.plan.action, "search_left")
        self.assertEqual(self.nav.route.plan.distance_m, 0.)
        self.assertIsNone(self.hub.exploration_support(self.clock()))
        edge_commands = len(self.motor.commands)
        for _ in range(3):
            self.ctl.tick()
            left, right = self.motor.confirmed_pair
            self.assertAlmostEqual(left + right, 0., places=6)
            if left < 0 < right:
                break
            self.clock.advance()
            self.ctl.feedback()
            self.offer(box=(0., .1, .30, .9), publish_range=False)
            self.nav.step()
        self.assertLess(self.motor.confirmed_pair[0], 0)
        self.assertGreater(self.motor.confirmed_pair[1], 0)
        self.assertTrue(all(abs(command.left_rpm + command.right_rpm) < 1e-6
                            for command in self.motor.commands[edge_commands:]))

        for _ in range(3):
            self.clock.advance()
            self.ctl.feedback()
            self.offer()
            self.nav.step()
            self.assertEqual(self.nav.route.plan.action, "straight")
            self.ctl.tick()
            if min(self.motor.confirmed_pair) > 0:
                break
        self.assertGreater(min(self.motor.confirmed_pair), 0)

    def test_frozen_observations_do_not_renew_the_finite_accepted_action(self):
        for _ in range(8):
            pair = self.tick(raw=False)
        self.assertGreater(min(pair),0)
        self.assertGreater(self.clock(),self.base.plan.valid_until)
        for _ in range(180):
            pair = self.tick(raw=False)
        self.assertEqual(pair,(0,0))
        # New raw images alone cannot create endlessly renewed target evidence.
        self.setUp()
        for _ in range(9):
            pair = self.tick(metric=False)
        self.assertGreater(min(pair),0)
        for _ in range(180):
            pair = self.tick(metric=False)
        self.assertEqual(pair,(0,0))

    def test_new_contact_and_near_target_revoke_forward(self):
        self.assertGreater(min(self.tick()), 0)
        cells = self.grid.copy()
        cells[78:82, 32:36] = 1
        self.assertEqual(self.tick(cells=cells), (0, 0))
        self.setUp()
        self.assertGreater(min(self.tick()), 0)
        pair = self.tick(distance=1.2)
        self.assertLessEqual(max(pair), 0)

    def test_current_contact_revokes_even_before_new_metric_is_ready(self):
        self.assertGreater(min(self.tick()), 0)
        cells = self.grid.copy()
        cells[78:82, 32:36] = 1
        self.assertEqual(self.tick(metric=False, cells=cells), (0, 0))

    def test_wholly_missing_new_depth_does_not_renew_or_interrupt_accepted_travel(self):
        self.assertGreater(min(self.tick()), 0)
        action=self.ctl.execution
        cells = np.full(GRID_SHAPE, -1, np.int8)
        self.assertGreater(min(self.tick(cells=cells)),0)
        self.assertIs(self.ctl.execution,action)

    def test_pause_and_owner_loss_or_new_generation_revoke(self):
        self.assertGreater(min(self.tick()), 0)
        self.hub.operator("gesture_paused")
        self.assertEqual(self.tick(), (0, 0))
        self.setUp()
        self.assertGreater(min(self.tick()), 0)
        self.assertGreater(min(self.tick(target_detected=False)),0)
        self.setUp()
        self.assertGreater(min(self.tick()), 0)
        self.assertEqual(self.tick(owner=(1, 4, 9)), (0, 0))
        self.setUp()
        self.assertGreater(min(self.tick()), 0)
        self.generation = 2
        self.assertEqual(self.tick(), (0, 0))

    def test_latest_contact_between_registers_revokes_pending_pair(self):
        # The second write guard sees new raw evidence even if step() stays blocked.
        self.clock.advance()
        self.ctl.feedback()
        self.offer()
        cells = self.grid.copy()
        cells[78:82, 32:36] = 1
        def contact_arrives():
            self.clock.now += .005
            self.offer(cells=cells)
        self.motor.between_registers = contact_arrives
        with self.assertRaises(RuntimeError):
            self.ctl.tick()
        self.assertFalse(self.motor.commands)

    def full_decision(self, action, reason, cap=None):
        """A completed normal planner decision on the newest prepared exposure."""
        old = self.base
        source = self.frontend.peek_ready()[0]
        current = source.prepared_layers[0]
        stamp = source.depth_exposure_s
        cap = source.cap if cap is None else cap
        if cap > source.cap:
            self.clock.now += .01
            stamp = self.clock()
        plan = replace(old.plan, action=action, reason=reason, cap=cap,
                       map_stamp=stamp, target_stamp=stamp, decision_stamp=self.clock(),
                       valid_until=min(stamp+.25, stamp+.35), distance_m=0.,
                       angle_rad=.30 if action == "pivot_left" else 0.,
                       path_odom=())
        observation = replace(old.observation, cap=cap,
                              depth_exposure_s=stamp, color_exposure_s=stamp,
                              published_at=self.clock(), grid=current,
                              static=current, dynamic=np.zeros(GRID_SHAPE, bool))
        return Route(plan, observation, current)

    def test_complete_hold_or_pivot_supersedes_older_straight_in_either_read_order(self):
        for action, reason in (("hold", "no_viable_sweep"),
                               ("hold", "following_distance"),
                               ("pivot_left", "collision_checked_route")):
            for cap in (2, 3):
                for during_refresh in (False, True):
                    with self.subTest(action=action, reason=reason, cap=cap,
                                      during_refresh=during_refresh):
                        self.setUp()
                        self.clock.advance()
                        self.ctl.feedback()
                        if during_refresh:
                            completed = threading.Event()
                            original = self.nav._continuations.work
                            def completed_plan(*args, **kwargs):
                                result = original(*args, **kwargs)
                                self.nav._publish(self.full_decision(action, reason, cap))
                                completed.set()
                                return result
                            self.nav._continuations.work = completed_plan
                            self.offer(wait=False)
                            self.assertTrue(completed.wait(2.))
                        else:
                            self.offer()
                            decision = self.full_decision(action, reason, cap)
                            self.nav._publish(decision)
                        route, hazard = self.nav.read(self.clock())
                        self.assertIsNone(hazard)
                        self.assertIsNotNone(route)
                        self.assertEqual(route.plan.action, action)
                        self.assertEqual(route.plan.reason, reason)
                        self.assertEqual(route.plan.cap, cap)

    def test_completed_hold_revokes_but_safe_pivot_waits_for_pair_boundary(self):
        for action, reason in (("hold", "no_viable_sweep"),
                               ("hold", "following_distance"),
                               ("pivot_left", "collision_checked_route")):
            with self.subTest(action=action, reason=reason):
                self.setUp()
                self.clock.advance()
                self.ctl.feedback()
                self.offer()
                decision = self.full_decision(action, reason)
                self.motor.between_registers = lambda: self.nav._publish(decision)
                if action=='hold':
                    with self.assertRaises(RuntimeError):
                        self.ctl.tick()
                    self.assertFalse(self.motor.commands)
                else:
                    self.ctl.tick()
                    self.assertFalse(self.motor.commands[-1].stop)
                    self.assertGreater(min(self.motor.confirmed_pair),0)

    def test_off_arc_feedback_then_new_occupied_view_cannot_fall_back_to_old_clear_map(self):
        self.motor.feedback_pair = (20, -20)
        self.clock.advance()
        self.ctl.feedback()
        self.clock.now += .10
        self.motor.feedback_pair = (0, 0)
        self.ctl.feedback()
        self.offer(cells=np.ones(GRID_SHAPE, np.int8))
        try:
            self.ctl.tick()
        except RuntimeError:
            # The paired guard can revoke before any acknowledged memory command.
            self.assertFalse(self.motor.commands)
        else:
            self.assertEqual(self.motor.confirmed_pair, (0, 0))
            self.assertTrue(self.motor.commands[-1].stop)

    def test_epoch_revocation_published_during_refresh_wins(self):
        self.clock.advance()
        self.ctl.feedback()
        completed = threading.Event()
        original = self.nav._continuations.work
        def losing_localization(*args, **kwargs):
            result = original(*args, **kwargs)
            self.nav._publish(None, "localization_failure")
            completed.set()
            return result
        self.nav._continuations.work = losing_localization
        self.offer(wait=False)
        self.assertTrue(completed.wait(2.))
        route, reason = self.nav.read(self.clock())
        self.assertIsNone(route)
        self.assertEqual(reason, "localization_failure")

    def test_delayed_cpu_producer_and_future_feedback_do_not_block_motor_reads(self):
        self.assertGreater(min(self.tick()), 0)
        started, release = threading.Event(), threading.Event()
        calls = []
        original = self.nav._continuations.work
        def delayed(*args, **kwargs):
            calls.append(1)
            started.set()
            release.wait(2.)
            return original(*args, **kwargs)
        self.nav._continuations.work = delayed
        try:
            self.clock.advance()
            self.ctl.feedback()
            self.offer(wait=False)
            self.assertTrue(started.wait(2.))
            key = self.nav._queue_continuation()
            before = time.monotonic()
            route, reason = self.nav.read(self.clock())
            self.assertLess(time.monotonic()-before, .10)
            self.assertIsNotNone(route)
            self.assertIsNone(reason)
            self.clock.now += .01
            self.ctl.feedback()
            self.assertEqual(self.nav._queue_continuation(), key)
            self.assertEqual(calls, [1])
        finally:
            release.set()

    def test_new_near_measurement_revokes_forward_while_producer_is_blocked(self):
        self.assertGreater(min(self.tick()), 0)
        entered, release = threading.Event(), threading.Event()
        original = self.nav._continuations.work
        def blocked(*args, **kwargs):
            entered.set()
            release.wait(2.)
            return original(*args, **kwargs)
        self.nav._continuations.work = blocked
        self.clock.advance()
        self.ctl.feedback()
        self.offer(distance=1.2, wait=False)
        self.assertTrue(entered.wait(2.))
        try:
            self.ctl.tick()
            self.assertEqual(self.motor.confirmed_pair, (0, 0))
        finally:
            release.set()

    def test_wheel_epoch_gap_cannot_borrow_previous_route(self):
        self.assertGreater(min(self.tick()), 0)
        self.nav.invalidate_wheels(self.clock())
        self.assertEqual(self.tick(), (0, 0))
