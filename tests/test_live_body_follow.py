import math
import threading
from types import SimpleNamespace
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from attue.latest_raw import PreparedGrid
from attue.live_body_follow import BODY_FOLLOW_FRAME, build_body_follow, is_body_follow
from attue.live_control import Executor, local_sweep
from attue.live_mapping import MappingInput
from attue.live_planner import LivePlanner
from attue.live_sensor import Person, VisibleBearing
from attue.live_session import Navigation
from test_action_execution import Clock, Intent, Log, Model as MotorModel, Motor


class Model:
    @staticmethod
    def motion(left, right):
        return (left + right) * .816814 / 120., math.radians(1.6 * (right - left))


class BodyFollowTest(unittest.TestCase):
    now = 10.14
    wheels = ((9.96, 0., 0., True), (10.1, 0., 0., True))
    person = Person(99, 1, 10.0, 10.10, (1, 1, 1), (3.4, 0.0), "valid", (), 10.06, 10.1)

    @staticmethod
    def ready(*, wall=False, retained_wall=False, unresolved=False, unknown=False, outage=False,
              reference=None):
        current = np.full((160, 150), -1 if unknown or outage else 0, dtype=np.int8)
        if unknown:
            current[15, 120] = 0
        if wall:
            current[:, 32] = 1
        dynamic = np.zeros_like(current, dtype=bool)
        current.setflags(write=False)
        dynamic.setflags(write=False)
        packet = MappingInput(100, 1, 1_050_000, 1_050_100, 10.05, 10.0501, None, None, {},
                              prepared_layers=(current, current, dynamic, None))
        occupied = current == 1
        if retained_wall:
            occupied[:, 32] = True
        return PreparedGrid(packet, occupied=occupied, unresolved_contact=unresolved,
                            unresolved_contact_at=9.99 if unresolved else None,
                            contact_reference_at=reference)

    def offer(self, ready=None, *, person=None, wheels=None, now=None, planner=None):
        return build_body_follow(planner or LivePlanner(), ready or self.ready(),
                                 self.person if person is None else person,
                                 self.wheels if wheels is None else wheels, Model(),
                                 self.now if now is None else now)

    def test_checks_forward_prefix_in_stamped_axle_frame_without_pose_or_motor(self):
        ready = self.ready()
        route, reason = self.offer(ready)
        self.assertIsNone(reason)
        self.assertTrue(is_body_follow(route))
        self.assertIsNone(route.accepted_at)
        self.assertIsNone(route.tf)
        self.assertIs(route.depth_evidence, ready)
        plan = route.plan
        self.assertEqual((plan.action, plan.cap, plan.target_id, plan.epoch, plan.frame_id),
                         ("straight", 100, self.person.identity, (1, BODY_FOLLOW_FRAME), BODY_FOLLOW_FRAME))
        self.assertEqual((plan.map_stamp, plan.target_stamp, plan.pose_odom),
                         (10.0501, 10.0, (0., 0., 0.)))
        self.assertAlmostEqual(plan.valid_until, 10.3001)
        self.assertLessEqual(plan.distance_m, .45)
        self.assertGreater(plan.distance_m, .2)
        self.assertAlmostEqual(plan.path_odom[-1][0], plan.distance_m)
        self.assertFalse(route.cells.flags.writeable)
        self.assertIsNone(local_sweep(route, (0., 0., 0.), .18, 0., .20))
        self.assertFalse(is_body_follow(replace(route, plan=replace(plan, map_stamp=10.0502))))
        self.assertFalse(is_body_follow(replace(route, plan=replace(plan, target_id=(1, 1, 2)))))
        self.assertFalse(is_body_follow(replace(route, plan=replace(plan, target_stamp=10.01))))
        self.assertFalse(is_body_follow(replace(route, depth_evidence=self.ready())))

    def test_transforms_target_from_either_exposure_using_only_measured_travel(self):
        ready = self.ready()
        wheels = ((9.96, 6., 6., True), (10.1, 6., 6., True))
        v, _ = Model.motion(6., 6.)
        for stamp in (10., 10.1):
            with self.subTest(stamp=stamp):
                person = replace(self.person, exposure_s=stamp)
                planner = LivePlanner()
                with patch.object(planner, "plan", wraps=planner.plan) as called:
                    route, reason = self.offer(ready, person=person, wheels=wheels, planner=planner)
                self.assertIsNone(reason)
                self.assertTrue(is_body_follow(route))
                self.assertEqual(called.call_args.kwargs["target_stamp"], stamp)
                x, y = called.call_args.kwargs["target_odom"]
                self.assertAlmostEqual(x, person.xy[0] + v * (stamp - ready.packet.depth_exposure_s))
                self.assertEqual(y, 0.)

    def test_cross_exposure_yaw_preserves_axle_turn_direction(self):
        ready = self.ready()
        for l, r, sign, side in ((0., 6., 1, "left"), (6., 0., -1, "right")):
            with self.subTest(side=side):
                person = replace(self.person, exposure_s=10.1, xy=(2.9, sign * .9))
                wheels = ((9.96, l, r, True), (10.1, l, r, True))
                planner = LivePlanner()
                with patch.object(planner, "plan", wraps=planner.plan) as called:
                    route, reason = self.offer(ready, person=person, wheels=wheels, planner=planner)
                self.assertIsNone(reason)
                x, y = called.call_args.kwargs["target_odom"]
                v, w = Model.motion(l, r)
                turn = w * (person.exposure_s - ready.packet.depth_exposure_s)
                self.assertAlmostEqual(x, v / w * math.sin(turn)
                                       + person.xy[0] * math.cos(turn) - person.xy[1] * math.sin(turn))
                self.assertAlmostEqual(y, v / w * (1 - math.cos(turn))
                                       + person.xy[0] * math.sin(turn) + person.xy[1] * math.cos(turn))
                self.assertEqual(route.plan.action, "arc_" + side)
                self.assertLessEqual(route.plan.distance_m, .45)
                self.assertGreater(route.plan.angle_rad * sign, 0.)
                self.assertAlmostEqual(route.plan.path_odom[-1][2], route.plan.angle_rad)

    def test_preserves_measured_contacts_and_recovers_with_unknown_cells(self):
        for ready in (self.ready(wall=True), self.ready(retained_wall=True)):
            with self.subTest(wall=ready.has_contacts):
                route, reason = self.offer(ready)
                self.assertIsNone(route)
                self.assertEqual(reason, "no_viable_sweep")
        for ready in (self.ready(unknown=True),
                      self.ready(unknown=True, unresolved=True, reference=10.0)):
            with self.subTest(reference=ready.contact_reference_at):
                route, reason = self.offer(ready)
                self.assertIsNone(reason)
                self.assertTrue(is_body_follow(route))
                self.assertEqual(route.cells[73, 32], -1)
                self.assertIsNone(local_sweep(route, (0., 0., 0.), .18, 0., .20))
        self.assertEqual(self.offer(self.ready(outage=True)), (None, "no_current_depth_evidence"))

    def test_only_authorizes_fresh_registered_same_camera_metric_and_feedback(self):
        for kwargs, reason in ((dict(wheels=((9.9, 0, 0, True),)), "wheel_history_gap"),
                               (dict(wheels=((9.96, 0, 0, True), (10.1, 0, 0, False))),
                                "wheel_history_gap"),
                               (dict(now=10.301), "stale_or_future_observation"),
                               (dict(person=replace(self.person, status="mixed_torso_depth")),
                                "waiting_for_registered_target"),
                               (dict(person=replace(self.person, authority_s=10.1)),
                                "waiting_for_registered_target"),
                               (dict(person=replace(self.person, camera_generation=2)),
                                "owner_or_camera_changed"),
                               (dict(ready=self.ready(unresolved=True)),
                                "measured_contact_alignment_unavailable")):
            with self.subTest(reason=reason):
                self.assertEqual(self.offer(**kwargs), (None, reason))

    def test_grounded_distance_hold_and_signed_reverse_prefix(self):
        route, reason = self.offer(person=replace(self.person, xy=(2.4, 0.)))
        self.assertIsNone(reason)
        self.assertTrue(is_body_follow(route))
        self.assertEqual((route.plan.action, route.plan.reason), ("hold", "following_distance"))
        route, reason = self.offer(person=replace(self.person, xy=(2.1, 0.)))
        self.assertIsNone(reason)
        self.assertTrue(is_body_follow(route))
        self.assertEqual(route.plan.action, "reverse")
        self.assertLess(route.plan.distance_m, 0.)
        self.assertLessEqual(abs(route.plan.distance_m), .45)
        self.assertAlmostEqual(route.plan.path_odom[-1][0], route.plan.distance_m)

    def test_body_pivot_only_contains_bounded_in_place_sweep(self):
        for y, sign, action in ((.74, 1, "pivot_left"), (-.74, -1, "pivot_right")):
            with self.subTest(action=action):
                route, reason = self.offer(person=replace(self.person, xy=(2.24, y)))
                self.assertIsNone(reason)
                self.assertTrue(is_body_follow(route))
                plan = route.plan
                self.assertEqual((plan.action, plan.distance_m), (action, 0.))
                self.assertGreater(sign * plan.angle_rad, 0.)
                self.assertLessEqual(abs(plan.angle_rad), math.radians(12.) + 1e-9)
                self.assertEqual(plan.path_odom[-1][2], plan.angle_rad)
                self.assertTrue(all((x, y) == (0., 0.) for x, y, _ in plan.path_odom))

    def test_observed_rear_or_front_corner_contacts_constrain_their_own_sweeps(self):
        ready = self.ready()
        for xy, cell, blocked in (((2.1, 0.), (80, 6), "reverse"),
                                  ((2.24, .74), (87, 29), "pivot_left"),
                                  ((2.24, -.74), (72, 29), "pivot_right")):
            with self.subTest(blocked=blocked):
                grid = ready.packet.prepared_layers[0].copy()
                grid[cell] = 1
                grid.setflags(write=False)
                packet = replace(ready.packet, prepared_layers=(grid, grid, ready.packet.prepared_layers[2], None))
                route, reason = self.offer(PreparedGrid(packet), person=replace(self.person, xy=xy))
                if route is None:
                    self.assertEqual(reason, "no_viable_sweep")
                else:
                    self.assertNotEqual(route.plan.action, blocked)


class BodyFollowExecutionTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.clock.now = BodyFollowTest.now
        self.model = MotorModel()
        self.log = Log()
        self.motor = Motor()
        self.ready = BodyFollowTest.ready()
        self.person = BodyFollowTest.person
        self.hazard = None
        self.hub = SimpleNamespace(
            follow_shadow_permission=lambda person: ((1, self.person.identity), None),
            execution_interlock=lambda *args: self.hazard,
            route_interlock=lambda *args: self.hazard,
        )
        self.nav = Navigation(self.hub, {"camera_x_m": .97, "camera_y_m": 0.}, self.log,
                              ".", wheel_model=self.model, motion_since=lambda *args: None,
                              clock=self.clock, body_follow=True, require_scoped_tf=True)
        self.nav.frontend = SimpleNamespace(peek_control=lambda: (self.ready, (self.person,)),
                                            updated=threading.Event())
        self.nav.control_wheels.extend(BodyFollowTest.wheels)
        config = SimpleNamespace(max_rpm=24, acceleration_rpm_s=80., deceleration_rpm_s=120.)
        self.ctl = Executor(self.motor, self.model, config, self.nav, self.log, threading.Event(),
                            Intent, None, clock=self.clock)
        self.ctl.history.extend(self.nav.control_wheels)
        self.motor.guard = self.ctl.guard

    def assert_body_wheel_signs(self, xy, action, signs):
        self.person = replace(self.person, xy=xy)
        self.nav.epoch = (1, 9)
        self.nav._execution_block = "localization_restarting"
        self.nav._produce_body_follow()
        self.ctl.tick()
        self.assertTrue(is_body_follow(self.ctl.execution.route))
        self.assertEqual(self.ctl.execution.route.plan.action, action)
        self.assertEqual([side for side, _ in self.motor.registers], ["left", "right"])
        self.assertTrue(all(value * sign > 0 for (_, value), sign in zip(self.motor.registers, signs)))

    def test_close_target_reaches_both_reverse_wires_during_visual_restart(self):
        self.assert_body_wheel_signs((2.1, 0.), "reverse", (-1, -1))

    def test_visible_left_target_reaches_opposite_wires_during_visual_restart(self):
        self.assert_body_wheel_signs((2.24, .74), "pivot_left", (-1, 1))

    def test_visible_right_target_reaches_opposite_wires_during_visual_restart(self):
        self.assert_body_wheel_signs((2.24, -.74), "pivot_right", (1, -1))

    def test_new_same_owner_bearing_only_overrules_target_directed_turn(self):
        self.person = replace(self.person, xy=(2.24, .74))
        self.nav._produce_body_follow()
        route = self.nav._body_candidate
        self.assertTrue(route.plan.direct_target_turn)
        newer = VisibleBearing(102, 1, self.person.identity, 10.06, 10.12, -.25)
        def check(candidate, bearing):
            self.hub.visible_bearing = lambda now: bearing
            return self.nav.validate_execution(candidate, self.clock(), (-4, 4), self.ctl.history,
                                               deceleration_rpm_s=120.)
        self.assertIsNone(check(route, newer))
        self.assertEqual(check(route, replace(newer, error_ratio=0.)), "alignment_centered")
        crossed = replace(newer, error_ratio=.2)
        self.assertEqual(check(route, crossed), "target_direction_changed")
        self.assertIsNone(check(route, replace(crossed, exposure_s=route.plan.target_stamp)))
        self.assertIsNone(check(route, replace(crossed, identity=(1, 1, 2))))
        self.assertIsNone(check(route, replace(crossed, camera_generation=2)))
        avoidance = replace(route, plan=replace(route.plan, direct_target_turn=False))
        self.assertIsNone(check(avoidance, crossed))
        self.ctl.tick()
        self.assertEqual(self.motor.registers, [])
        self.assertEqual(self.ctl.last_pair, (0, 0))

    def test_body_turn_loses_authority_when_latest_depth_is_stale_or_empty(self):
        self.person = replace(self.person, xy=(2.24, .74))
        self.nav._produce_body_follow()
        route = self.nav._body_candidate
        self.clock.now = route.plan.map_stamp + .26
        self.assertEqual(self.nav.validate_execution(route, self.clock(), (-4, 4), self.ctl.history,
                                                     deceleration_rpm_s=120.), "alignment_depth_stale")
        self.clock.now = BodyFollowTest.now
        self.ready = BodyFollowTest.ready(outage=True)
        self.assertEqual(self.nav.validate_execution(route, self.clock(), (-4, 4), self.ctl.history,
                                                     deceleration_rpm_s=120.), "no_current_depth_evidence")

    def test_body_route_reaches_both_wires_during_visual_restart_then_withdraws_for_new_hazard(self):
        self.nav.epoch = (1, 9)
        self.nav._execution_block = "localization_restarting"
        self.nav._produce_body_follow()
        self.assertIsNotNone(self.nav._body_candidate)
        self.assertIsNone(self.nav._execution_candidate)
        self.assertIsNone(self.nav.observation)
        self.ctl.tick()
        self.assertEqual([side for side, value in self.motor.registers if value > 0], ["left", "right"])
        route = self.ctl.execution.route
        self.assertTrue(is_body_follow(route))
        self.assertLessEqual(route.plan.distance_m, .45)
        self.assertEqual(self.nav.feedback_priority_snapshot(self.clock(), route), (route, None))

        self.clock.now += .05
        self.hazard = "operator_paused"
        self.ctl.history.append((self.clock(), 3, 3, True))
        self.ctl.tick()
        self.assertEqual(self.ctl.last_pair, (0, 0))
        self.assertIsNone(self.ctl.execution)
        self.assertEqual(len(self.motor.registers), 2)

    def test_body_handoff_preserves_existing_frame_and_original_observation_clock(self):
        self.nav._produce_body_follow()
        body = self.nav._body_candidate
        self.assertTrue(is_body_follow(body))
        other = SimpleNamespace(plan=SimpleNamespace(frame_id="odom"))
        self.assertIsNone(self.nav.body_execution_read(self.clock(), other))
        self.assertEqual(self.nav.body_execution_read(body.plan.valid_until-.006, None), (body, None))
        self.assertIsNone(self.nav.body_execution_read(body.plan.valid_until, None))
        self.assertEqual(self.nav.body_execution_read(body.plan.valid_until, body), (None, None))
        self.assertEqual(body.plan.valid_until, 10.3001)
        self.nav.request_direction_replan(body, self.clock())
        self.nav._produce_body_follow()
        self.assertIsNone(self.nav._body_candidate)

    def test_newer_unusable_range_does_not_hide_fresh_same_owner_range(self):
        unusable = replace(self.person, cap=100, exposure_s=10.06, published_s=10.12,
                           status="mixed_torso_depth", xy=None)
        self.nav.frontend.peek_control = lambda: (self.ready, (self.person, unusable))
        self.nav._produce_body_follow()
        self.assertEqual(self.nav._body_candidate.observation.target_cap,self.person.cap)

    def test_ready_route_survives_writer_slot_boundary_with_new_depth(self):
        self.nav._produce_body_follow()
        route = self.nav._body_candidate
        self.clock.now = route.plan.valid_until + .01
        new_packet = replace(self.ready.packet, cap=105, color_exposure_s=10.2499,
                             depth_exposure_s=10.25)
        self.ready = PreparedGrid(new_packet)
        self.nav.control_wheels.append((10.25, 0., 0., True))
        self.ctl.history.append(self.nav.control_wheels[-1])

        self.assertEqual(self.nav.body_execution_read(self.clock(),None),(route,None))
        self.ctl.tick()
        self.assertEqual([side for side, value in self.motor.registers if value>0],["left","right"])
        self.assertIs(self.ctl.execution.route,route)
        self.assertAlmostEqual(route.plan.valid_until,10.3001)

    def test_new_contact_blocks_route_after_writer_slot_boundary(self):
        self.nav._produce_body_follow()
        route = self.nav._body_candidate
        self.clock.now = route.plan.valid_until + .01
        current = BodyFollowTest.ready(wall=True).packet
        self.ready = PreparedGrid(replace(current, cap=105, color_exposure_s=10.2499,
                                          depth_exposure_s=10.25))
        self.nav.control_wheels.append((10.25, 0., 0., True))
        self.ctl.history.append(self.nav.control_wheels[-1])

        self.ctl.tick()
        self.assertFalse(any(value>0 for _,value in self.motor.registers))


if __name__ == "__main__":
    unittest.main()

