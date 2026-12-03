"""No-device checks of target-distance easing in the real ATTUE control path."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from attue.live_control import Route
import test_fast_control_handoff2124 as fixtures


@unittest.skipUnless((fixtures.LEGACY / 'continuous_follow/navigation_runtime.py').is_file(),
                     'requires the board wheel model, never a device')
class TargetRangeEasingTest(unittest.TestCase):
    def fixture(self):
        fixture = fixtures.FastControlHandoffTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        # Keep the accepted route fixed, as when the route worker is busy.
        # Registered depth and qualified targets still reach the real writer.
        fixture.frontend.on_ready = None
        fixture.nav._continuations.close()
        fixture.nav._continuations = None
        return fixture

    def plan(self, fixture, target, *, cells=None):
        cells = fixture.grid if cells is None else cells
        obs = fixture.base.observation
        now = fixture.clock()
        return fixture.nav.planner.plan(cells, np.zeros_like(cells, dtype=bool),
            origin=obs.origin, resolution=obs.resolution, pose_odom=(0., 0., 0.),
            cap=fixture.cap, epoch=fixture.base.plan.epoch, map_stamp=now,
            target_odom=target, target_id=fixture.base.plan.target_id,
            target_stamp=now, now=now)

    def publish_direction(self, fixture, distance, box, action):
        fixture.clock.advance()
        fixture.ctl.feedback()
        fixture.offer(distance=distance, box=box)
        ready, people = fixture.frontend.peek_control()
        person = people[-1]
        self.assertEqual(person.status, 'valid')
        self.assertEqual(person.cap, fixture.cap)
        plan = self.plan(fixture, person.xy)
        self.assertEqual(plan.action, action)
        self.assertTrue(plan.direct_target_translation)
        obs = replace(fixture.base.observation, cap=fixture.cap,
                      depth_exposure_s=ready.packet.depth_exposure_s,
                      color_exposure_s=ready.packet.depth_exposure_s,
                      published_at=fixture.clock())
        fixture.nav._publish(Route(plan, obs, fixture.grid))

    def ramp(self, fixture, **offer):
        pair = (0, 0)
        for _ in range(7):
            pair = fixture.tick(**offer)
        self.assertNotEqual(pair, (0, 0))
        return pair

    def easing_observed(self, fixture):
        return any(event == 'attue_follow_distance_easing' for event, _ in fixture.log.rows)

    def test_straight_uses_near_range_before_the_normal_distance_stop(self):
        fixture = self.fixture()
        self.assertTrue(fixture.base.plan.direct_target_translation)
        far = self.ramp(fixture)
        middle = fixture.tick(distance=1.54)
        close = fixture.tick(distance=1.49)
        self.assertEqual(far[0], 24)
        self.assertGreater(far[0], close[0])
        self.assertGreater(close[0], 0)
        self.assertGreaterEqual(middle[0], close[0])
        self.assertEqual(close[0], close[1])
        self.assertTrue(self.easing_observed(fixture))
        self.assertEqual(fixture.tick(distance=1.46), (0, 0))
        self.assertTrue(fixture.motor.commands[-1].stop)
        self.assertEqual(fixture.motor.commands[-1].reason, 'following_distance')

    def test_goal_facing_arc_keeps_its_curvature_when_both_wheels_slow(self):
        fixture = self.fixture()
        # This calibrated box is left of the camera and yields a genuine arc.
        box = (.325, .2, .475, .8)
        self.publish_direction(fixture, 1.60, box, 'arc_left')
        initial = self.ramp(fixture, distance=1.60, box=box)
        close = fixture.tick(distance=1.48, box=box)
        self.assertLess(initial[0], initial[1])
        # Integer output can differ by one RPM from exact uniform scaling.
        self.assertTrue(0 <= close[0] < close[1] < initial[1], (initial, close))
        self.assertLessEqual(abs(close[0] - initial[0] * close[1] / initial[1]), 1.)
        self.assertTrue(self.easing_observed(fixture))

    def test_reverse_slows_as_same_target_moves_out_of_the_close_range(self):
        fixture = self.fixture()
        box = (.42, .2, .58, .8)
        self.publish_direction(fixture, 1.1, box, 'reverse')
        far = self.ramp(fixture, distance=1.1)
        close = fixture.tick(distance=1.31)
        self.assertTrue(far[0] < close[0] < 0, (far, close))
        self.assertEqual(close[0], close[1])
        self.assertTrue(self.easing_observed(fixture))
        self.assertEqual(fixture.tick(distance=1.34), (0, 0))
        self.assertEqual(fixture.motor.commands[-1].reason, 'following_distance')

    def test_measured_vehicle_motion_eases_an_unchanged_qualified_range(self):
        fixture = self.fixture()
        self.ramp(fixture)
        fixture.motor.feedback_pair = (24, 24)
        first = fixture.tick(distance=1.56)
        range_cap = fixture.cap
        later = first
        # Only the current grid advances. The original torso exposure must
        # stay unchanged while measured travel consumes some target margin.
        for _ in range(4):
            later = fixture.tick(distance=1.56, metric=False)
        self.assertTrue(0 < later[0] < first[0], (first, later))
        person = fixture.frontend.peek_control()[1][-1]
        self.assertEqual(person.cap, range_cap)
        eased = [row for event, row in fixture.log.rows if event == 'attue_follow_distance_easing']
        self.assertEqual(eased[-1]['target_cap'], person.cap)
        self.assertEqual(eased[-1]['range_exposure'], person.exposure_s)
        self.assertEqual(eased[-1]['range_published'], person.published_s)

    def test_route_source_itself_can_run_out_of_measured_distance_margin(self):
        fixture = self.fixture()
        self.ramp(fixture)
        fixture.motor.feedback_pair = (12, 12)
        self.publish_direction(fixture, 1.51, (.42, .2, .58, .8), 'straight')
        route = fixture.nav.route
        fixture.ctl.tick()
        self.assertGreater(fixture.motor.confirmed_pair[0], 0)
        active = fixture.ctl.execution
        floor = fixture.ctl.not_before
        for _ in range(5):
            fixture.tick(distance=1.51, metric=False)
        now = fixture.clock()
        evidence = fixture.nav.follow_distance_evidence(route, now, fixture.ctl.history)
        self.assertEqual(evidence.exposure_s, route.plan.target_stamp)
        self.assertEqual(evidence.remaining_m, 0.)
        self.assertEqual(fixture.motor.confirmed_pair, (0, 0))
        self.assertEqual(fixture.motor.commands[-1].reason, 'following_speed_braking')
        self.assertIs(fixture.ctl.execution, active)
        self.assertEqual(fixture.ctl.not_before, floor)

        fixture.motor.feedback_pair = (0, 0)
        for _ in range(3):
            self.assertEqual(fixture.tick(distance=1.51, metric=False), (0, 0))
            self.assertIs(fixture.ctl.execution, active)
        now = fixture.clock()
        self.assertGreater(now - route.plan.target_stamp, fixture.nav.planner.target_age)
        self.assertIsNone(fixture.nav.follow_distance_evidence(route, now, fixture.ctl.history))
        self.assertIsNone(fixture.ctl._following_hold)
        self.assertGreater(fixture.tick(distance=1.68)[0], 0)
        self.assertIs(fixture.ctl.execution, active)
        self.assertEqual(fixture.ctl.not_before, floor)

    def test_expired_range_retains_a_nonzero_limit_until_fresh_range(self):
        fixture = self.fixture()
        self.assertEqual(self.ramp(fixture), (24, 24))
        capped = fixture.tick(distance=1.49)
        self.assertTrue(0 < capped[0] < 24)
        self.assertEqual(capped[0], capped[1])
        active = fixture.ctl.execution
        person = fixture.frontend.peek_control()[1][-1]
        log_start = len(fixture.log.rows)

        for _ in range(8):
            pair = fixture.tick(metric=False)
            self.assertTrue(0 < pair[0] == pair[1] <= capped[0], pair)
            self.assertIs(fixture.ctl.execution, active)
        now = fixture.clock()
        self.assertGreater(now - person.exposure_s, fixture.nav.planner.target_age)
        self.assertIsNone(fixture.nav.follow_distance_evidence(active.route, now, fixture.ctl.history))
        retained = [row for event, row in fixture.log.rows[log_start:]
                    if event == 'attue_follow_distance_easing' and row['retained_ceiling']]
        self.assertTrue(retained)
        for row in retained:
            self.assertEqual(row['range_exposure'], person.exposure_s)
            self.assertEqual(row['range_published'], person.published_s)

        revised = fixture.tick(distance=1.68)
        self.assertTrue(capped[0] < revised[0] == revised[1] <= 24, revised)
        self.assertIs(fixture.ctl.execution, active)

    def test_sparse_range_does_not_create_a_limit_that_never_applied(self):
        fixture = self.fixture()
        self.assertEqual(self.ramp(fixture), (24, 24))
        active = fixture.ctl.execution
        for _ in range(8):
            self.assertEqual(fixture.tick(metric=False), (24, 24))
            self.assertIs(fixture.ctl.execution, active)
        self.assertIsNone(fixture.nav.follow_distance_evidence(active.route,
                         fixture.clock(), fixture.ctl.history))
        self.assertFalse(self.easing_observed(fixture))

    def test_ordinary_tightening_between_sides_keeps_the_current_wire_pair(self):
        fixture = self.fixture()
        self.ramp(fixture)
        fixture.clock.advance()
        fixture.ctl.feedback()
        fixture.offer(distance=1.53)
        writes = len(fixture.motor.commands)

        def range_arrives():
            fixture.clock.now += .005
            fixture.offer(distance=1.49)

        fixture.motor.between_registers = range_arrives
        fixture.ctl.tick()
        same_pair = fixture.motor.confirmed_pair
        self.assertIsNone(fixture.motor.between_registers)
        self.assertEqual(len(fixture.motor.commands), writes + 1)
        self.assertGreater(same_pair[0], 0)
        later = fixture.tick(distance=1.49)
        self.assertTrue(0 < later[0] < same_pair[0], (same_pair, later))

    def test_real_arrival_between_sides_still_revokes_the_old_pair(self):
        fixture = self.fixture()
        self.ramp(fixture)
        fixture.clock.advance()
        fixture.ctl.feedback()
        fixture.offer(distance=1.53)
        writes = len(fixture.motor.commands)

        def arrival():
            fixture.clock.now += .005
            fixture.offer(distance=1.46)

        fixture.motor.between_registers = arrival
        with self.assertRaisesRegex(RuntimeError, 'following_distance'):
            fixture.ctl.tick()
        self.assertEqual(len(fixture.motor.commands), writes)
        fixture.ctl.tick()
        self.assertEqual(fixture.motor.confirmed_pair, (0, 0))

    def test_new_real_veto_still_stops_during_gradual_easing(self):
        for veto in ('contact', 'pause', 'infrared'):
            with self.subTest(veto=veto):
                fixture = self.fixture()
                self.ramp(fixture)
                self.assertGreater(fixture.tick(distance=1.51)[0], 0)
                self.assertTrue(self.easing_observed(fixture))
                if veto == 'contact':
                    cells = fixture.grid.copy()
                    cells[78:82, 32:36] = 1
                    pair = fixture.tick(distance=1.51, cells=cells)
                elif veto == 'pause':
                    fixture.hub.operator('gesture_paused')
                    pair = fixture.tick(distance=1.51)
                else:
                    pair = fixture.tick(distance=1.51, infrared='front_ir')
                self.assertEqual(pair, (0, 0))
                self.assertTrue(fixture.motor.commands[-1].stop)

    def test_wrong_owner_clock_or_range_status_cannot_tighten_this_route(self):
        fixture = self.fixture()
        self.ramp(fixture)
        fixture.clock.advance()
        fixture.ctl.feedback()
        fixture.offer(distance=1.49)
        now = fixture.clock()
        route = fixture.ctl.execution.route
        ready, people = fixture.frontend.peek_control()
        near = people[-1]
        self.assertIsNotNone(fixture.nav.follow_distance_evidence(route, now, fixture.ctl.history))
        for changed in (
            dict(identity=(1, 4, 9)),
            dict(camera_generation=near.camera_generation + 1),
            dict(exposure_s=now - fixture.nav.planner.target_age - .001),
            dict(published_s=now + .001),
            dict(xy=None, status='range_disagreement'),
        ):
            with self.subTest(changed=changed), patch.object(fixture.frontend, 'peek_control',
                    return_value=(ready, (replace(near, **changed),))):
                self.assertIsNone(fixture.nav.follow_distance_evidence(route, now, fixture.ctl.history))

    def test_target_distance_does_not_ease_a_detour_search_or_exploration(self):
        fixture = self.fixture()
        self.ramp(fixture)
        fixture.clock.advance()
        fixture.ctl.feedback()
        fixture.offer(distance=1.49)
        now = fixture.clock()
        route = fixture.ctl.execution.route
        cells = fixture.grid.copy()
        obs = route.observation
        row = int((-.25 - obs.origin[1]) / obs.resolution)
        col = int((1.45 - obs.origin[0]) / obs.resolution)
        cells[row:row+2, col:col+2] = 1
        detour = self.plan(fixture, (2.75, .25), cells=cells)
        self.assertEqual(detour.action, 'arc_left')
        self.assertFalse(detour.direct_target_translation)
        excluded = (
            detour,
            replace(route.plan, action='search_left', distance_m=0., angle_rad=.25,
                    direct_target_translation=False, search_anchor=(1, route.plan.target_stamp)),
            replace(route.plan, direct_target_translation=False, exploration_token=(1, 'waypoint')),
        )
        for plan in excluded:
            with self.subTest(action=plan.action, exploration=plan.exploration_token):
                self.assertIsNone(fixture.nav.follow_distance_evidence(replace(route, plan=plan),
                    now, fixture.ctl.history))

    def test_clear_straight_section_of_a_bypass_is_not_direct_target_translation(self):
        fixture = self.fixture()
        target = (2.45, .35)
        direct = self.plan(fixture, target)
        self.assertEqual(direct.action, "arc_left")
        self.assertTrue(direct.direct_target_translation)
        cells = fixture.grid.copy()
        obs = fixture.base.observation
        row = int((.41-obs.origin[1])/obs.resolution)
        col = int((1.13-obs.origin[0])/obs.resolution)
        cells[row,col] = 1
        bypass = self.plan(fixture, target, cells=cells)
        self.assertEqual(bypass.action, "straight")
        self.assertFalse(bypass.direct_target_translation)
        cells[row,col] = 0
        row = int((.57-obs.origin[1])/obs.resolution)
        cells[row,col] = 1
        with patch.object(fixture.nav.planner,"_last",None):
            wider = self.plan(fixture, target, cells=cells)
        self.assertEqual(wider.action, "arc_left")
        self.assertLess(wider.angle_rad/wider.distance_m,direct.angle_rad/direct.distance_m)
        self.assertFalse(wider.direct_target_translation)


if __name__ == '__main__':
    unittest.main()
