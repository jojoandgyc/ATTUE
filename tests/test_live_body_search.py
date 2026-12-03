import math
import unittest
from dataclasses import replace

from attue.action_execution import fresh_candidate, source_not_older
from attue.live_body_follow import build_body_follow, is_body_follow
from attue.live_body_search import build_body_search
from attue.live_planner import LivePlanner
from attue.live_sensor import LossSearch
import test_live_body_follow as fixtures
import test_loss_search as loss_fixtures
import test_execution_clocked_loop as clocked


class BodySearchTest(unittest.TestCase):
    def setUp(self):
        self.ready = fixtures.BodyFollowTest.ready()
        self.search = LossSearch(1, (1, 2, 4), 93, 9.85, -1, 101, 10.06, 10.10, observed=True)
        self.wheels = ((9.8, 0., 0., True), (9.99, 0., 0., True), (10.10, 0., 0., True))

    def build(self, *, search=None, ready=None, wheels=None, now=10.14):
        return build_body_search(LivePlanner(), self.ready if ready is None else ready,
                                 self.search if search is None else search,
                                 self.wheels if wheels is None else wheels, fixtures.Model(), now)

    def test_supported_search_retains_anchor_and_deadline_with_zero_translation(self):
        for side, action in ((1, 'search_left'), (-1, 'search_right')):
            with self.subTest(side=side):
                route, reason = self.build(search=replace(self.search, direction=side))
                self.assertIsNone(reason)
                self.assertTrue(is_body_follow(route))
                plan = route.plan
                self.assertEqual((plan.action, plan.distance_m), (action, 0.))
                self.assertGreater(plan.angle_rad * side, 0.)
                self.assertLessEqual(abs(plan.angle_rad), math.radians(22.5))
                self.assertEqual(plan.search_anchor, self.search.anchor)
                self.assertEqual(plan.target_stamp, self.search.anchor_s)
                self.assertEqual(plan.map_stamp, self.ready.packet.depth_exposure_s)
                self.assertEqual(plan.search_deadline_s, self.search.anchor_s + self.search.duration_s)

    def test_loss_heartbeat_can_replace_same_cap_depth_but_cannot_reopen_before_stop(self):
        route, _ = self.build()
        sighting_depth = replace(route, plan=replace(route.plan, search_anchor=None, authority_stamp=None,
                                 target_stamp=self.search.anchor_s + .0001))
        self.assertTrue(source_not_older(route, sighting_depth))
        self.assertTrue(fresh_candidate(route, 10.14, self.search.anchor_s))
        self.assertFalse(fresh_candidate(route, 10.14, self.search.anchor_s + .0001))

    def test_expired_episode_stale_depth_and_unobserved_loss(self):
        for update, reason in ((dict(observed=False), 'waiting_for_observed_loss'),
                               (dict(direction=8), 'waiting_for_observed_loss'),
                               (dict(generation=2), 'owner_or_camera_changed'),
                               (dict(anchor_s=7.), 'stale_or_future_observation'),
                               (dict(loss_received_s=10.15), 'stale_or_future_observation')):
            with self.subTest(update=update):
                self.assertEqual(self.build(search=replace(self.search, **update)), (None, reason))
        self.assertEqual(self.build(now=10.31), (None, 'stale_or_future_observation'))

    def test_centered_loss_selects_an_observed_feasible_sweep(self):
        route, reason = self.build(search=replace(self.search, direction=0))
        self.assertIsNone(reason)
        self.assertEqual(route.plan.action, "search_left")

    def test_new_sighting_and_operator_pause_revoke_live_body_search(self):
        for event in ('sighting', 'pause'):
            with self.subTest(event=event):
                run = loss_fixtures.LossSearchTest()
                run.setUp()
                run.detector(9.85, .8)
                search = run.detector(10.06)
                route, reason = self.build(search=search)
                self.assertIsNone(reason)
                self.assertIsNone(run.hub.route_interlock(10.14, 1, route.plan))
                if event == 'sighting':
                    run.detector(10.17, .8)
                    expected = 'loss_search_ended'
                else:
                    run.hub.operator('gesture_paused')
                    expected = 'gesture_paused'
                self.assertEqual(run.hub.execution_interlock(run.clock, 1, route.plan), expected)

    def test_priority_scan_to_visible_handoff_on_running_motor_loop(self):
        for event in ('reacquired', 'opposing_motion', 'wrong_owner', 'missing', 'front_ir', 'slow_guard'):
            with self.subTest(event=event):
                harness = clocked.ExecutionClockedLoopTest()
                f, clock, motor, calls = harness.make()
                clock.now = 10.14
                f.ctl.history.extend(self.wheels)
                scan, _ = self.build()
                f.state.candidate = scan
                def active_fault(route):
                    if f.state.hard:
                        return f.state.hard
                    return 'loss_search_ended' if route is scan and clock() >= 10.17 else None
                f.state.active_route_interlock = active_fault
                f.state.feedback_priority_snapshot = lambda now, active: (f.state.candidate, active_fault(active))
                f.state.execution_invalidation_at = lambda reason, route: 10.17
                def reacquire():
                    identity = (7, 4, 9) if event == 'wrong_owner' else self.search.identity
                    person = replace(fixtures.BodyFollowTest.person, cap=102, exposure_s=10.17,
                                     published_s=10.17, identity=identity)
                    candidate, reason = build_body_follow(LivePlanner(), self.ready, person,
                                             f.ctl.history, fixtures.Model(), clock())
                    self.assertIsNone(reason)
                    f.state.candidate = None if event == 'missing' else candidate
                    if event == 'front_ir':
                        f.state.hard = 'front_ir'
                    if event == 'opposing_motion':
                        f.ctl.history.append((clock(), 3., -3., True))
                    if event == 'slow_guard':
                        emit = f.log.emit
                        def slow_emit(kind, **fields):
                            emit(kind, **fields)
                            if kind == 'attue_tick' and fields['cap'] == candidate.plan.cap:
                                clock.advance(.055)
                        f.log.emit = slow_emit
                clock.events.append((10.17, reacquire))
                harness.run_loop(f, clock, duration=.12)
                self.assertFalse(motor.commands[0].stop)
                self.assertEqual(motor.commands[0].reason, 'search_right')
                if event == 'reacquired':
                    self.assertEqual(motor.commands[1].reason, 'straight')
                    self.assertTrue(all(value > 0 for value in
                                        (motor.commands[1].left_rpm, motor.commands[1].right_rpm)))
                else:
                    self.assertTrue(motor.commands[1].stop)
                    if event == 'opposing_motion':
                        self.assertEqual(motor.commands[1].reason, 'direction_transition')
                    if event == 'slow_guard':
                        self.assertEqual(motor.commands[1].reason, 'attue_pair_withdrawn')

    def test_measured_and_retained_walls_block_but_unknown_does_not(self):
        for ready in (fixtures.BodyFollowTest.ready(wall=True), fixtures.BodyFollowTest.ready(retained_wall=True)):
            self.assertEqual(self.build(ready=ready), (None, 'search_sweep_blocked'))
        self.assertEqual(self.build(ready=fixtures.BodyFollowTest.ready(outage=True)),
                         (None, 'no_current_depth_evidence'))
        self.assertIsNotNone(self.build(ready=fixtures.BodyFollowTest.ready(unknown=True))[0])

    def test_wheel_gap_and_reversal_do_not_replenish_angle(self):
        self.assertEqual(self.build(wheels=self.wheels[-1:]), (None, 'wheel_history_gap'))
        # Equal positive and negative turns total 66 degrees; net yaw is zero.
        self.search = replace(self.search, anchor_s=9.65)
        wheels = ((9.65, -61.5, 61.5, True), (9.82, 61.5, -61.5, True),
                  (9.99, 0., 0., True), (10.10, 0., 0., True))
        self.assertEqual(self.build(wheels=wheels), (None, 'search_angle_complete'))
