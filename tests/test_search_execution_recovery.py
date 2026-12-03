"""Actual Hub/Nav/Executor search revocation; memory wheel writes only.

A finite admitted search may outlive sensor source TTL, but an explicit sighting
or another loss episode makes its directional premise obsolete. No device opens.
"""
import unittest
from dataclasses import replace

import test_active_search_pipeline as active
import test_fast_control_handoff2124 as handoff
from test_perception import target


class PairedSearchMotor(handoff.PairedMemoryMotor):
    def __init__(self, clock):
        super().__init__(clock)
        self.pair = (0, 0)

    def write(self, intent):
        result = super().write(intent)
        self.pair = self.confirmed_pair
        return result


@unittest.skipUnless((active.LEGACY / 'continuous_follow/navigation_runtime.py').is_file(),
                     'uses the board pure wheel model, never opens a motor')
class SearchExecutionRecoveryTest(unittest.TestCase):
    def fixture(self, *, search=True):
        f = active.ActiveSearchPipelineTest()
        f.setUp()
        self.addCleanup(f.nav.close)
        f.motor = PairedSearchMotor(f.clock)
        f.ctl.motor = f.motor
        f.motor.guard = f.ctl.guard
        f.cycle(.15 if search else .5)
        if search:
            f.cycle()
            self.assertLess(f.motor.pair[0], f.motor.pair[1])
            self.assertEqual(f.ctl.execution.route.plan.action, 'search_left')
        else:
            self.assertGreater(min(f.motor.pair), 0)
        return f

    def observation(self, f, *, center=None):
        """Publish a real joined detector event while the planner stays delayed."""
        stamp = f.clock()
        f.cap += 1
        f.hub.image(f.cap, stamp, 1, f.image)
        event = target(f.cap, stamp)
        person = event['target']
        if center is None:
            person.update(last_seen_at=f.last_seen, detected=False,
                          status='searching', bbox=None, reason='no_real_detection')
            event['candidates'] = []
        else:
            f.last_seen = stamp
            person['bbox'] = [center-.08, .2, center+.08, .8]
            event['candidates'][0]['bbox'] = person['bbox']
        f.hub.target(person, event['candidates'])
        f.hub.infrared(None, stamp)

    def tick_without_plan(self, f):
        stamp = f.clock()
        f.hub.infrared(None, stamp)
        f.ctl.history.append((stamp, 0, 0, True))
        f.ctl.tick()
        f.clock.tick += 1
        return f.motor.pair

    def test_same_identity_positive_redetection_cancels_old_search_without_waiting_for_new_plan(self):
        f = self.fixture()
        old = f.ctl.execution.route
        original_owner = old.plan.target_id
        self.observation(f, center=.85)
        self.assertIsNone(f.hub.loss_search(None))
        self.assertEqual(f.hub.authority()[1], original_owner)
        for _ in range(4):
            self.assertEqual(self.tick_without_plan(f), (0, 0))
        self.assertIsNone(f.ctl.execution)
        reasons = [fields['reason'] for kind, fields in f.log.rows if kind == 'attue_tick']
        self.assertEqual(reasons[-4:], ['loss_search_ended'] * 4)

    def test_new_episode_with_same_owner_and_side_cannot_revive_old_search(self):
        f = self.fixture()
        old = f.ctl.execution.route
        self.observation(f, center=.15)
        f.clock.tick += 1
        self.observation(f)
        current_loss = f.hub.loss_search(None)
        self.assertIsNotNone(current_loss)
        self.assertEqual(current_loss.identity, old.plan.target_id)
        self.assertNotEqual(current_loss.anchor, old.plan.search_anchor)
        for _ in range(4):
            self.assertEqual(self.tick_without_plan(f), (0, 0))
        self.assertIsNone(f.ctl.execution)
        # A fresh mapped sighting supplies a real pose for the next search; the
        # delayed one above intentionally had no corresponding mapper result.
        f.cycle(.15)
        left, right = f.cycle()
        self.assertLess(left, right)
        self.assertNotEqual(f.ctl.execution.route.plan.search_anchor, old.plan.search_anchor)

    def test_expired_detector_authority_alone_does_not_cancel_finite_search(self):
        f = self.fixture()
        action = f.ctl.execution
        for _ in range(8):
            left, right = self.tick_without_plan(f)
            self.assertLess(left, right)
            self.assertIs(f.ctl.execution, action)
        self.assertIsNone(f.hub.loss_search(None))  # admission heartbeat has expired
        self.assertIsNotNone(f.hub._loss)          # no real episode-ending event
        self.assertGreater(f.clock(), action.route.plan.valid_until)

    def test_ordinary_follow_detector_gap_or_positive_sighting_does_not_revoke(self):
        for center in (None, .5):
            with self.subTest(center=center):
                f = self.fixture(search=False)
                action = f.ctl.execution
                self.observation(f, center=center)
                for _ in range(8):
                    self.assertGreater(min(self.tick_without_plan(f)), 0)
                    self.assertIs(f.ctl.execution, action)

    def test_redetection_between_register_guards_cancels_old_search_pair(self):
        f = self.fixture()
        before = len(f.motor.commands)
        f.motor.between_registers = lambda: self.observation(f, center=.85)
        with self.assertRaisesRegex(RuntimeError, 'loss_search_ended'):
            self.tick_without_plan(f)
        self.assertEqual(len(f.motor.commands), before)
        self.assertIsNone(f.ctl.execution)

    def test_ready_new_follow_plan_updates_directly_instead_of_old_search_stop(self):
        f = self.fixture()
        before = len(f.motor.commands)
        left, right = f.cycle(.85)
        self.assertGreater(left, right)
        self.assertTrue(any((left, right)))
        self.assertNotEqual(f.ctl.execution.route.plan.action, 'search_left')
        self.assertTrue(all(not cmd.stop for cmd in f.motor.commands[before:]))

    def test_repeated_old_search_veto_does_not_reject_delayed_fresh_follow(self):
        f = self.fixture()
        old = f.ctl.execution.route
        self.observation(f, center=.5)  # true positive source at 10.10
        positive_at, cap = f.clock(), f.cap
        for tick in (3, 4):  # old search polled at 10.15 and 10.20
            f.clock.tick = tick
            self.assertEqual(self.tick_without_plan(f), (0, 0))
        # The planner delivers this same actual source later, still fresh.
        f.clock.tick = 4.88
        plan = replace(old.plan, action='straight', reason='collision_checked_route',
                       cap=cap, map_stamp=positive_at, target_stamp=positive_at,
                       decision_stamp=f.clock(), valid_until=positive_at+.25,
                       search_anchor=None, distance_m=.4, angle_rad=0., path_odom=())
        observation = replace(old.observation, cap=cap,
                              depth_exposure_s=positive_at, color_exposure_s=positive_at,
                              published_at=f.clock())
        f.nav._publish(replace(old, plan=plan, observation=observation, accepted_at=None))
        f.clock.tick = 5
        pair = self.tick_without_plan(f)
        self.assertGreater(min(pair), 0)
        self.assertEqual(f.ctl.execution.route.plan.cap, cap)
        self.assertEqual(f.ctl.not_before, positive_at)

    def test_search_end_clock_is_original_event_not_later_heartbeat(self):
        f = self.fixture()
        old = f.ctl.execution.route.plan
        self.observation(f, center=.15)
        positive_at = f.clock()
        f.clock.tick += 1
        self.observation(f)
        f.clock.tick += 1
        self.observation(f)
        self.assertEqual(f.hub.execution_invalidation_at(old, 'loss_search_ended'), positive_at)
        self.assertIsNone(f.hub.execution_invalidation_at(old, 'localization_restarting'))

    def test_pause_resume_cannot_revive_old_search_or_block_delayed_new_follow(self):
        f = self.fixture()
        old = f.ctl.execution.route
        paused_at = f.clock()
        f.hub.operator('gesture_paused')
        self.assertEqual(self.tick_without_plan(f), (0, 0))
        f.hub.operator(None)
        # Resume alone cannot resurrect the revoked search segment.
        self.assertEqual(self.tick_without_plan(f), (0, 0))
        self.observation(f, center=.5)
        positive_at, cap = f.clock(), f.cap
        for tick in (5, 6):
            f.clock.tick = tick
            self.assertEqual(self.tick_without_plan(f), (0, 0))
        f.clock.tick = 6.88
        plan = replace(old.plan, action='straight', reason='collision_checked_route',
                       cap=cap, map_stamp=positive_at, target_stamp=positive_at,
                       decision_stamp=f.clock(), valid_until=positive_at+.25,
                       search_anchor=None, distance_m=.4, angle_rad=0., path_odom=())
        observation = replace(old.observation, cap=cap,
                              depth_exposure_s=positive_at, color_exposure_s=positive_at,
                              published_at=f.clock())
        f.nav._publish(replace(old, plan=plan, observation=observation, accepted_at=None))
        f.clock.tick = 7
        self.assertGreater(min(self.tick_without_plan(f)), 0)
        self.assertEqual(f.hub.execution_invalidation_at(old.plan, 'loss_search_ended'), paused_at)
        self.assertEqual(f.ctl.not_before, paused_at)
