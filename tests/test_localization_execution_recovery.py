"""A repeated reset status cannot move the admission barrier past new captures."""
from dataclasses import replace
import unittest

import test_action_publication as fixtures


class LocalizationExecutionRecoveryTest(unittest.TestCase):
    def fixture(self):
        f = fixtures.ActionPublicationTest()
        f.setUp()
        f.route = replace(f.route, plan=replace(f.route.plan, distance_m=.5))
        return f

    def route(self, f, stamp, *, epoch=(1, 1), cap=2):
        return replace(f.route, accepted_at=None, plan=replace(f.route.plan,
            cap=cap, epoch=epoch, map_stamp=stamp, target_stamp=stamp,
            valid_until=stamp+.25))

    def test_status_poll_between_exposure_and_handoff_does_not_reject_new_source(self):
        f = self.fixture()
        f.until(10.02)
        f.nav._publish(None, "localization_restarting")
        f.ctl.tick()
        # Reset occurred before this source; it is fresh when handed off at
        # .244. A repeated control poll must not shift the floor to .200.
        source = self.route(f, 10.06)
        f.until(10.20)
        f.ctl.tick()
        f.until(10.244)
        f.nav._publish(source)
        f.until(10.32)  # first writer tick is beyond the original source lease
        f.ctl.tick()
        self.assertGreater(min(f.ctl.last_pair), 0)
        self.assertEqual(f.ctl.not_before, 10.02)
        self.assertEqual(f.ctl.execution.admitted_at, 10.244)
        self.assertEqual(f.ctl.execution.route.plan.map_stamp, 10.06)
        self.assertEqual(f.ctl.execution.route.plan.valid_until, 10.31)

    def test_repeat_publication_in_one_reset_episode_keeps_first_event(self):
        f = self.fixture()
        for stamp in (10.02, 10.08, 10.15, 10.20):
            f.until(stamp)
            f.nav._publish(None, "localization_restarting")
            f.ctl.tick()
        f.until(10.244)
        f.nav._publish(self.route(f, 10.06))
        f.until(10.28)
        f.ctl.tick()
        self.assertGreater(min(f.ctl.last_pair), 0)
        self.assertEqual(f.ctl.not_before, 10.02)

    def test_new_reset_revokes_old_action_and_only_new_source_can_resume(self):
        f = self.fixture()
        f.nav._publish(f.route)
        f.ctl.tick()
        self.assertGreater(min(f.ctl.last_pair), 0)
        f.until(10.05)
        f.nav._publish(None, "localization_restarting")
        f.ctl.tick()
        self.assertEqual(f.ctl.last_pair, (0, 0))
        f.until(10.10)
        f.nav._publish(self.route(f, 10.01))
        f.ctl.tick()
        self.assertEqual(f.ctl.last_pair, (0, 0))
        f.until(10.15)
        f.nav._publish(self.route(f, 10.12, cap=3))
        f.ctl.tick()
        self.assertGreater(min(f.ctl.last_pair), 0)
        # A separate reset after recovery establishes a new event boundary.
        f.until(10.20)
        f.nav._publish(None, "localization_restarting")
        f.ctl.tick()
        self.assertEqual(f.ctl.not_before, 10.20)
        self.assertEqual(f.ctl.last_pair, (0, 0))

    def test_changed_epoch_is_a_new_reset_even_without_intermediate_ready_plan(self):
        f = self.fixture()
        f.until(10.02)
        f.nav._publish(None, "localization_restarting")
        f.ctl.tick()
        f.until(10.10)
        f.nav.epoch = (1, 2)
        f.nav._publish(None, "localization_restarting")
        f.ctl.tick()
        f.until(10.20)
        f.nav._publish(self.route(f, 10.06, epoch=(1, 2)))
        f.ctl.tick()
        self.assertEqual(f.ctl.last_pair, (0, 0))
        self.assertEqual(f.ctl.not_before, 10.10)
        f.until(10.24)
        f.nav._publish(self.route(f, 10.15, epoch=(1, 2), cap=3))
        f.until(10.30)
        f.ctl.tick()
        self.assertGreater(min(f.ctl.last_pair), 0)


if __name__ == "__main__":
    unittest.main()
