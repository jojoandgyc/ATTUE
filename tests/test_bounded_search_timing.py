"""Search commands through the real writer with simulated encoder feedback."""
from dataclasses import replace
import math
import unittest

import test_active_search_pipeline as active


@unittest.skipUnless((active.LEGACY/'continuous_follow/navigation_runtime.py').is_file(),
                     'requires the pure board wheel model')
class BoundedSearchTimingTest(unittest.TestCase):
    def fixture(self):
        f = active.ActiveSearchPipelineTest()
        f.setUp()
        self.addCleanup(f.nav.close)
        f.ctl.model = replace(f.ctl.model,left_yaw_scale=.5225,right_yaw_scale=.5424)
        f.cycle(.15)
        return f

    def test_search_ramps_each_wheel_and_measured_simulated_angle_is_visible(self):
        f = self.fixture()
        first = f.cycle()
        self.assertEqual(first,(-1,1))
        action = f.ctl.execution
        self.assertEqual(action.route.plan.distance_m,0.)
        pairs, yaw = [first], 0.
        for _ in range(34):
            previous = f.motor.pair
            yaw += math.degrees(f.ctl.model.motion(*previous)[1])*.05
            pairs.append(f.cycle(map_updated=False,callback=False,feedback=previous))
        self.assertEqual(pairs[:5],[(-rpm,rpm) for rpm in range(1,6)])
        self.assertTrue(all(left == -right and abs(left) <= 5 for left,right in pairs))
        self.assertGreater(yaw,15.)
        self.assertLessEqual(yaw,math.degrees(action.route.plan.angle_rad)+.1)
        self.assertEqual(pairs[-1],(0,0))

    def test_map_and_negative_heartbeats_cannot_extend_the_real_sighting_window(self):
        f = self.fixture()
        anchor = f.last_seen
        for _ in range(63):
            f.cycle()
        command_history = [i for i in f.motor.commands if i.behavior=='SEARCH' and not i.stop]
        self.assertGreater(len(command_history),6)
        self.assertTrue(all(i.issued_at < anchor+3. for i in command_history))
        self.assertEqual(f.motor.pair,(0,0))
        self.assertIsNone(f.ctl.execution)

    def test_search_waits_for_opposite_wheel_direction_to_settle(self):
        f = self.fixture()
        self.assertEqual(f.cycle(feedback=(4,-4)),(0,0))
        self.assertIsNotNone(f.ctl.execution)
        self.assertEqual(f.cycle(feedback=(0,0)),(-1,1))

    def test_early_ticks_keep_fractional_search_acceleration(self):
        f = self.fixture()
        for tick in (.2,.7):
            f.clock.tick = tick
            self.assertEqual(f.cycle(),(0,0))
            self.assertIsNotNone(f.ctl.execution)
        f.clock.tick = 1.2
        self.assertEqual(f.cycle(),(-1,1))

    def test_confirmed_partial_stop_requires_new_sources_in_the_current_epoch(self):
        for epoch in (1,2):
            with self.subTest(epoch=epoch):
                f = self.fixture()
                old = f.ctl.execution.route
                feedback = [dict(timestamp=stamp,left_rpm=0.,right_rpm=0.) for stamp in (10.07,10.10)]
                f.ctl.confirm_partial_stop(old,10.04,10.10,feedback)
                self.assertEqual(tuple(f.ctl.history),((10.07,0.,0.,True),(10.10,0.,0.,True)))
                self.assertEqual(f.ctl.last_pair,(0,0))
                self.assertFalse(f.ctl._fresh_candidate(old,10.11))
                f.mapping_epoch = epoch
                f.clock.tick = 3
                self.assertGreater(min(f.cycle(.5)),0)
                self.assertEqual(f.ctl.execution.route.plan.epoch,(1,epoch))
                if epoch != 1:
                    f.nav._publish(old)
                    self.assertEqual(f.nav.execution_read(f.clock()),(None,"localization_restarting"))
