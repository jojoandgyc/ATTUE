"""World hints must pass the real local planner and executor; memory motor only."""
import time
import unittest

import numpy as np

from attue.exploration_route import select_route
from attue.exploration_runtime import ExplorationWorker
from attue.live_planner import MEASURED_BODY
import test_active_search_pipeline as fixture
from test_exploration_runtime import direct_selector


@unittest.skipUnless((fixture.LEGACY/'continuous_follow/navigation_runtime.py').is_file(),
                     'uses board pure types without any device interface')
class ExplorationPipelineTest(unittest.TestCase):
    def setup(self, selector=direct_selector):
        f=fixture.ActiveSearchPipelineTest();f.setUp()
        w=ExplorationWorker(selector,MEASURED_BODY,clock=f.clock).start()
        self.addCleanup(w.close);self.addCleanup(f.nav.close)
        f.nav.explorer=w
        f.cycle(.5)
        f.cycle()
        deadline=time.monotonic()+5.
        while w.latest() is None and time.monotonic()<deadline:time.sleep(.002)
        self.assertIsNotNone(w.latest(),w.error)
        f.nav.step()
        f.ctl.history.append((f.clock(),0.,0.,True))
        f.ctl.tick()
        return f,w

    def test_world_hint_enters_real_local_route_and_writer_without_fake_positive(self):
        f,w=self.setup(select_route)
        self.assertIsNone(f.hub.authority()[1])
        self.assertIsNotNone(f.nav.route.plan.exploration_token)
        self.assertEqual(f.nav.route.plan.target_stamp,10.)
        self.assertEqual(f.nav.route.plan.authority_stamp,10.05)
        self.assertNotEqual(f.nav.route.plan.action,'hold')
        for _ in range(4):f.cycle()
        self.assertTrue(any(f.motor.pair))
        self.assertTrue(any(k=='attue_execution_admitted' for k,_ in f.log.rows))

    def test_expired_three_second_scan_does_not_forge_new_target_or_disable_world_goal(self):
        f,w=self.setup()
        for _ in range(65):f.cycle()
        self.assertIsNone(f.hub.loss_search(f.clock()))
        self.assertIsNotNone(f.hub.exploration_support(f.clock()))
        self.assertIsNotNone(f.nav.route.plan.exploration_token)
        self.assertEqual(f.nav.route.plan.target_stamp,10.)
        self.assertGreater(f.nav.route.plan.authority_stamp,13.)
        self.assertGreater(f.nav.route.plan.valid_until,f.nav.route.plan.authority_stamp)
        self.assertEqual(w.anchor.cap,1)
        self.assertTrue(any(f.motor.pair))

    def test_pause_then_resume_cannot_revive_the_world_search_without_real_sighting(self):
        f,w=self.setup()
        f.hub.operator('gesture_paused');self.assertEqual(f.cycle(),(0,0))
        f.hub.operator(None)
        for _ in range(5):self.assertEqual(f.cycle(),(0,0))
        self.assertIsNone(w.anchor)
        self.assertIsNone(w.latest())
        self.assertGreater(min(f.cycle(.5)),0)
        self.assertIsNone(f.nav.route.plan.exploration_token)

    def test_new_current_obstacle_overrides_valid_global_hint(self):
        f,w=self.setup()
        f.grid[:]=1
        self.assertEqual(f.cycle(),(0,0))
        self.assertEqual(f.nav.route.plan.action,'hold')
        self.assertIsNone(f.ctl.execution)

    def test_new_local_epoch_revokes_old_search_without_transferring_goal_coordinates(self):
        f,w=self.setup()
        for _ in range(64):f.cycle()
        old=f.nav.route.plan.exploration_token
        self.assertIsNotNone(old)
        f.mapping_epoch=2
        self.assertEqual(f.cycle(),(0,0))
        self.assertFalse(w.valid(old,f.clock()))
        self.assertIsNone(w.anchor)
        for _ in range(3):self.assertEqual(f.cycle(),(0,0))

    def test_frozen_original_depth_cannot_admit_endless_new_exploration_segments(self):
        f,w=self.setup()
        for _ in range(185):pair=f.cycle(map_updated=False)
        self.assertEqual(pair,(0,0))
        self.assertIsNone(f.ctl.execution)
        # The source was never re-timestamped to match negative heartbeats.
        self.assertLess(f.nav.route.plan.map_stamp,10.2)


if __name__=='__main__':unittest.main()
