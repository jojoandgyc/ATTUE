"""Full-body synthetic closed-loop rollout; never real vehicle validation."""
import math
import unittest

import numpy as np

from scripts.audit_exploration_rollout import (budget_audit, partition_rollout,
                                              inplace_frontier_rollout,floor,BODY)
from attue.exploration_runtime import ExplorationWorker
from attue.exploration_route import select_route


class ExplorationRolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.partition=partition_rollout()
        cls.frontier=inplace_frontier_rollout()
        cls.fine_partition=partition_rollout(fine_grid=True)
        cls.actual_fine_partition=partition_rollout(fine_grid=True,use_global_fixture=False)

    def test_real_global_search_budget_finds_partition_route(self):
        small,normal=budget_audit()
        self.assertEqual((small['limit'],small['status']),(192,'found'))
        self.assertEqual((normal['limit'],normal['status'],normal['kind']),
                         (3000,'found','last_seen'))
        self.assertLessEqual(small['expanded'],192)
        self.assertEqual(normal['expanded'],small['expanded'])
        self.assertGreater(normal['poses'],100)

    def test_five_centimetre_actual_map_budget_and_full_local_closed_loop(self):
        small,normal=budget_audit(fine_grid=True)
        self.assertEqual((small['resolution'],small['limit'],small['status']),(.05,192,'found'))
        self.assertLessEqual(small['expanded'],192)
        self.assertEqual(normal['expanded'],small['expanded'])
        result=self.fine_partition
        self.assertEqual(result['resolution'],.05)
        self.assertEqual(result['global_budget'],192)
        self.assertGreater(result['max_y'],5.,result['trace'][-8:])
        self.assertTrue(result['reached_last_seen'],result['trace'][-8:])
        self.assertTrue(result['switched_to_frontiers'])
        self.assertTrue(result['observed_frontier'],result['trace'][-8:])

    def test_actual_checked_local_segments_traverse_partition_then_observe_frontier(self):
        result=self.partition
        self.assertGreater(result['max_y'],5.,result['trace'][-8:])
        self.assertTrue(result['reached_last_seen'],result['trace'][-8:])
        self.assertTrue(result['switched_to_frontiers'])
        self.assertTrue(result['observed_frontier'],result['trace'][-8:])
        self.assertTrue(any(s['prefer_last_seen'] is False for s in result['selections']))
        # The harness independently checks every full-world body sweep of
        # exactly the segment returned by the actual local planner.
        self.assertTrue(any(abs(r['distance'])>.1 for r in result['trace']))

    def test_same_xy_real_frontier_path_hands_off_yaw_instead_of_disappearing(self):
        result=self.frontier
        self.assertEqual((result['original_status'],result['original_kind'],result['original_poses']),
                         ('found','frontier',21))
        self.assertLess(result['total_translation'],1e-8)
        self.assertGreater(result['total_angle'],math.radians(80))
        self.assertLess(result['total_angle'],math.radians(100))
        self.assertLess(abs(math.remainder(result['final_pose'][2]-math.pi/2,2*math.pi)),
                        math.radians(8))
        self.assertTrue(result['visits'],result['trace'])
        for row in result['trace']:
            if abs(row['angle'])>0:
                self.assertAlmostEqual(row['waypoint_yaw'],math.pi/2,places=5)

    def test_frontier_visit_requires_pose_heading_and_new_grid_after_last_turn(self):
        result=self.frontier
        self.assertTrue(result['visits'],result['trace'])
        visit=result['visits'][0]
        self.assertLess(math.dist(visit['pose'][:2],visit['goal']),.20)
        self.assertLess(abs(math.remainder(visit['pose'][2]-math.pi/2,2*math.pi)),math.radians(8))
        turns=[r for r in result['trace'] if abs(r['angle'])>0]
        self.assertTrue(turns)
        self.assertGreater(visit['stamp'],turns[-1]['stamp'])
        self.assertGreater(visit['cap'],turns[-1]['cap'])

    def test_nearby_frontier_hint_is_an_observation_pose_not_a_receding_edge(self):
        cells=floor();cells[1:-1,45:-1]=-1
        cells=np.repeat(np.repeat(cells,4,axis=0),4,axis=1)
        worker=ExplorationWorker(select_route,BODY,resolution=.05)
        self.addCleanup(worker.close)
        start=(7.75,2.7,0.)
        hint=worker._frontier_hint(cells,(0.,0.),.05,start,(7.9,2.7),())
        self.assertIsNotNone(hint)
        xy,yaw=hint
        self.assertLess(math.dist(xy,start[:2]),.30)
        self.assertLess(xy[0]+BODY.front,9.)
        self.assertAlmostEqual(yaw,0.)

    def test_actual_five_centimetre_worker_atlas_completes_without_promoting_a_prefix_to_anchor(self):
        result=self.actual_fine_partition
        self.assertEqual(result['selector_map'],'actual_worker_atlas')
        self.assertEqual((result['resolution'],result['global_budget']),(.05,192))
        self.assertEqual(result['original_anchor'],result['final_anchor'])
        self.assertTrue(result['reached_last_seen'],result['trace'][-8:])
        self.assertTrue(result['switched_to_frontiers'])
        self.assertTrue(result['observed_frontier'],result['trace'][-8:])
        self.assertGreater(result['max_y'],5.)
        partial=[s for s in result['selections'] if s['status']=='partial_route']
        self.assertTrue(partial,result['selections'])
        self.assertTrue(any(math.dist(s['goal'],s['target'])>.25 for s in partial))
        for selection in result['selections']:
            self.assertEqual(selection['target'],(7.9,2.7))
        first_frontier_phase=next(i for i,s in enumerate(result['selections'])
                                 if s['prefer_last_seen'] is False)
        self.assertTrue(any(math.dist(s['start'][:2],s['target'])<.25
                            for s in result['selections'][:first_frontier_phase+1]))


if __name__=='__main__':unittest.main()
