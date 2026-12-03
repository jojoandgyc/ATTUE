"""Real background-worker transitions retain measured submaps and world visits."""
from dataclasses import replace
from types import SimpleNamespace
import time
import unittest

import numpy as np

from attue.exploration_runtime import ExplorationWorker
from attue.live_planner import MEASURED_BODY
from attue.live_sensor import LossSearch
import test_exploration_runtime as fixtures


class ExplorationMigrationTest(unittest.TestCase):
    def worker(self,*,frontier=False):
        def selector(cells,origin,resolution,start,target,body,**kwargs):
            return SimpleNamespace(status='found',kind='frontier' if frontier else 'last_seen',
                poses=(start,(*target,0.)),goal_xy=target)
        clock=fixtures.Clock()
        worker=ExplorationWorker(selector,MEASURED_BODY,clock=clock)
        self.addCleanup(worker.close)
        snapshot=fixtures.snapshot()
        worker.sight((1,2,3),(1,1),1,10.,(3.,0.),snapshot)
        worker.start()
        loss=LossSearch(1,(1,2,3),1,10.,1,2,10.1,10.1)
        return worker,clock,snapshot,loss

    def complete(self,worker,count):
        deadline=time.monotonic()+2.
        while worker.completed<count and worker.error is None and time.monotonic()<deadline:
            time.sleep(.002)
        self.assertIsNone(worker.error)
        self.assertGreaterEqual(worker.completed,count)

    def unproved(self):
        return fixtures.snapshot(epoch=(1,2),submap='sub2')

    def proved(self,old,unproved):
        return replace(unproved,frame_id=old.frame_id,revision=2,source_cap=4,
            continuity_verified=True,reference_scope=old.scope,reference_caps=(1,2),
            query_caps=(3,4),link_status='localized')

    def test_quarantined_loss_accumulates_1400_wall_cells_then_linked_unknown_preserves_ring(self):
        w,c,old,loss=self.worker()
        c.now=10.1
        self.assertTrue(w.submit(fixtures.observation(),old,loss))
        self.complete(w,1)
        private=self.unproved()
        c.now=10.2
        wall=fixtures.observation(10.2,3,epoch=2)
        wall.grid[:]=-1
        wall.grid[40:75,25:65]=1
        nextloss=replace(loss,loss_cap=3,loss_s=10.2)
        self.assertFalse(w.submit(wall,private,nextloss))
        self.complete(w,2)
        self.assertIsNone(w.latest())
        self.assertIsNone(w.anchor)
        self.assertIsNotNone(w.quarantined_anchor)
        provisional=w.atlases[private.world_scope]
        original=provisional.layers[(1,2)].grid
        times=original._times.copy()
        codes=original._codes.copy()
        self.assertEqual(int((codes==1).sum()),1400)
        c.now=10.3
        empty=fixtures.observation(10.3,4,epoch=2)
        empty.grid[:]=-1
        proof=self.proved(old,private)
        self.assertTrue(w.submit(empty,proof,replace(loss,loss_cap=4,loss_s=10.3)))
        self.complete(w,3)
        common=w.atlases[old.world_scope]
        self.assertIs(common.layers[(1,2)].grid,original)
        self.assertNotIn((1,2),provisional.layers)
        np.testing.assert_array_equal(original._times,times)
        np.testing.assert_array_equal(original._codes,codes)
        self.assertEqual(set(original._times[original._codes==1]),{10.2})
        result=w.latest()
        self.assertIsNotNone(result)
        self.assertEqual(int((result.map_cells==1).sum()),1400)
        self.assertEqual(result.source_stamp,10.3)
        # New unknown exposure advances the frame, never the old wall's time.
        self.assertEqual(original.latest_stamp,10.3)

    def test_unverified_epoch_remains_a_mapping_only_isolated_atlas(self):
        w,c,old,loss=self.worker()
        c.now=10.1;w.submit(fixtures.observation(),old,loss)
        self.complete(w,1)
        common=w.atlases[old.world_scope]
        before=list(common.layers)
        private=self.unproved()
        c.now=10.2
        obs=fixtures.observation(10.2,3,epoch=2)
        obs.grid[:]=-1;obs.grid[40:75,25:65]=1
        self.assertFalse(w.submit(obs,private,replace(loss,loss_cap=3,loss_s=10.2)))
        self.complete(w,2)
        self.assertEqual(list(common.layers),before)
        self.assertNotIn((1,2),common.layers)
        self.assertEqual(int((w.atlases[private.world_scope].layers[(1,2)].grid._codes==1).sum()),1400)
        self.assertIsNone(w.latest())
        self.assertIsNone(w.waypoint(obs,private,loss,c()))

    def visit_frontier(self):
        w,c,old,loss=self.worker(frontier=True)
        c.now=10.1;w.submit(fixtures.observation(),old,loss)
        self.complete(w,1)
        c.now=10.2
        w.submit(fixtures.observation(10.2,3,pose=(2.9,0.,0.)),old,
                 replace(loss,loss_cap=3,loss_s=10.2))
        self.complete(w,2)
        self.assertEqual(w.visited,[(3.,0.)])
        return w,c,old,loss

    def test_same_identity_private_sighting_restores_prior_visits_only_after_actual_world_proof(self):
        w,c,old,loss=self.visit_frontier()
        private=self.unproved()
        c.now=10.3
        w.sight(loss.identity,(1,2),3,10.3,(3.,0.),private)
        self.assertEqual(w.visited,[])
        # Real observations in a private frame may be mapped, but cannot make
        # old-world coordinates active in this unproved local frame.
        c.now=10.4
        private_loss=LossSearch(1,loss.identity,3,10.3,1,4,10.4,10.4)
        w.submit(fixtures.observation(10.4,4,epoch=2),private,private_loss)
        self.complete(w,3)
        self.assertEqual(w.visited,[])
        c.now=10.5
        proof=self.proved(old,private)
        self.assertTrue(w.submit(fixtures.observation(10.5,5,epoch=2),proof,
            replace(private_loss,loss_cap=5,loss_s=10.5)))
        self.complete(w,4)
        self.assertEqual(w.visited,[(3.,0.)])
        self.assertEqual(w.latest().visited_count,1)

    def test_identity_change_clears_visit_cache_instead_of_reusing_old_person_search(self):
        w,c,old,loss=self.visit_frontier()
        private=self.unproved()
        c.now=10.3;w.sight(loss.identity,(1,2),3,10.3,(3.,0.),private)
        c.now=10.4;w.sight((9,8,7),(1,2),4,10.4,(3.,0.),private)
        self.assertEqual(w.visited,[])
        c.now=10.5;w.sight(loss.identity,(1,1),5,10.5,(3.,0.),old)
        self.assertEqual(w.visited,[])

    def test_explicit_pause_resets_visit_cache_but_new_loss_episode_alone_does_not(self):
        w,c,old,loss=self.visit_frontier()
        c.now=10.3;w.sight(loss.identity,(1,1),4,10.3,(3.,0.),old)
        self.assertEqual(w.visited,[(3.,0.)])
        c.now=10.4;w.operator(True);w.operator(False)
        c.now=10.5;w.sight(loss.identity,(1,1),5,10.5,(3.,0.),old)
        self.assertEqual(w.visited,[])


if __name__=='__main__':
    unittest.main()
