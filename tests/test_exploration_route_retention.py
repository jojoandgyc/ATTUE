"""Actual worker thread: computation limits keep hints, never certify new space.

All observations below are synthetic geometry with original, advancing source
clocks. The selector is the real fine-grid solver with an intentionally tiny
second budget; local sweep decisions remain the production LivePlanner.
"""
from dataclasses import replace
import math
import time
import unittest

import numpy as np

from attue.exploration_route import select_route
from attue.exploration_runtime import ExplorationWorker
from attue.live_planner import LivePlanner,MEASURED_BODY
from attue.live_sensor import LossSearch
from attue.planner import Grid,Pose,Segment,swept_clear
import test_exploration_runtime as fixture


class ExplorationRouteRetentionTest(unittest.TestCase):
    def setup_worker(self,*,ttl=30.,first_full=True):
        calls=[]
        def selector(cells,origin,resolution,start,target,body,**kwargs):
            budget=kwargs.copy()
            if calls or not first_full:budget['max_expansions']=1
            result=select_route(cells,origin,resolution,start,target,body,**budget)
            calls.append(dict(status=result.status,kind=result.kind,expanded=result.expanded,
                              source_cells=cells.copy(),prefer_last_seen=kwargs.get('prefer_last_seen')))
            return result
        clock=fixture.Clock();snap=fixture.snapshot()
        worker=ExplorationWorker(selector,MEASURED_BODY,clock=clock,ttl=ttl).start()
        self.addCleanup(worker.close)
        worker.sight((1,2,3),(1,1),1,10.,(3.,0.),snap)
        loss=LossSearch(1,(1,2,3),1,10.,1,2,10.1,10.1)
        return worker,clock,snap,loss,calls

    def submit(self,w,c,s,loss,obs,*,accepted=True):
        c.now=obs.depth_exposure_s
        count=w.completed
        self.assertEqual(w.submit(obs,s,loss),accepted)
        until=time.monotonic()+3.
        while w.completed==count and w.error is None and time.monotonic()<until:
            time.sleep(.002)
        self.assertIsNone(w.error)
        self.assertGreater(w.completed,count)
        return w.latest()

    def found(self,*,ttl=30.):
        w,c,s,loss,calls=self.setup_worker(ttl=ttl)
        first=self.submit(w,c,s,loss,fixture.observation())
        self.assertEqual((first.status,first.kind),('found','last_seen'))
        return w,c,s,loss,calls,first

    def local_plan(self,w,c,s,loss,obs):
        goal=w.waypoint(obs,s,loss,c())
        self.assertIsNotNone(goal)
        static=obs.grid.copy()
        hint=w.local_hints(obs,s)
        if hint is not None:static[hint & (static==-1)]=1
        return LivePlanner().plan(static,obs.dynamic,origin=obs.origin,resolution=obs.resolution,
            pose_odom=obs.pose,cap=obs.cap,epoch=(obs.camera_generation,obs.epoch),
            map_stamp=obs.depth_exposure_s,target_odom=goal.xy_odom,target_id=loss.identity,
            target_stamp=goal.anchor_stamp,now=c(),target_epoch=(obs.camera_generation,obs.epoch),
            current_grid=obs.grid,navigation=goal)

    def test_real_budget_exhaustion_keeps_first_geometry_clock_and_clear_local_progress(self):
        w,c,s,loss,calls,first=self.found()
        newer=replace(loss,loss_cap=3,loss_s=10.2)
        obs=fixture.observation(10.2,3)
        result=self.submit(w,c,s,newer,obs)
        self.assertEqual(calls[-1]['status'],'search_limit')
        self.assertEqual(result.global_status,'search_limit')
        self.assertEqual(result.status,'retained_route')
        self.assertEqual(result.poses_odom,first.poses_odom)
        self.assertEqual(result.goal_odom,first.goal_odom)
        self.assertEqual((result.route_source_cap,result.route_source_stamp),(2,10.1))
        self.assertEqual((result.source_cap,result.source_stamp),(3,10.2))
        self.assertEqual((first.source_cap,first.source_stamp),(2,10.1))
        plan=self.local_plan(w,c,s,newer,obs)
        self.assertNotEqual(plan.action,'hold')
        self.assertGreater(plan.distance_m,0.)
        self.assertEqual(plan.map_stamp,10.2)
        self.assertEqual(plan.target_stamp,10.)
        self.assertEqual(plan.authority_stamp,10.2)

    def test_new_occupied_depth_remains_in_retained_result_and_local_planner_blocks_it(self):
        w,c,s,loss,calls,first=self.found()
        # A measured partition just beyond the starting chassis, not an
        # artificial contact already under it. Global search can run out of
        # budget, while the local sweep must still stop before this new wall.
        obs=fixture.observation(10.2,3);obs.grid[68:92,35:37]=1
        newer=replace(loss,loss_cap=3,loss_s=10.2)
        result=self.submit(w,c,s,newer,obs)
        self.assertEqual(result.status,'retained_route')
        self.assertEqual(result.global_status,'search_limit')
        self.assertTrue((result.map_cells==1).any())
        self.assertTrue(w.local_hints(obs,s)[80,35])
        self.assertEqual(result.route_source_stamp,first.source_stamp)
        plan=self.local_plan(w,c,s,newer,obs)
        grid=Grid.from_cells(obs.grid,obs.resolution)
        start=Pose(-obs.origin[0],-obs.origin[1],0.)
        self.assertFalse(swept_clear(grid,start,Segment(.6,0.),MEASURED_BODY,(99.,99.),0.))
        # Retained geometry is only a hint: a safe short prefix or a pivot is
        # legitimate, but executing the obsolete straight route is not.
        if plan.action!='hold':
            self.assertTrue(swept_clear(grid,start,Segment(plan.distance_m,plan.angle_rad),
                                        MEASURED_BODY,(99.,99.),0.))
        self.assertLess(plan.distance_m,.6)

    def test_original_route_ttl_is_not_refreshed_by_repeated_budget_failures(self):
        w,c,s,loss,calls,first=self.found(ttl=.25)
        for cap,stamp in ((3,10.2),(4,10.35)):
            result=self.submit(w,c,s,replace(loss,loss_cap=cap,loss_s=stamp),fixture.observation(stamp,cap))
            self.assertEqual(result.status,'retained_route')
            self.assertEqual(result.route_source_stamp,10.1)
        result=self.submit(w,c,s,replace(loss,loss_cap=5,loss_s=10.351),fixture.observation(10.351,5))
        self.assertNotEqual(result.status,'retained_route')
        self.assertEqual(result.global_status,'search_limit')
        self.assertEqual((first.route_source_cap,first.route_source_stamp),(2,10.1))
        self.assertEqual(result.route_source_stamp,10.351)

    def test_new_map_revision_does_not_reuse_old_geometry_even_in_same_world(self):
        w,c,s,loss,calls,first=self.found()
        updated=fixture.snapshot(revision=2,x=.10)
        newer=replace(loss,loss_cap=3,loss_s=10.2)
        result=self.submit(w,c,updated,newer,fixture.observation(10.2,3))
        self.assertNotEqual(result.status,'retained_route')
        self.assertEqual(result.map_revision,2)
        self.assertEqual(result.route_source_stamp,10.2)
        # Already accepted finite local segments have their own guards; this
        # checks NEW geometry reuse, not a gratuitous cancellation of execution.

    def test_unproved_new_epoch_is_mapping_only_and_cannot_retain_active_route(self):
        w,c,s,loss,calls,first=self.found()
        private=fixture.snapshot(epoch=(1,2),submap='unproved')
        newer=replace(loss,loss_cap=3,loss_s=10.2)
        result=self.submit(w,c,private,newer,fixture.observation(10.2,3,epoch=2),accepted=False)
        self.assertIsNone(result)
        self.assertIsNone(w.anchor)
        self.assertIsNotNone(w.quarantined_anchor)
        self.assertIsNone(w.waypoint(fixture.observation(10.2,3,epoch=2),private,newer,c()))

    def test_fresh_owner_change_never_borrows_previous_person_geometry(self):
        w,c,s,loss,calls,first=self.found()
        c.now=10.15;w.sight((9,8,7),(1,1),3,10.15,(4.,0.),s)
        newloss=LossSearch(1,(9,8,7),3,10.15,1,4,10.2,10.2)
        result=self.submit(w,c,s,newloss,fixture.observation(10.2,4))
        self.assertNotEqual(result.status,'retained_route')
        self.assertEqual(result.route_source_stamp,10.2)
        self.assertEqual(w.anchor.identity,(9,8,7))
        self.assertEqual(result.loss_anchor,(3,10.15))

    def test_pause_and_resume_alone_cannot_restore_an_old_route(self):
        w,c,s,loss,calls,first=self.found()
        c.now=10.15;w.operator(True);w.operator(False)
        newer=replace(loss,loss_cap=3,loss_s=10.2)
        obs=fixture.observation(10.2,3)
        self.assertIsNone(self.submit(w,c,s,newer,obs,accepted=False))
        self.assertIsNone(w.waypoint(obs,s,newer,c()))
        self.assertIsNone(w.anchor)

    def test_arrived_last_seen_phase_does_not_recycle_its_old_approach_route(self):
        w,c,s,loss,calls,first=self.found()
        newer=replace(loss,loss_cap=3,loss_s=10.2)
        obs=fixture.observation(10.2,3,pose=(2.9,0.,0.))
        result=self.submit(w,c,s,newer,obs)
        self.assertTrue(w._last_seen_reached)
        self.assertFalse(calls[-1]['prefer_last_seen'])
        self.assertNotEqual(result.status,'retained_route')
        self.assertEqual(result.route_source_stamp,10.2)
        self.assertEqual(first.kind,'last_seen')

    def test_large_observed_world_can_hint_far_frontier_without_claiming_found_route(self):
        w,c,s,loss,calls=self.setup_worker(first_full=False)
        # This explicitly synthetic GLOBAL coverage represents observations
        # accumulated around the car; it is not an instantaneous camera image.
        obs=fixture.observation();obs.origin=(-6.,-6.)
        obs.grid=np.full((240,240),-1,np.int8);obs.grid[10:-10,10:-10]=0
        obs.dynamic=np.zeros(obs.grid.shape,bool)
        original=obs.grid.copy()
        result=self.submit(w,c,s,loss,obs)
        self.assertEqual(result.global_status,'search_limit')
        self.assertEqual(result.status,'local_probe')
        self.assertGreater(math.dist(result.goal_odom,obs.pose[:2]),4.)
        self.assertLessEqual(math.dist(result.goal_odom,obs.pose[:2]),math.sqrt(2)*12.)
        np.testing.assert_array_equal(obs.grid,original)
        plan=self.local_plan(w,c,s,loss,obs)
        self.assertNotEqual(plan.action,'hold')
        self.assertLessEqual(abs(plan.distance_m),1.2)


if __name__=='__main__':unittest.main()
