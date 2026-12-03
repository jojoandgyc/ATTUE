"""Map/target state transitions without inference, device opens or wheel writes."""
from dataclasses import replace
from types import SimpleNamespace
import math
import threading
import time
import unittest

import numpy as np

from attue.exploration_runtime import ExplorationJob, ExplorationWorker
from attue.live_planner import MEASURED_BODY
from attue.live_sensor import LossSearch
from attue.map_snapshot import MapSnapshot
from attue.perception import GRID_SHAPE, RESOLUTION
from attue.live_mapping import ORIGIN


class Clock:
    now = 10.
    def __call__(self):
        return self.now


def snapshot(*, epoch=(1,1), submap="sub1", revision=1, x=0., yaw=0.):
    t=np.eye(4);c,s=math.cos(yaw),math.sin(yaw)
    t[:2,:2]=((c,-s),(s,c));t[0,3]=x
    return MapSnapshot("session",submap,submap,epoch[0],epoch,revision,1,10.,10.,
                       t,np.empty((0,3)),revision,0,"odometry_only")


def observation(stamp=10.1, cap=2, pose=(0.,0.,0.), epoch=1):
    cells=np.zeros(GRID_SHAPE,np.int8)
    return SimpleNamespace(cap=cap,camera_generation=1,epoch=epoch,pose=pose,
        depth_exposure_s=stamp,origin=ORIGIN,resolution=RESOLUTION,grid=cells,
        dynamic=np.zeros(GRID_SHAPE,bool))


def direct_selector(cells,origin,resolution,start,target,body,**kw):
    # Deliberately only a state-fixture selector. Real collision-aware map
    # algorithm and local-route execution have separate integration tests.
    return SimpleNamespace(status="found",kind="last_seen",poses=(start,(*target,start[2])),goal_xy=target)


class ExplorationRuntimeTest(unittest.TestCase):
    def fixture(self, selector=direct_selector):
        clock=Clock();worker=ExplorationWorker(selector,MEASURED_BODY,clock=clock)
        snap=snapshot();worker.sight((1,2,3),(1,1),1,10.,(3.,0.),snap)
        return worker,clock,snap,LossSearch(1,(1,2,3),1,10.,1,2,10.1,10.1)

    def wait(self, worker, predicate):
        until=time.monotonic()+2.
        while not predicate() and time.monotonic()<until:
            time.sleep(.002)
        self.assertTrue(predicate(), worker.error)

    def test_fixed_world_anchor_and_original_clock_survive_new_loop_correction(self):
        targets=[]
        def selector(*args,**kw):
            targets.append(args[4]);return direct_selector(*args,**kw)
        w,c,s,loss=self.fixture(selector);w.start();self.addCleanup(w.close)
        c.now=10.1;self.assertTrue(w.submit(observation(),s,loss))
        self.wait(w,lambda:w.latest() is not None)
        first=w.latest()
        shifted=snapshot(revision=2,x=1.)
        c.now=10.2
        self.assertTrue(w.submit(observation(10.2,3),shifted,replace(loss,loss_s=10.2,loss_cap=3)))
        self.wait(w,lambda:w.latest().map_revision==2)
        self.assertEqual(targets,[(3.,0.),(3.,0.)])
        self.assertEqual(w.anchor.stamp,10.)
        self.assertEqual(w.anchor.xy_odom,(3.,0.))
        self.assertEqual(first.goal_odom,(3.,0.))
        self.assertEqual(w.latest().goal_odom,(2.,0.))

    def test_duplicate_losses_do_not_requeue_map_or_reset_episode_budget(self):
        w,c,s,loss=self.fixture();c.now=10.1
        self.assertTrue(w.submit(observation(),s,loss))
        revision=w.revision
        c.now=10.2
        self.assertFalse(w.submit(observation(),s,replace(loss,loss_cap=3,loss_s=10.2)))
        self.assertEqual(w.submitted,1);self.assertEqual(w.revision,revision)
        c.now=40.1
        self.assertFalse(w.submit(observation(40.1,999),s,replace(loss,loss_cap=999,loss_s=40.1)))
        self.assertEqual(w.anchor.stamp,10.)

    def test_pause_discards_inflight_result_and_resume_requires_new_real_anchor(self):
        entered,release=threading.Event(),threading.Event()
        def slow(*args,**kw):
            entered.set();release.wait(2.);return direct_selector(*args,**kw)
        w,c,s,loss=self.fixture(slow);w.start();self.addCleanup(w.close)
        c.now=10.1;w.submit(observation(),s,loss)
        self.assertTrue(entered.wait(1.))
        c.now=10.15;w.operator(True);w.operator(False)
        release.set();self.wait(w,lambda:w.completed==1)
        self.assertIsNone(w.latest());self.assertIsNone(w.anchor)
        c.now=10.2
        self.assertFalse(w.submit(observation(10.2,3),s,replace(loss,loss_s=10.2)))

    def test_owner_epoch_and_submap_changes_cannot_transfer_old_target(self):
        for change in ("owner","epoch","submap"):
            with self.subTest(change=change):
                w,c,s,loss=self.fixture();c.now=10.1
                if change=="owner":w.sight((2,2,9),(1,1),2,10.1,(3.,0.),s)
                if change=="epoch":s=snapshot(epoch=(1,2))
                if change=="submap":s=snapshot(submap="other")
                obs=observation(epoch=2 if change=="epoch" else 1)
                self.assertFalse(w.submit(obs,s,loss))
                self.assertIsNone(w.latest())

    def test_only_actual_goal_arrival_adds_a_visited_frontier(self):
        def frontier(*args,**kw):
            return SimpleNamespace(status='found',kind='frontier',poses=(args[3],(*args[4],0.)),goal_xy=args[4])
        w,c,s,loss=self.fixture(frontier);w.start();self.addCleanup(w.close)
        c.now=10.1;w.submit(observation(),s,loss)
        self.wait(w,lambda:w.latest() is not None)
        self.assertEqual(w.visited,[])
        c.now=10.2
        w.submit(observation(10.2,3,pose=(1.,0.,0.)),s,replace(loss,loss_cap=3,loss_s=10.2))
        self.wait(w,lambda:w.completed>=2);self.assertEqual(w.visited,[])
        c.now=10.3
        w.submit(observation(10.3,4,pose=(2.9,0.,0.)),s,replace(loss,loss_cap=4,loss_s=10.3))
        self.wait(w,lambda:w.completed>=3);self.assertEqual(w.visited,[(3.,0.)])

    def test_local_waypoint_is_short_and_rechecks_map_revision_and_heartbeat(self):
        w,c,s,loss=self.fixture();w.start();self.addCleanup(w.close)
        c.now=10.1;obs=observation();w.submit(obs,s,loss)
        self.wait(w,lambda:w.latest() is not None)
        goal=w.waypoint(obs,s,loss,c())
        self.assertAlmostEqual(goal.xy_odom[0],.6)
        self.assertEqual(goal.anchor_stamp,10.)
        self.assertEqual(goal.loss_stamp,10.1)
        self.assertEqual(goal.expires_at,40.)
        self.assertIsNone(w.waypoint(obs,snapshot(revision=2),loss,c()))
        self.assertIsNone(w.waypoint(obs,s,loss,10.5))

    def test_selector_input_is_immutable_and_sparse_map_gaps_are_not_free(self):
        captured=[]
        def selector(cells,*args,**kw):
            captured.append(cells)
            with self.assertRaises(ValueError):cells[0,0]=0
            return direct_selector(cells,*args,**kw)
        w,c,s,loss=self.fixture(selector);w.start();self.addCleanup(w.close)
        obs=observation();obs.grid[:]=-1;obs.grid[80:85,30:40]=0
        c.now=10.1;w.submit(obs,s,loss);self.wait(w,lambda:w.latest() is not None)
        self.assertTrue((captured[0]==-1).any())
        self.assertEqual((captured[0]==1).sum(),0)

    def test_nonplanar_global_solution_is_optional_failure_not_follow_authority(self):
        w,c,s,loss=self.fixture()
        t=np.eye(4);t[1:3,1:3]=((math.cos(.1),-math.sin(.1)),(math.sin(.1),math.cos(.1)))
        tilted=replace(s,T_map_from_odom=t)
        w.sight((1,2,3),(1,1),2,10.1,(3.,0.),tilted)
        c.now=10.2
        self.assertFalse(w.submit(observation(10.2,3),tilted,loss))
        self.assertEqual(w.error,"non_planar_global_snapshot")

    def test_real_global_selector_start_unknown_is_only_a_local_probe_not_a_fake_found_route(self):
        from attue.exploration_route import select_route
        w,c,s,loss=self.fixture(select_route);w.start();self.addCleanup(w.close)
        obs=observation();obs.grid[:]=-1;obs.grid[77:84,50:65]=0
        before=obs.grid.copy();c.now=10.1;w.submit(obs,s,loss)
        self.wait(w,lambda:w.latest() is not None)
        result=w.latest()
        self.assertEqual(result.status,'local_probe')
        self.assertEqual(result.global_status,'start_blocked')
        self.assertIsNotNone(w.waypoint(obs,s,loss,c()))
        np.testing.assert_array_equal(obs.grid,before)
        self.assertGreater(result.goal_odom[0],1.4)

    def test_delayed_route_lookahead_projects_actual_progress_instead_of_going_backward(self):
        w,c,s,loss=self.fixture();w.start();self.addCleanup(w.close)
        c.now=10.1;w.submit(observation(),s,loss)
        self.wait(w,lambda:w.latest() is not None)
        for x in (.35,.4,.5,.7):
            goal=w.waypoint(observation(pose=(x,0.,0.)),s,loss,c())
            self.assertAlmostEqual(goal.xy_odom[0],x+.6)

    def test_reached_anchor_phase_latches_when_robot_later_moves_away(self):
        choices=[]
        def selector(*a,**kw):
            choices.append(kw['prefer_last_seen']);return direct_selector(*a,**kw)
        w,c,s,loss=self.fixture(selector);w.start();self.addCleanup(w.close)
        c.now=10.1;w.submit(observation(pose=(2.9,0.,0.)),s,loss)
        self.wait(w,lambda:w.completed==1)
        c.now=10.2
        w.submit(observation(10.2,3,pose=(1.,0.,0.)),s,replace(loss,loss_cap=3,loss_s=10.2))
        self.wait(w,lambda:w.completed==2)
        self.assertEqual(choices,[False,False])

    def test_new_revision_only_affects_new_waypoint_not_the_finite_local_action_token(self):
        entered,release=threading.Event(),threading.Event()
        calls=[0]
        def selector(*a,**kw):
            calls[0]+=1
            if calls[0]==2:entered.set();release.wait(1.)
            return direct_selector(*a,**kw)
        w,c,s,loss=self.fixture(selector);w.start();self.addCleanup(w.close)
        c.now=10.1;w.submit(observation(),s,loss)
        self.wait(w,lambda:w.latest() is not None)
        old=w.waypoint(observation(),s,loss,c())
        newer=snapshot(revision=2,x=.1);c.now=10.2
        updated=replace(loss,loss_cap=3,loss_s=10.2)
        w.submit(observation(10.2,3),newer,updated)
        self.assertTrue(entered.wait(1.))
        self.assertTrue(w.valid(old.token,c()))
        self.assertIsNone(w.waypoint(observation(10.2,3),newer,updated,c()))
        release.set();self.wait(w,lambda:w.latest().map_revision==2)
        goal=w.waypoint(observation(10.2,3),newer,updated,c())
        self.assertEqual(goal.token[2],2)
        w.operator(True);self.assertFalse(w.valid(old.token,c()))

    def test_only_verified_submap_link_restores_quarantined_world_anchor(self):
        w,c,s,loss=self.fixture();c.now=10.1
        w.submit(observation(),s,loss)
        unproved=snapshot(epoch=(1,2),submap='sub2');c.now=10.2
        later=replace(loss,loss_cap=3,loss_s=10.2)
        self.assertFalse(w.submit(observation(10.2,3,epoch=2),unproved,later))
        self.assertIsNone(w.anchor)
        self.assertEqual(w.quarantined_anchor.stamp,10.)
        proved=replace(unproved,frame_id='sub1',revision=2,source_cap=4,
            continuity_verified=True,reference_scope=s.scope,reference_caps=(1,2),
            query_caps=(3,4),link_status='localized')
        self.assertTrue(w.submit(observation(10.2,3,epoch=2),proved,later))
        self.assertEqual(w.anchor.epoch,(1,1))
        self.assertEqual(w.anchor.stamp,10.)
        self.assertEqual(w.anchor.xy_map,(3.,0.))
        self.assertIsNone(w.quarantined_anchor)

    def test_matching_world_name_without_a_trusted_link_chain_does_not_restore_target(self):
        w,c,s,loss=self.fixture();c.now=10.1;w.submit(observation(),s,loss)
        other=('session','not-our-previous-submap','sub1',1,(1,1))
        proved=replace(snapshot(epoch=(1,2),submap='sub2'),frame_id='sub1',revision=2,source_cap=4,
            continuity_verified=True,reference_scope=other,reference_caps=(1,2),
            query_caps=(3,4),link_status='localized')
        c.now=10.2
        self.assertFalse(w.submit(observation(10.2,3,epoch=2),proved,replace(loss,loss_cap=3,loss_s=10.2)))
        self.assertIsNone(w.anchor)

    def test_graph_hints_only_add_occupied_evidence_without_making_unknown_free(self):
        captured=[]
        def selector(cells,*a,**kw):
            captured.append(cells.copy());return direct_selector(cells,*a,**kw)
        w,c,s,loss=self.fixture(selector);w.start();self.addCleanup(w.close)
        hints=replace(s,static_points_map=np.array([[2.,1.,.5],[2.,0.,.5]]))
        obs=observation();obs.grid[:]=-1;obs.grid[80:84,48:54]=0
        c.now=10.1;w.submit(obs,hints,loss);self.wait(w,lambda:w.latest() is not None)
        self.assertGreater(w.latest().map_hint_cells,0)
        self.assertTrue((captured[0]==1).any());self.assertTrue((captured[0]==-1).any())

    def test_real_world_anchor_may_precede_last_visual_without_turning_it_into_a_new_measurement(self):
        w,c,s,loss=self.fixture();w.start();self.addCleanup(w.close)
        loss=replace(loss,anchor_cap=2,anchor_s=10.05,loss_cap=3,loss_s=10.1)
        c.now=10.1;w.submit(observation(),s,loss);self.wait(w,lambda:w.latest() is not None)
        goal=w.waypoint(observation(),s,loss,c())
        self.assertEqual(goal.anchor,(2,10.05))
        self.assertEqual(goal.anchor_stamp,10.)
        self.assertEqual(goal.loss_stamp,10.1)

    def test_same_cap_rgb_depth_skew_requires_original_capture_pair_not_loose_similarity(self):
        for proof in (False,True):
            with self.subTest(proof=proof):
                w,c,s,_=self.fixture();c.now=10.1
                w.sight((1,2,3),(1,1),2,10.050945,(3.,0.),s,
                        visual_stamp=10.05 if proof else None)
                loss=LossSearch(1,(1,2,3),2,10.05,-1,3,10.1,10.1)
                self.assertEqual(w.submit(observation(),s,loss),proof)
                self.assertEqual(w.anchor.stamp,10.050945)

    def test_older_metric_requires_short_window_and_compatible_last_visual_direction(self):
        for visual_stamp,direction,accepted in ((10.2,1,True),(10.8,1,False),(10.2,-1,False)):
            with self.subTest(visual_stamp=visual_stamp,direction=direction):
                w,c,s,_=self.fixture();c.now=visual_stamp+.1
                w.sight((1,2,3),(1,1),2,10.1,(3.,3.),s)
                loss=LossSearch(1,(1,2,3),3,visual_stamp,direction,4,c.now,c.now)
                self.assertEqual(w.submit(observation(c.now,4),s,loss),accepted)

    def test_verified_new_epoch_keeps_prior_occupancy_and_original_cell_times(self):
        w,c,s,loss=self.fixture();c.now=10.1
        self.assertTrue(w.submit(observation(),s,loss));w._calculate(w.pending)
        atlas=w.atlases[s.world_scope];old=atlas.layers[(1,1)].grid
        times=old._times.copy()
        unproved=snapshot(epoch=(1,2),submap='sub2')
        proved=replace(unproved,frame_id='sub1',revision=2,source_cap=4,
            continuity_verified=True,reference_scope=s.scope,reference_caps=(1,2),
            query_caps=(3,4),link_status='localized')
        c.now=10.2;obs=observation(10.2,3,epoch=2);obs.grid[:]=-1
        self.assertTrue(w.submit(obs,proved,replace(loss,loss_cap=3,loss_s=10.2)))
        w._calculate(w.pending)
        self.assertEqual(len(atlas.layers),2)
        np.testing.assert_array_equal(old._times,times)
        self.assertEqual(old.latest_stamp,10.1)
        self.assertTrue((atlas.view(10.2,(240,240),(-6.,-6.))==0).any())

    def test_correction_without_new_depth_only_moves_placement_not_cell_source_clocks(self):
        w,c,s,loss=self.fixture();c.now=10.1
        self.assertTrue(w.submit(observation(),s,loss));w._calculate(w.pending)
        times=w.history._times.copy();shifted=snapshot(revision=2,x=.2)
        c.now=10.2
        self.assertTrue(w.submit(observation(),shifted,replace(loss,loss_cap=3,loss_s=10.2)))
        w._calculate(w.pending)
        np.testing.assert_array_equal(w.history._times,times)
        self.assertEqual(w.history.latest_stamp,10.1)
        self.assertEqual(w.atlases[s.world_scope].layers[(1,1)].map_from_odom,(.2,0.,0.))

    def test_local_probe_cannot_discard_a_known_atlas_wall_when_current_depth_has_holes(self):
        from attue.live_planner import LivePlanner
        w,c,s,loss=self.fixture();w.start();self.addCleanup(w.close)
        first=observation();first.grid[80,32]=1
        c.now=10.1;w.submit(first,s,loss);self.wait(w,lambda:w.latest() is not None)
        later=observation(10.2,3);later.grid[:]=-1;later.grid[0,0]=0
        c.now=10.2;newloss=replace(loss,loss_cap=3,loss_s=10.2)
        w.submit(later,s,newloss);self.wait(w,lambda:w.latest().source_cap==3)
        hint=w.local_hints(later,s);self.assertTrue(hint[80,32])
        static=later.grid.copy();static[hint & (static==-1)]=1
        goal=w.waypoint(later,s,newloss,c())
        plan=LivePlanner().plan(static,later.dynamic,origin=later.origin,resolution=later.resolution,
            pose_odom=later.pose,cap=3,epoch=(1,1),map_stamp=10.2,target_odom=goal.xy_odom,
            target_id=loss.identity,target_stamp=goal.anchor_stamp,now=c(),target_epoch=(1,1),
            current_grid=later.grid,navigation=goal)
        self.assertEqual(plan.action,'hold')
        # A fresh local free observation may clear that location without an
        # invented all-free map or a timeout-based obstacle deletion.
        clear=observation(10.3,4);clear.grid[:]=-1;clear.grid[79:82,31:34]=0
        c.now=10.3
        w.submit(clear,s,replace(loss,loss_cap=4,loss_s=10.3))
        self.wait(w,lambda:w.latest().source_cap==4)
        self.assertFalse(w.local_hints(clear,s)[80,32])


if __name__=="__main__":unittest.main()
