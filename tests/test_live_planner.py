import math
import os
from pathlib import Path
import unittest

import numpy as np

from attue.live_planner import LivePlanner, MEASURED_BODY
from attue.live_control import Route, local_sweep
from types import SimpleNamespace
from attue.planner import Grid, Pose, Segment, swept_clear


class LivePlannerTests(unittest.TestCase):
    origin=(-.5,-4.)
    res=.05

    def setUp(self):
        self.p=LivePlanner()
        self.g=np.zeros((160,150),np.int8)
        self.d=np.zeros_like(self.g,bool)
        j,i=np.indices(self.g.shape)
        self.x=self.origin[0]+(i+.5)*self.res
        self.y=self.origin[1]+(j+.5)*self.res

    def plan(self,point=(4.,0.),**kw):
        args=dict(origin=self.origin,resolution=self.res,pose_odom=(0.,0.,0.),
                  cap=7,epoch=(1,1),map_stamp=2.,target_id=42,target_odom=point,
                  target_stamp=1.96,now=2.01,target_epoch=(1,1))
        args.update(kw)
        return self.p.plan(self.g,self.d,**args)

    def test_straight_narrow_corridor_and_unrelated_unknown(self):
        self.g[:]=-1
        self.g[(self.x>-.35)&(self.x<3.1)&(abs(self.y)<.36)]=0
        self.g[(self.x>.05)&(self.x<2.1)&(abs(self.y)>.39)]=1
        r=self.plan()
        self.assertEqual(r.action,"straight")
        self.assertAlmostEqual(r.distance_m,1.2)
        self.assertEqual(r.angle_rad,0.)
        self.assertEqual(r.path_odom[0],(0.,0.,0.))
        self.assertAlmostEqual(r.path_odom[-1][0],r.distance_m)
        # Unobservable sensors under the solid starting chassis don't veto its leading strip.
        self.g[(self.x>.12)&(self.x<.75)&(abs(self.y)<.18)]=-1
        self.assertEqual(self.plan().action,"straight")

    def test_front_corner_and_unseen_ground_do_not_cut_a_clear_route(self):
        self.g[:]=-1
        self.g[(self.x>1.8)&(self.x<2.1)&(abs(self.y)<.5)]=0
        self.assertEqual(self.g[73,32],-1)
        r=self.plan()
        self.assertEqual(r.action,"straight")
        self.assertAlmostEqual(r.distance_m,1.2)
        view=SimpleNamespace(origin=self.origin,resolution=self.res,grid=self.g.copy())
        route=Route(r,view,self.g)
        self.assertIsNone(local_sweep(route,(0.,0.,0.),.3,0.,.15))
        self.assertEqual(self.g[73,32],-1)

    def test_raw_depth_contact_and_new_empty_exposure_override_history_and_start_clearance(self):
        fresh=self.g.copy()
        fresh[73,32]=1
        route=self.plan(current_grid=fresh)
        self.assertEqual(route.action,"hold")
        self.assertEqual(route.blocker,("occupied",73,32))
        old_plan=self.plan()
        view=SimpleNamespace(origin=self.origin,resolution=self.res,grid=fresh)
        self.assertEqual(local_sweep(Route(old_plan,view,self.g),(0.,0.,0.),.3,0.,.15),"measured_contact")
        fresh.fill(-1)
        self.assertEqual(self.plan(current_grid=fresh).reason,"no_current_depth_evidence")
        self.assertEqual(local_sweep(Route(old_plan,view,self.g),(0.,0.,0.),.3,0.,.15),
                         "no_current_depth_evidence")

    def test_partition_prefers_open_turn_and_verified_exit_over_driving_into_it(self):
        self.g[(self.x>1.20)&(self.x<1.38)&(self.y<.28)&(self.y>-.60)]=1
        r=self.plan(point=(4.,1.4))
        self.assertEqual(r.action,"pivot_left");self.assertEqual(r.distance_m,0.)
        self.assertGreater(r.angle_rad,.25)
        self.assertGreater(math.hypot(*r.path_odom[-1][:2]),.1)
        # Independent swept-rectangle routine checks the turning front and tail.
        grid=Grid.from_cells(self.g,self.res)
        good=swept_clear(grid,Pose(-self.origin[0],-self.origin[1],0),
                         Segment(0,r.angle_rad),MEASURED_BODY,
                         (4-self.origin[0],1.4-self.origin[1]),.22)
        self.assertTrue(good)
        self.g[:]=self.g[::-1].copy()
        r=self.plan(point=(4.,-1.4))
        self.assertEqual(r.action,"pivot_right")

    def test_dynamic_and_measured_start_contacts_hold_but_a_side_person_does_not(self):
        self.d[(self.x>.8)&(self.x<1.1)&(abs(self.y)<.1)]=True
        self.assertEqual(self.plan().blocker[0],"dynamic")
        self.d[:]=False
        self.g[(self.x>.8)&(self.x<1.1)&(abs(self.y)<.1)]=1
        self.assertEqual(self.plan().blocker[0],"occupied")
        self.g[:]=0
        self.d[(self.x>.8)&(self.x<1.1)&(self.y>.9)]=True
        self.assertEqual(self.plan().action,"straight")

    def test_close_front_person_can_reverse_into_unknown_but_not_an_occupied_cell(self):
        self.assertEqual(self.plan((1.25,0.)).action,"reverse")
        self.g[self.x<-.1]=-1
        self.assertEqual(self.plan((1.25,0.)).action,"reverse")
        self.g[(self.x>-.2)&(self.x<-.1)&(abs(self.y)<.4)]=1
        r=self.plan((1.25,0.))
        self.assertEqual(r.action,"hold")
        self.assertEqual(r.distance_m,0.)

    def test_world_transform_timestamps_and_bound_identity(self):
        p=(10.,-4.,math.pi/2)
        r=self.plan((10.,-1.),pose_odom=p)
        self.assertEqual(r.action,"straight");self.assertAlmostEqual(r.path_odom[-1][0],10)
        self.assertLess(r.path_odom[0][1],r.path_odom[-1][1])
        self.assertEqual(r.target_id,42);self.assertAlmostEqual(r.valid_until,2.25)
        self.assertEqual(self.plan(map_stamp=1.99).reason,"older_map")
        self.assertEqual(self.plan(now=2.251).reason,"stale_or_future_observation")
        self.assertEqual(self.plan(target_epoch=(2,1)).reason,"epoch_mismatch")
        self.assertEqual(self.plan(target_id=None).reason,"no_bound_target")
        self.assertEqual(self.plan(point=(2.4,0.)).reason,"following_distance")

    def test_follow_ring_is_about_mounted_camera_and_never_changes_body_geometry(self):
        # A person 1.4 m from the drive axle is only 0.4 m from the front camera.
        self.assertEqual(self.plan((1.4,0.)).action,"reverse")
        self.assertEqual(self.plan((2.4,0.)).action,"hold")
        self.p=LivePlanner(camera_xy=(.7,.15))
        self.assertEqual(self.plan((2.1,.15)).reason,"following_distance")
        self.d[(self.x>1.)&(self.x<1.1)&(abs(self.y)<.15)]=True
        self.assertEqual(self.plan((2.5,.15)).blocker[0],"dynamic")

    def test_pivot_front_corner_cannot_swing_through_a_side_obstacle(self):
        free=self.plan((0.,3.))
        self.assertEqual(free.action,"pivot_left")
        side=(self.x>.90)&(self.x<1.20)&(self.y>.34)&(self.y<.50)
        self.g[side]=1
        r=self.plan((0.,3.))
        self.assertFalse(r.action=="pivot_left" and r.angle_rad>.12)

    def test_fresh_obstacle_revokes_previous_route_immediately(self):
        first=self.plan()
        self.assertEqual(first.action,"straight")
        self.d[(self.x>.95)&(self.x<1.18)&(abs(self.y)<.12)]=True
        next_plan=self.plan(cap=8,map_stamp=2.05,target_stamp=2.04,now=2.06)
        self.assertEqual(next_plan.action,"hold");self.assertEqual(next_plan.distance_m,0.)
        self.assertEqual(next_plan.cap,8);self.assertEqual(next_plan.frame_id,"odom")
        self.assertEqual(next_plan.decision_stamp,2.06)


@unittest.skipUnless(os.environ.get("ATTUE_FIELD_RUN"),"set ATTUE_FIELD_RUN to the archived 14:01 run")
class RegisteredDoorwayReplay(unittest.TestCase):
    def test_cap1851_real_registered_map_bound_person_and_archived_publication(self):
        from attue.evidence_map import factory
        from attue.history_stream_replay import inputs
        from attue.navigation_shadow import MapFrame, frame_rows, raw_clocks
        run=Path(os.environ["ATTUE_FIELD_RUN"])
        root=Path(__file__).resolve().parents[1]
        products=root/"results/run1401/perception"
        traj=root/"experimental/openvins/results/history_1401/cap1008-1923"
        rows,res,origin,_,_=inputs(run,products/"snapshots.npz",traj,1008,1851,1000)
        frames=frame_rows(products/"frames.csv")
        sensor=factory(run); planner=LivePlanner()
        planner.warmup(origin,res)
        for row in rows:
            rec=frames[row.cap]; pair=float(rec["sampled_at"])
            f=MapFrame(row.cap,row.camera_generation,row.odom_epoch,row.exposure_s,row.pose,row.grid,origin,res,
                       pair,row.color_us,row.device_us)
            static,dynamic=sensor(f)
        self.assertEqual(row.cap,1851)
        published,targets,ranges,_=raw_clocks(run)
        target_at,identity,valid=targets[row.cap,pair]
        self.assertTrue(valid);self.assertEqual(identity,("1","1","1"))
        self.assertEqual(rec["target_status"],"valid")
        ready=max(target_at,published[(f.camera_generation,pair,row.color_us,row.device_us)],ranges[(row.cap,pair)])
        tx,ty=float(rec["target_x_m"]),float(rec["target_y_m"])
        x,y,a=row.pose
        target=(x+math.cos(a)*tx-math.sin(a)*ty,y+math.sin(a)*tx+math.cos(a)*ty)
        epoch=(f.camera_generation,f.epoch)
        result=planner.plan(static,dynamic,origin=origin,resolution=res,pose_odom=row.pose,cap=row.cap,
                            epoch=epoch,map_stamp=f.depth_host_s,target_odom=target,target_id=identity,
                            target_stamp=f.depth_host_s,now=ready,target_epoch=epoch,current_grid=row.grid)
        # CAP1851 starts with the target about 20 degrees to camera right.
        self.assertLess(math.atan2(ty,tx-1.),math.radians(-15))
        self.assertEqual(result.action,"arc_right")
        self.assertGreater(result.distance_m,.05)
        self.assertLess(result.angle_rad,0.)
        arc=Segment(result.distance_m,result.angle_rad)
        end=arc.advance(Pose(0.,0.,0.),1.)
        rx=tx-end.x-math.cos(end.yaw)
        ry=ty-end.y-math.sin(end.yaw)
        self.assertLess(abs(math.hypot(rx,ry)-1.4),.035)
        self.assertLess(abs(math.remainder(math.atan2(ry,rx)-end.yaw,2*math.pi)),math.radians(3))
        # Independent swept-rectangle check of real returns and the target disk.
        contacts=(row.grid==1)|(static==1)|dynamic
        grid=Grid.from_cells(contacts.astype(np.int8),res)
        self.assertTrue(swept_clear(grid,Pose(-origin[0],-origin[1],0.),arc,MEASURED_BODY,
                                    (tx-origin[0],ty-origin[1]),.22))
        self.assertLess(ready,result.valid_until)


if __name__=="__main__":
    unittest.main()
