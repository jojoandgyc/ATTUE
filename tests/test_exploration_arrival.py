"""Local exploration arrival uses axle XY and optional view heading, not person PI.

Pure synthetic geometry only: no motor, sensor, model, thread or device starts.
"""
import math
from types import SimpleNamespace
import unittest

import numpy as np

from attue.live_planner import LivePlanner,MEASURED_BODY
from attue.planner import Grid,Pose,Segment,swept_clear


class ExplorationArrivalTest(unittest.TestCase):
    origin=(-.5,-4.)
    resolution=.05

    def setUp(self):
        self.grid=np.zeros((160,150),np.int8)
        self.dynamic=np.zeros(self.grid.shape,bool)
        rr,cc=np.indices(self.grid.shape)
        self.x=self.origin[0]+(cc+.5)*self.resolution
        self.y=self.origin[1]+(rr+.5)*self.resolution

    def plan(self,xy=(0.,0.),*,heading=None,pose=(0.,0.,0.),navigation=True):
        owner=(1,3,5)
        nav=SimpleNamespace(identity=owner,anchor=(1,1.),anchor_stamp=1.,loss_stamp=1.95,
            expires_at=31.,token=('synthetic_exploration',1),xy_odom=xy,kind='frontier',yaw_odom=heading)
        return LivePlanner().plan(self.grid,self.dynamic,origin=self.origin,resolution=self.resolution,
            pose_odom=pose,cap=7,epoch=(1,1),map_stamp=2.,target_odom=xy,target_id=owner,
            target_stamp=1. if navigation else 1.96,now=2.01,target_epoch=(1,1),
            current_grid=self.grid,navigation=nav if navigation else None)

    def test_250_258_and_270mm_distance_keep_making_forward_progress(self):
        for distance in (.25,.258,.27):
            with self.subTest(distance=distance):
                result=self.plan((distance,0.))
                self.assertEqual(result.action,'straight')
                self.assertGreater(result.distance_m,0.)
                self.assertNotEqual(result.reason,'following_distance')
                endpoint=result.path_odom[-1]
                self.assertLess(math.dist(endpoint[:2],(distance,0.)),.20)

    def test_same_xy_ninety_degree_view_goal_generates_short_pure_pivot(self):
        for direction in (1,-1):
            with self.subTest(direction=direction):
                result=self.plan(heading=direction*math.pi/2)
                self.assertEqual(result.action,'pivot_left' if direction>0 else 'pivot_right')
                self.assertEqual(result.reason,'exploration_observation_turn')
                self.assertEqual(result.distance_m,0.)
                self.assertGreater(result.angle_rad*direction,0.)
                self.assertLessEqual(abs(result.angle_rad),math.radians(22.5)+1e-9)
                self.assertTrue(all(p[:2]==(0.,0.) for p in result.path_odom))
                observed=Grid.from_cells(((self.grid==1)|self.dynamic).astype(np.int8),self.resolution)
                self.assertTrue(swept_clear(observed,Pose(-self.origin[0],-self.origin[1],0.),
                    Segment(0.,result.angle_rad),MEASURED_BODY,(-1000.,-1000.),0.))

    def test_arrival_requires_heading_within_eight_degrees_when_present(self):
        for error_deg in (0.,7.99,8.):
            with self.subTest(error_deg=error_deg):
                result=self.plan((.19,0.),heading=math.radians(error_deg))
                self.assertEqual(result.action,'hold')
                self.assertEqual(result.reason,'exploration_waypoint_reached')
        self.assertNotEqual(self.plan((.19,0.),heading=math.radians(8.1)).action,'hold')
        self.assertEqual(self.plan((.19,0.)).reason,'exploration_waypoint_reached')

    def test_measured_and_dynamic_wall_block_full_turning_front_corner(self):
        wall=(self.x>.95)&(self.x<1.2)&(self.y>.34)&(self.y<.46)
        for layer in ('current','dynamic'):
            with self.subTest(layer=layer):
                self.grid.fill(0);self.dynamic.fill(False)
                if layer=='current':self.grid[wall]=1
                else:self.dynamic[wall]=True
                result=self.plan(heading=math.pi/2)
                self.assertEqual(result.action,'hold')
                self.assertEqual(result.reason,'exploration_observation_turn_blocked')
                self.assertIsNotNone(result.blocker)

    def test_existing_local_unknown_policy_allows_turn_without_mutating_source(self):
        self.grid.fill(-1);self.grid[80,60]=0
        original=self.grid.copy()
        result=self.plan(heading=math.pi/2)
        self.assertEqual(result.action,'pivot_left')
        np.testing.assert_array_equal(self.grid,original)
        self.grid.fill(-1)
        self.assertEqual(self.plan(heading=math.pi/2).reason,'no_current_depth_evidence')

    def test_normal_follow_ring_remains_1p4m_from_front_camera(self):
        result=self.plan((2.4,0.),navigation=False)
        self.assertEqual(result.action,'hold')
        self.assertEqual(result.reason,'following_distance')
        self.assertGreater(self.plan((3.,0.),navigation=False).distance_m,0.)
        self.assertLess(self.plan((1.4,0.),navigation=False).distance_m,0.)

    def test_goal_heading_is_ignored_while_still_far_from_xy_goal(self):
        ordinary=self.plan((2.,0.))
        headed=self.plan((2.,0.),heading=math.pi/2)
        self.assertEqual((ordinary.action,ordinary.distance_m,ordinary.angle_rad),
                         (headed.action,headed.distance_m,headed.angle_rad))

    def test_heading_and_pivot_path_respect_world_axle_pose(self):
        pose=(4.,-3.,math.pi/2)
        result=self.plan(pose[:2],heading=math.pi,pose=pose)
        self.assertEqual(result.action,'pivot_left')
        self.assertTrue(all(p[:2]==pose[:2] for p in result.path_odom))
        self.assertAlmostEqual(result.path_odom[0][2],pose[2])
        self.assertAlmostEqual(result.path_odom[-1][2],pose[2]+result.angle_rad)
