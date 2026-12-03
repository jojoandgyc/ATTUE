"""Offline wheel odometry and depth grid registration in axle coordinates."""
import math
import unittest

import numpy as np

from attue.replay import Pose, WheelReference, register_window


def wheel(t, left, right, yaw=0, *, accepted=True):
    return dict(timestamp=t,left_rpm=left,right_rpm=right,wheel_yaw_rate_deg_s=yaw,
                wheel_feedback_accepted=accepted,forward_feedback_accepted=accepted)


def blank():
    return np.full((7,7),-1,np.int8)


class WheelReferenceTests(unittest.TestCase):
    def test_rpm_metres_and_reverse(self):
        for rpm in (60,-60):
            with self.subTest(rpm=rpm):
                ref = WheelReference([wheel(2,rpm,rpm),wheel(2.25,rpm,rpm)],circumference=.8)
                pose=ref.at(2.25)
                self.assertAlmostEqual(pose.x,math.copysign(.2,rpm))
                self.assertAlmostEqual(pose.y,0)
                self.assertAlmostEqual(pose.yaw,0)

    def test_measured_right_positive_yaw_becomes_negative_odom(self):
        ref=WheelReference([wheel(2,30,-30,120),wheel(2.25,30,-30,120)])
        pose=ref.at(2.25)
        self.assertAlmostEqual(pose.x,0)
        self.assertAlmostEqual(pose.y,0)
        self.assertAlmostEqual(pose.yaw, -math.pi/6)
        self.assertAlmostEqual(ref.at(2.125).yaw,-math.pi/12)

    def test_steady_left_arc_interpolates_along_the_arc(self):
        # Mean +60 RPM at 1m circumference is 1m/s. Archive -90 deg/s means left.
        ref=WheelReference([wheel(2,48,72,-90),wheel(2.25,48,72,-90)],circumference=1)
        omega=math.pi/2
        for elapsed in (.25,.125):
            with self.subTest(elapsed=elapsed):
                pose=ref.at(2+elapsed)
                self.assertAlmostEqual(pose.x, math.sin(omega*elapsed)/omega, places=6)
                self.assertAlmostEqual(pose.y,(1-math.cos(omega*elapsed))/omega, places=6)
                self.assertAlmostEqual(pose.yaw,omega*elapsed)

    def test_no_extrapolation_or_interpolation_over_gaps(self):
        ref=WheelReference([wheel(1,60,60),wheel(1.1,60,60),
                            wheel(1.2,60,60,accepted=False),wheel(1.3,60,60),
                            wheel(2.0,60,60)],max_gap=.35)
        for query in (.9,1.15,1.2,1.25,1.7,2.1):
            with self.subTest(query=query):
                self.assertIsNone(ref.at(query))
        self.assertEqual([ref.at(t).segment for t in (1.,1.1,1.3,2.)],[0,0,1,2])
        self.assertEqual(ref.at(1.3).x,0)


class RegistrationTests(unittest.TestCase):
    # Centers x,y = -3 .. +3, indexed [row=y+3, column=x+3].
    origin=(-3.5,-3.5)
    def test_rotate_translate_and_no_wrapping(self):
        old,new=blank(),blank()
        old[4,5]=1  # World (2,1) maps to (1,-1) at axle world (1,0), yaw +90.
        old[5,4]=0  # World (1,2) maps to (2,0).
        old[3,0]=1  # World (-3,0) maps outside the grid.
        out,count=register_window([old,new],[(0,Pose(1,0,0,0)),(.2,Pose(1,1,0,math.pi/2))],
                                  1,1,1,self.origin)
        desired=blank()
        desired[2,4],desired[3,5]=1,0
        np.testing.assert_array_equal(out,desired)
        self.assertEqual(count,2)

    def test_recent_measurement_wins_and_unknown_adds_no_observation(self):
        first,middle,last=blank(),blank(),blank()
        first[3,1:5]=[1,0,1,0]
        middle[3,1:5]=[0,1,-1,-1]
        last[3,1:5]=[-1,-1,0,1]
        pose=Pose(0,0.,0.,0.)
        out,n=register_window([first,middle,last],[(1.,pose),(1.1,pose),(1.2,pose)],2,.5,1,self.origin)
        np.testing.assert_array_equal(out[3,1:5],[0,1,0,1])
        self.assertTrue(np.all(out[0]==-1))
        self.assertEqual(n,3)
        np.testing.assert_array_equal(last[3,1:5],[-1,-1,0,1])

    def test_old_or_unlocalized_views_cannot_cross_boundary(self):
        a,b,c=blank(),blank(),blank()
        a[0,0],b[1,1],c[2,2]=1,0,1
        same=Pose(0,0,0,0)
        seg=Pose(1,0,0,0)
        for obs,duration,expected_count in [([(0.,same),(1.,same),(1.25,same)],.25,2),
                                            ([(0.,same),(.1,seg),(.2,seg)],1.,2),
                                            ([(0.,same),(.1,None),(.2,same)],1.,1),
                                            ([(0.,same),(.1,same),(.2,None)],1.,1)]:
            with self.subTest(obs=obs,duration=duration):
                out,n=register_window([a,b,c],obs,2,duration,1,self.origin)
                self.assertEqual(n,expected_count)
                self.assertEqual(out[0,0],-1)
                self.assertEqual(out[1,1],0 if n==2 else -1)
                self.assertEqual(out[2,2],1)
