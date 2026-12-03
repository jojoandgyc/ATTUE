"""Visible RGB yaw through the real paired control guards, with simulated wheels."""
from dataclasses import replace
import math
from threading import Event
from types import SimpleNamespace
import unittest

from attue.live_control import Executor
from attue.live_sensor import VisibleBearing
from test_pair_braking_preview import route_for
from test_pair_feedback_schedule import Clock, MotionIntent, State, Trace, WheelModel


class PairedMemoryMotor:
    def __init__(self, clock):
        self.clock = clock
        self.commands = []
        self.partial_sides = []
        self.between_registers = None

    def write(self, intent):
        if not intent.stop:
            self.guard(intent,pair_start=True)
            self.partial_sides.append(intent.right_rpm)
            if self.between_registers is not None:
                callback,self.between_registers = self.between_registers,None
                callback()
            self.guard(intent)
            self.partial_sides.append(intent.left_rpm)
        self.commands.append(intent)
        return dict(acknowledged=True,completed_at=self.clock())


class AlignmentState(State):
    bearing = None
    obstacle = None
    interlock_callback = None

    def alignment_bearing(self, now):
        return self.bearing

    def validate_execution(self,*args,**kwargs):
        return self.obstacle

    def alignment_bearing_interlock(self, now, bearing):
        if self.interlock_callback is not None:
            callback,self.interlock_callback = self.interlock_callback,None
            callback()
        return None if bearing==self.bearing else 'alignment_bearing_superseded'


class VisibleAlignmentExecutorTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock(10.)
        self.model = WheelModel(.816814,.5225,.5424,300)
        self.motor = PairedMemoryMotor(self.clock)
        self.log = Trace(self.clock,0.)
        self.state = AlignmentState(None)
        cfg = SimpleNamespace(max_rpm=24,acceleration_rpm_s=100.,deceleration_rpm_s=60.)
        self.ctl = Executor(self.motor,self.model,cfg,self.state,self.log,Event(),MotionIntent,None,clock=self.clock)
        self.ctl.history.append((9.90,0,0,True))
        self.motor.guard = self.ctl.guard
        self.cap = 0

    def observe(self,error,*,age=.030,epoch=(1,'body_alignment'),owner=(1,1,1),new_route=True):
        now = self.clock()
        self.cap += 1
        stamp = now-age
        self.state.bearing = VisibleBearing(self.cap,1,owner,stamp,now,error)
        if new_route and error:
            angle = math.atan(1.8*error)
            signed_prefix = min(abs(angle),math.radians(24.))*-math.copysign(1.,error)
            route = route_for(now-.025,target_stamp=stamp,cap=self.cap,distance=0.,angle=signed_prefix,
                              epoch=epoch,owner=owner,action='align_visible',ready=now)
            self.state.route = replace(route,plan=replace(route.plan,bearing=self.state.bearing,
                                       bearing_error=error,bearing_angle_rad=angle))

    def tick(self, error, *, feedback=(0,0), advance=.05, **kwargs):
        self.observe(error,**kwargs)
        self.ctl.history.append((self.clock(),*feedback,True))
        self.ctl.tick()
        commanded = self.ctl.last_pair
        self.clock.advance(advance)
        return commanded

    def test_center_band_and_real_left_right_motion_are_separate_from_search(self):
        self.assertEqual(self.tick(.11),(0,0))
        self.assertEqual(self.tick(.30),(1,-1))
        self.assertEqual(self.tick(.30),(2,-2))
        self.assertEqual(self.tick(.07),(0,0))
        self.assertEqual(self.tick(-.11),(0,0))
        self.assertEqual(self.tick(-.30),(-1,1))
        self.assertEqual(self.tick(-.30),(-2,2))
        moving = [i for i in self.motor.commands if not i.stop]
        self.assertTrue(all(i.behavior == 'FOLLOW' and i.reason == 'align_visible' for i in moving))

    def test_old_pixel_error_brakes_only_toward_center_using_wheel_measurement(self):
        self.assertEqual(self.tick(.30),(1,-1))
        for _ in range(5):
            self.tick(.25,feedback=(5,-5))
        for _ in range(4):
            self.ctl.history.append((self.clock(),5,-5,True))
            self.clock.advance(.05)
        # Delayed but still admissible +14% frame while already turning right.
        # Measured rotation plus coast consumes its remaining angle to 8%.
        self.assertEqual(self.tick(.14,age=.24,feedback=(5,-5)),(0,0))
        # A predicted crossover is allowed to remove steering only.
        self.assertEqual(self.tick(.14,age=.24,feedback=(5,-5)),(0,0))
        self.assertTrue(any(row['reason']=='alignment_braking' for row in self.log.rows if row['event']=='attue_tick'))

    def test_real_opposite_reacquisition_waits_for_wheels_to_settle(self):
        self.tick(.30)
        self.assertEqual(self.tick(-.30,feedback=(4,-4)),(0,0))
        self.assertEqual(self.tick(-.30,feedback=(0,0)),(-1,1))

    def test_rgb_map_and_localization_updates_do_not_reset_alignment_deadline(self):
        self.assertEqual(self.tick(.38),(1,-1))
        started = self.ctl._alignment.started_at
        for index in range(72):
            pair = self.tick(.38,epoch=(1,'body_alignment' if index<12 else 'refreshed'))
            self.assertEqual(self.ctl._alignment.started_at,started)
            self.assertEqual(sum(pair),0)
        moving = [i for i in self.motor.commands if not i.stop]
        self.assertGreater(len(moving),8)
        self.assertTrue(all(i.issued_at<started+3. and abs(i.left_rpm)<=5 for i in moving))
        self.assertEqual(pair,(0,0))

    def test_physical_rotation_budget_stops_repeated_frames_before_three_seconds(self):
        self.tick(.39)
        for index in range(52):
            pair = self.tick(.39,feedback=(5,-5))
            if pair == (0,0):
                break
        self.assertEqual(pair,(0,0))
        self.assertLess(self.clock(),13.)
        self.assertGreater(index,20)
        self.assertTrue(self.ctl._alignment.exhausted)
        self.assertEqual(self.tick(.39,feedback=(0,0)),(0,0))

    def test_new_same_side_observation_between_sides_keeps_safe_pair(self):
        self.motor.between_registers = lambda: (self.clock.advance(.015),self.observe(.26,new_route=False))
        self.assertEqual(self.tick(.35),(1,-1))
        self.assertEqual(self.motor.partial_sides,[-1,1])

    def test_final_exact_snapshot_rechecks_a_compatible_racing_frame(self):
        self.state.interlock_callback = lambda: (self.clock.advance(.015),self.observe(.26,new_route=False))
        self.assertEqual(self.tick(.35),(1,-1))
        self.assertEqual(self.motor.partial_sides,[-1,1])

    def test_final_exact_snapshot_stops_a_racing_centered_frame_before_right(self):
        self.state.interlock_callback = lambda: (self.clock.advance(.015),self.observe(.02,new_route=False))
        with self.assertRaisesRegex(RuntimeError,'new_action_revoked_pair'):
            self.tick(.35)
        self.assertFalse(self.motor.partial_sides)

    def test_bearing_interlock_wait_cannot_skip_original_wire_deadline(self):
        self.state.interlock_callback = lambda: self.clock.advance(.35)
        with self.assertRaisesRegex(RuntimeError,'execution_changed_or_transaction_expired'):
            self.tick(.35)
        self.assertFalse(self.motor.partial_sides)

    def test_repeated_centered_state_does_not_expire_new_bracketed_sources(self):
        self.state.hard = 'alignment_centered'
        for _ in range(5):
            self.assertEqual(self.tick(.02,age=.24),(0,0))
        self.assertEqual(self.ctl.not_before,-math.inf)
        self.state.hard = None
        self.assertEqual(self.tick(.30,age=.17),(1,-1))

    def test_follow_handoff_does_not_treat_yaw_rpm_as_forward_acceleration(self):
        for _ in range(5):
            turn = self.tick(.35)
        self.assertEqual(turn,(5,-5))
        now = self.clock()
        self.state.route = route_for(now-.025,target_stamp=now-.02,cap=self.cap+1,distance=.60,
                                     angle=0.,owner=(1,1,1),action='straight',ready=now)
        self.ctl.history.append((now,0,0,True))
        self.ctl.tick()
        self.assertEqual(self.ctl.last_pair,(5,5))

    def test_center_or_left_new_observation_between_sides_revokes_old_right_pair(self):
        for error in (.02,-.25):
            with self.subTest(error=error):
                self.setUp()
                self.motor.between_registers = lambda: (self.clock.advance(.015),self.observe(error,new_route=False))
                with self.assertRaisesRegex(RuntimeError,'new_action_revoked_pair'):
                    self.tick(.38)
                self.assertEqual(self.motor.partial_sides,[-1])
                self.assertFalse(self.motor.commands)

    def test_same_binding_alone_cannot_bypass_contact_pause_or_expired_bearing(self):
        for attr,reason in (('obstacle','measured_contact'),('hard','front_ir'),('hard','gesture_paused')):
            with self.subTest(reason=reason):
                self.setUp()
                setattr(self.state,attr,reason)
                self.assertEqual(self.tick(.39),(0,0))
        self.setUp()
        self.assertEqual(self.tick(.39,age=.36),(0,0))
        self.assertFalse(self.motor.partial_sides)
