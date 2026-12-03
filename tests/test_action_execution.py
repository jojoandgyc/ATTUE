"""Finite execution budgets driven by physical wheel samples, without devices."""
from dataclasses import replace
import math
import threading
from types import SimpleNamespace
import unittest

import numpy as np

from attue.action_execution import motion_from_feedback
from attue.live_control import Executor, Route
from attue.live_planner import LocalPlan


class Clock:
    def __init__(self):
        self.now=10.
    def __call__(self):
        return self.now


class Model:
    circumference_m=.816814
    left_yaw_scale=right_yaw_scale=1.
    max_rpm=80.
    def motion(self,left,right):
        return (left+right)*self.circumference_m/120.,math.radians(3*(right-left))
    def wheels(self,speed,angular):
        base=60*speed/self.circumference_m
        delta=math.degrees(angular)/6
        return round(base-delta),round(base+delta)


class Intent:
    def __init__(self,sequence,behavior,session_id,left_rpm,right_rpm,issued_at,expires_at,reason,**metadata):
        self.__dict__.update(locals())
        self.__dict__.update(metadata)


class Log:
    def __init__(self):
        self.rows=[]
    def emit(self,kind,**fields):
        self.rows.append((kind,fields))


class State:
    def __init__(self):
        self.candidate=None
        self.hard=None
        self.latest=None
    def read(self,now):
        raise AssertionError('execution must use the separate observation admission interface')
    def execution_read(self,now):
        return self.candidate,self.hard
    def validate_execution(self,route,now,pair,history,*,deceleration_rpm_s):
        return self.latest
    def feedback(self,row):
        pass


class Motor:
    def __init__(self):
        self.commands=[]
        self.registers=[]
        self.guard=None
        self.between=None
    def write(self,intent):
        if not intent.stop:
            self.guard(intent,pair_start=True)
            self.registers.append(('left',intent.left_rpm))
            if self.between is not None:
                callback,self.between=self.between,None
                callback()
            self.guard(intent)
            self.registers.append(('right',intent.right_rpm))
        self.commands.append(intent)
        return {'acknowledged':True}


class ActionExecutionTest(unittest.TestCase):
    def setUp(self):
        self.clock=Clock()
        self.model=Model()
        self.state=State()
        self.motor=Motor()
        self.log=Log()
        cfg=SimpleNamespace(max_rpm=80,acceleration_rpm_s=80,deceleration_rpm_s=120)
        self.ctl=Executor(self.motor,self.model,cfg,self.state,self.log,threading.Event(),
                          Intent,None,clock=self.clock)
        self.motor.guard=self.ctl.guard
        self.state.candidate=self.route()
        self.ctl.history.append((10.,0.,0.,True))

    def route(self, *, stamp=None, action='straight', distance=1.2, angle=0., cap=1, expires=None):
        stamp=self.clock() if stamp is None else stamp
        plan=LocalPlan(action,distance,angle,(),cap,(1,1),stamp,stamp,(7,1,2),
                       stamp+.25 if expires is None else expires,(0.,0.,0.),action)
        grid=np.zeros((160,160),np.int8)
        view=SimpleNamespace(grid=grid,origin=(-2.,-4.),resolution=.05,camera_generation=1)
        return Route(plan,view,grid)

    def tick(self,seconds=.05,feedback=None):
        self.clock.now=round(self.clock.now+seconds,8)
        pair=feedback if feedback is not None else self.ctl.last_pair or (0,0)
        self.ctl.history.append((self.clock(),*pair,True))
        self.ctl.tick()
        return self.ctl.last_pair

    def test_long_measured_segment_uses_independent_deadline_and_keeps_source_stamps(self):
        route=self.state.candidate
        self.ctl.tick()
        execution=self.ctl.execution
        for _ in range(20):
            self.assertTrue(any(self.tick()))
        self.assertIs(self.ctl.execution,execution)
        self.assertGreater(execution.consumed_distance,.15)
        self.assertEqual(route.plan.map_stamp,10.)
        self.assertEqual(route.plan.target_stamp,10.)
        self.assertEqual(route.plan.valid_until,10.25)
        intent=self.motor.commands[-1]
        self.assertGreater(intent.issued_at,route.plan.valid_until)
        self.assertAlmostEqual(intent.expires_at-intent.issued_at,.3)
        self.assertEqual(intent.depth_timestamp,10.)

    def samples_until(self,seconds,pair=(0.,0.)):
        for index in range(1,round(seconds/.05)+1):
            self.clock.now=round(10.+index*.05,8)
            self.ctl.history.append((self.clock(),*pair,True))

    def test_cap534_opposite_coast_exhausts_sweep_then_fresh_observation_can_restart(self):
        # Actual CAP531/534 exposure, wheel samples, admitted arcs, control clocks
        # and wheel calibration from run_20261130_123919_c6ac0d01. Occupancy,
        # subsequent fresh target and motor bus in this fixture are synthetic.
        class FieldModel(Model):
            left_yaw_scale, right_yaw_scale = .5225, .5424

            def motion(self, left, right):
                scale = self.right_yaw_scale if left >= right else self.left_yaw_scale
                return ((left + right) * self.circumference_m / 120,
                        math.radians(3 * (right - left) * scale))

            def wheels(self, speed, angular):
                base = 60 * speed / self.circumference_m
                scale = self.right_yaw_scale if angular <= 0 else self.left_yaw_scale
                delta = math.degrees(angular) / (6 * scale)
                return round(base - delta), round(base + delta)

        self.ctl.model = FieldModel()
        self.ctl.limit = 24
        self.ctl.history.clear()
        requests = []
        self.state.request_direction_replan = lambda route, at: requests.append((route.plan.cap, at))
        samples = iter(((5048.084050364, -3, 3), (5048.194333109, -4, 2),
                        (5048.287765829, -5, 1), (5048.397277428, -5, 0),
                        (5048.505878174, -6, 0), (5048.613249869, -6, -1),
                        (5048.718620199, -5, 0)))
        sample = next(samples)
        clocks = (5048.413304099, 5048.463015944, 5048.516486110, 5048.565193481,
                  5048.615024907, 5048.666062927, 5048.719158019, 5048.767246781)
        routes = ((531, 5048.1432233595, 5048.0430202615, 5048.383973687,
                   .10226538585904275, -.1227184630308513),
                  (534, 5048.2434371795, 5048.1432233595, 5048.458103237,
                   .13714285714285715, -.07542857142857143))
        for index, now in enumerate(clocks):
            self.clock.now = now
            while sample and sample[0] <= now:
                self.ctl.history.append((*sample, True))
                sample = next(samples, None)
            if index < len(routes):
                cap, depth, target, commit, distance, angle = routes[index]
                route = self.route(stamp=depth, action="arc_right", angle=angle, cap=cap,
                                   distance=distance, expires=min(depth + .25, target + .35))
                self.state.candidate = replace(route, plan=replace(route.plan, target_stamp=target),
                                               accepted_at=commit)
            self.ctl.tick()
        recorded = [row for kind,row in self.log.rows if kind == "attue_tick"]
        self.assertEqual([r["reason"] for r in recorded], ["direction_transition"]*7 + ["direction_transition_replan"])
        self.assertFalse(self.motor.registers)
        self.assertEqual(requests, [(534, clocks[-1])])
        end = next(row for kind,row in self.log.rows if kind == "attue_execution_finished")
        # The logged tick timestamp follows the internal motion evaluation.
        self.assertAlmostEqual(end["consumed_angle"], .07878333, delta=3e-5)
        self.assertAlmostEqual(end["consumed_distance"], .01833827, delta=1e-5)

        # An old CAP, either old half of a replacement, or geometry exactly at
        # the fence cannot restart it. A post-event target and depth can.
        floor = clocks[-1]
        self.tick(feedback=(0,0))
        for old_field in ("map_stamp", "target_stamp"):
            route = self.route(cap=540, action="arc_right", angle=-.25, distance=.4)
            self.state.candidate = replace(route, plan=replace(route.plan, **{old_field: floor}))
            self.tick(feedback=(0,0))
        self.assertFalse(self.motor.registers)
        self.assertEqual(len(requests), 1)
        self.state.candidate = self.route(cap=545, action="arc_right", angle=-.25, distance=.4)
        self.assertTrue(any(self.tick(feedback=(0,0))))
        self.assertEqual(self.ctl.execution.route.plan.cap, 545)
        self.assertEqual([side for side,_ in self.motor.registers], ["left","right"])

    def test_transition_can_end_before_budget_and_hard_stop_takes_priority(self):
        for hazard in (None, "measured_contact"):
            with self.subTest(hazard=hazard):
                self.setUp()
                self.state.candidate = self.route(action="arc_right", angle=-.4, distance=.5)
                requests = []
                self.state.request_direction_replan = lambda *args: requests.append(args)
                self.assertEqual(self.tick(feedback=(-3,1)), (0,0))
                self.assertTrue(self.ctl.execution.waiting_for_direction)
                self.state.hard = hazard
                pair = self.tick(feedback=(0,0))
                self.assertEqual(any(pair), hazard is None)
                if hazard is None:
                    self.assertFalse(self.ctl.execution.waiting_for_direction)
                self.assertFalse(requests)

    def test_direction_wait_time_limit_requests_new_local_route_only(self):
        self.state.candidate = self.route()
        requests = []
        self.state.request_direction_replan = lambda route, at: requests.append((route, at))
        self.tick(feedback=(-2,2))
        old = self.ctl.execution
        self.assertIsNotNone(old)
        while self.ctl.execution is not None and self.clock() <= old.expires_at:
            self.tick(feedback=(-2,2))
        self.assertEqual(len(requests), 1)
        self.assertIs(requests[0][0], old.route)
        self.assertLessEqual(old.consumed_distance, 1e-9)
        self.assertIsNone(self.ctl.execution)
        self.assertFalse(self.motor.registers)

    def test_planning_handoff_can_be_consumed_after_source_expiry_without_renewing_budget(self):
        route=replace(self.route(expires=10.001),accepted_at=10.)
        self.state.candidate=route
        self.clock.now=10.02
        self.ctl.history.append((self.clock(),0.,0.,True))
        self.ctl.tick()
        self.assertTrue(any(self.ctl.last_pair))
        action=self.ctl.execution
        self.assertEqual(action.admitted_at,10.)
        self.assertEqual(route.plan.valid_until,10.001)
        deadline=action.expires_at
        # A later handoff value for the same real source cannot restart it.
        self.state.candidate=replace(route,accepted_at=10.0005)
        self.tick(feedback=(0,0))
        self.assertIs(self.ctl.execution,action)
        self.assertEqual(action.expires_at,deadline)

    def test_handoff_rejects_stale_source_future_commit_and_pre_barrier_source(self):
        for accepted,now,barrier in ((10.3,10.31,-math.inf),(10.1,10.05,-math.inf),
                (9.99,10.05,-math.inf),(math.nan,10.05,-math.inf),(10.1,10.1,10.05)):
            with self.subTest(accepted=accepted,now=now,barrier=barrier):
                self.setUp()
                self.state.candidate=replace(self.route(),accepted_at=accepted)
                self.clock.now=now
                self.ctl.history.append((now,0.,0.,True))
                self.ctl.not_before=barrier
                self.ctl.tick()
                self.assertIsNone(self.ctl.execution)
                self.assertEqual(self.ctl.last_pair,(0,0))

    def test_delayed_first_consumption_does_not_restart_elapsed_or_travelled_budget(self):
        for delay,pair in ((2.,(0.,0.)),(.4,(24.,24.))):
            with self.subTest(delay=delay,pair=pair):
                self.setUp()
                self.state.candidate=replace(self.route(distance=.1),accepted_at=10.)
                self.ctl.history.clear()
                self.ctl.history.append((10.,*pair,True))
                self.samples_until(delay,pair)
                self.ctl.tick()
                self.assertIsNone(self.ctl.execution)
                self.assertEqual(self.ctl.last_pair,(0,0))
                self.assertFalse(any(kind=='attue_execution_admitted' for kind,_ in self.log.rows))

    def test_expired_short_handoff_cannot_revoke_a_longer_active_action(self):
        self.state.candidate=replace(self.route(distance=1.2),accepted_at=10.)
        self.ctl.tick()
        action=self.ctl.execution
        self.samples_until(2.)
        self.state.candidate=replace(self.route(stamp=10.,cap=2,action='reverse',distance=-.1),accepted_at=10.)
        self.ctl.tick()
        self.assertIs(self.ctl.execution,action)
        self.assertTrue(any(self.ctl.last_pair))

    def test_new_committed_turn_does_not_split_a_safe_pair_after_its_source_expired(self):
        self.state.candidate=self.route(action='arc_left',distance=1.,angle=.2)
        def change():
            self.clock.now=10.04
            self.state.candidate=replace(self.route(stamp=10.,cap=2,action='arc_right',
                distance=1.,angle=-.2,expires=10.001),accepted_at=10.)
        self.motor.between=change
        self.ctl.tick()
        self.assertEqual([which for which,_ in self.motor.registers],['left','right'])
        self.assertEqual(self.ctl.execution.route.plan.cap,1)
        self.tick()
        self.assertEqual(self.ctl.execution.route.plan.cap,2)
        self.assertTrue(all(not command.stop for command in self.motor.commands))

    def test_same_candidate_and_disappearing_stale_candidate_cannot_renew_budget(self):
        self.ctl.tick()
        execution=self.ctl.execution
        deadline=execution.expires_at
        for index in range(1,180):
            # Equal-value reconstructed routes are the same candidate even when
            # their object identity and accidental TTL differ.
            self.state.candidate=(replace(self.state.candidate,
                plan=replace(self.state.candidate.plan,valid_until=self.clock()+.25))
                if self.state.candidate is not None else None)
            self.tick(feedback=(0,0))
            if index==10:
                self.state.candidate=None
            if self.ctl.execution is not None:
                self.assertEqual(self.ctl.execution.expires_at,deadline)
        self.assertIsNone(self.ctl.execution)
        self.assertEqual(self.ctl.last_pair,(0,0))
        admissions=[r for kind,r in self.log.rows if kind=='attue_execution_admitted']
        self.assertEqual(len(admissions),1)
        self.assertLessEqual(deadline,execution.admitted_at+8.)

    def test_reverse_and_pivot_progress_use_actual_distance_and_angle(self):
        for action,distance,angle,feedback in (
                ('reverse',-.6,0.,(-12,-12)),('pivot_left',0.,.7,(-7,7))):
            with self.subTest(action=action):
                self.setUp()
                self.state.candidate=self.route(action=action,distance=distance,angle=angle)
                self.ctl.tick()
                for _ in range(8):
                    pair=self.tick(feedback=feedback)
                self.assertTrue(any(pair))
                action_state=self.ctl.execution
                if distance:
                    self.assertGreater(action_state.consumed_distance,.05)
                    self.assertLess(max(pair),0)
                else:
                    self.assertGreater(action_state.consumed_angle,.2)
                    self.assertLess(pair[0]*pair[1],0)
                for _ in range(55):
                    self.tick(feedback=feedback)
                self.assertIsNone(self.ctl.execution)
                self.assertEqual(self.ctl.last_pair,(0,0))

    def test_measured_remaining_stops_before_exceeding_segment(self):
        self.state.candidate=self.route(distance=.14)
        self.ctl.tick()
        self.tick(seconds=.1,feedback=(24,24))
        self.tick(seconds=.1,feedback=(24,24))
        self.tick(seconds=.1,feedback=(24,24))
        self.tick(seconds=.1,feedback=(24,24))
        self.assertEqual(self.ctl.last_pair,(0,0))
        self.assertIsNone(self.ctl.execution)
        reasons=[row['reason'] for kind,row in self.log.rows if kind=='attue_execution_finished']
        self.assertTrue(set(reasons)&{'feedback_braking','segment_end_braking','segment_complete'})

    def test_soft_waits_keep_action_but_stale_feedback_stops_it(self):
        self.ctl.tick()
        self.state.candidate=None
        self.assertTrue(any(self.tick()))
        self.clock.now+=.151
        self.ctl.tick()
        self.assertEqual(self.ctl.last_pair,(0,0))
        self.assertIsNone(self.ctl.execution)

    def test_new_fresh_plan_replaces_without_zero_and_old_seen_plan_does_not_return(self):
        self.ctl.tick()
        first=self.ctl.execution
        self.clock.now+=.05
        self.ctl.history.append((self.clock(),4,4,True))
        self.state.candidate=self.route(cap=2,distance=1.,angle=.15)
        self.ctl.tick()
        second=self.ctl.execution
        self.assertNotEqual(first.execution_id,second.execution_id)
        self.assertTrue(any(self.ctl.last_pair))
        self.state.candidate=first.route
        self.tick()
        self.assertIs(self.ctl.execution,second)
        self.assertTrue(all(not intent.stop for intent in self.motor.commands))

    def test_empty_new_candidate_does_not_cancel_valid_execution(self):
        self.ctl.tick()
        active=self.ctl.execution
        self.clock.now+=.05
        self.ctl.history.append((self.clock(),4,4,True))
        self.state.candidate=self.route(cap=2,distance=0.,angle=0.)
        self.ctl.tick()
        self.assertIs(self.ctl.execution,active)
        self.assertTrue(any(self.ctl.last_pair))

    def test_seen_older_fresh_opposite_or_hold_cannot_cancel_new_execution(self):
        for first_action in ('arc_left','hold'):
            with self.subTest(first_action=first_action):
                self.setUp()
                old=self.route(action=first_action,distance=0. if first_action=='hold' else 1.,
                               angle=0. if first_action=='hold' else .5)
                self.state.candidate=old
                self.ctl.tick()
                self.clock.now+=.05
                self.ctl.history.append((self.clock(),0.,0.,True))
                self.state.candidate=self.route(cap=2,action='arc_right',distance=1.,angle=-.5)
                self.ctl.tick()
                active=self.ctl.execution
                self.state.candidate=old
                self.tick(feedback=(0,0))
                self.assertIs(self.ctl.execution,active)
                self.assertTrue(any(self.ctl.last_pair))

    def test_unseen_candidate_with_older_map_or_target_cannot_override_newer_action(self):
        for old_component in ('map','target','hold'):
            with self.subTest(old_component=old_component):
                self.setUp()
                self.ctl.tick()
                self.clock.now+=.05
                self.ctl.history.append((self.clock(),0.,0.,True))
                self.state.candidate=self.route(cap=2,action='arc_right',distance=1.,angle=-.5)
                self.ctl.tick()
                active=self.ctl.execution
                self.clock.now+=.05
                self.ctl.history.append((self.clock(),0.,0.,True))
                late=self.route(cap=99,action='arc_left',distance=1.,angle=.5)
                if old_component=='map':
                    late=replace(late,plan=replace(late.plan,map_stamp=10.03))
                elif old_component=='target':
                    late=replace(late,plan=replace(late.plan,target_stamp=10.03))
                else:
                    late=replace(late,plan=replace(late.plan,action='hold',map_stamp=10.03,
                        target_stamp=10.03,distance_m=0.,angle_rad=0.))
                self.state.candidate=late
                self.ctl.tick()
                self.assertIs(self.ctl.execution,active)
                self.assertTrue(any(self.ctl.last_pair))
                # Genuine current danger remains independent of candidate ordering.
                self.state.latest='measured_contact'
                self.tick(feedback=(0,0))
                self.assertEqual(self.ctl.last_pair,(0,0))

    def test_between_registers_fresh_stop_owner_change_and_safety_veto_revoke(self):
        for change in ('hold','owner','epoch','hard','latest'):
            with self.subTest(change=change):
                self.setUp()
                self.state.candidate=self.route(action='arc_left',distance=1.,angle=.2)
                def switch():
                    route=self.route(cap=2,distance=1.,angle=.2)
                    if change=='hold':
                        route=replace(route,plan=replace(route.plan,action='hold',distance_m=0.,angle_rad=0.))
                    elif change=='owner':
                        route=replace(route,plan=replace(route.plan,target_id=(8,1,2)))
                    elif change=='epoch':
                        route=replace(route,plan=replace(route.plan,epoch=(1,2)))
                    elif change=='hard':
                        self.state.hard='gesture_paused'
                    else:
                        self.state.latest='measured_contact'
                    self.state.candidate=route
                self.motor.between=switch
                with self.assertRaises(RuntimeError):
                    self.ctl.tick()
                self.assertEqual([which for which,value in self.motor.registers],['left'])
                self.assertEqual(self.motor.commands,[])
                self.assertIsNone(self.ctl.execution)

    def test_between_registers_safe_same_direction_new_curvature_can_complete(self):
        self.state.candidate=self.route(action='arc_left',distance=1.,angle=.2)
        def switch():
            self.state.candidate=self.route(cap=2,action='arc_left',distance=.8,angle=.25)
        self.motor.between=switch
        self.ctl.tick()
        self.assertEqual([which for which,value in self.motor.registers],['left','right'])
        self.assertTrue(any(self.ctl.last_pair))

    def test_source_expiry_between_registers_does_not_revoke_admitted_action(self):
        self.state.candidate=self.route(expires=10.03)
        def pass_source_expiry():
            self.clock.now+=.04
        self.motor.between=pass_source_expiry
        self.ctl.tick()
        self.assertTrue(any(self.ctl.last_pair))
        self.assertGreater(self.clock(),self.state.candidate.plan.valid_until)

    def test_transaction_expiry_and_feedback_age_still_revoke_second_write(self):
        for duration in (.151,.301):
            with self.subTest(duration=duration):
                self.setUp()
                self.motor.between=lambda: setattr(self.clock,'now',10.+duration)
                with self.assertRaises(RuntimeError):
                    self.ctl.tick()
                self.assertEqual([which for which,value in self.motor.registers],['left'])

    def test_guard_rechecks_braking_budget_after_slow_latest_validation(self):
        self.state.candidate=self.route(distance=.1)
        self.ctl.history.clear()
        self.ctl.history.append((10.,24.,24.,True))
        calls=[]
        def slow_check(route,now,pair,history,*,deceleration_rpm_s):
            calls.append(now)
            if len(calls)==2:  # motion() is followed by the first paired-write guard.
                self.clock.now+=.12
            return None
        self.state.validate_execution=slow_check
        with self.assertRaises(RuntimeError):
            self.ctl.tick()
        self.assertEqual(self.motor.registers,[])

    def test_new_hard_stop_during_latest_validation_prevents_the_first_register_write(self):
        for changed in ('gesture_paused','front_ir','committed_hold'):
            with self.subTest(changed=changed):
                self.setUp()
                calls=[]
                def check(route,now,pair,history,*,deceleration_rpm_s):
                    calls.append(now)
                    if len(calls)==2:  # Inside the first write guard, after its read.
                        if changed=='committed_hold':
                            self.state.candidate=replace(self.route(cap=2,action='hold',
                                distance=0.,angle=0.),accepted_at=self.clock())
                        else:
                            self.state.hard=changed
                    return None  # This callback does not relay the new latch itself.
                self.state.validate_execution=check
                with self.assertRaises(RuntimeError):
                    self.ctl.tick()
                self.assertEqual(self.motor.registers,[])


class MotionFromFeedbackTest(unittest.TestCase):
    def test_recorded_cap402_historical_start_has_real_157ms_feedback_bracket(self):
        model=Model()
        before=35856.495558186
        source=35856.649503511
        after=35856.652987884
        end=after+.04
        rows=[(before,12.,12.,True),(after,18.,18.,True)]
        self.assertGreater(source-before,.15)
        self.assertLess(after-before,.3)
        pose,motion=motion_from_feedback(rows,source,end,model)
        expected=model.motion(12,12)[0]*(after-source)+model.motion(18,18)[0]*(end-after)
        self.assertAlmostEqual(pose[0],expected)
        self.assertEqual(pose[1:],(0.,0.))
        self.assertEqual(motion,model.motion(18,18))

    def test_historical_bracket_does_not_relax_current_age_gap_or_received_sample_requirements(self):
        model=Model()
        before=35856.495558186
        source=35856.649503511
        after=35856.652987884
        rows=[(before,12.,12.,True),(after,18.,18.,True)]
        cases=(
            (rows,after+.150001),  # Historical support does not freshen current feedback.
            (rows,source),  # The after sample is still future at this end timestamp.
            (rows[:1],after+.04),  # No received after sample.
            ([(before,12.,12.,True),(before+.300001,18.,18.,True)],before+.300001),
            ([(before,12.,12.,True),(after,18.,18.,False)],after+.04),
            ([(before,12.,12.,False),(after,18.,18.,True)],after+.04),
        )
        for support,end in cases:
            with self.subTest(support=support,end=end):
                with self.assertRaises(ValueError):
                    motion_from_feedback(support,source,end,model)

    def test_actual_long_interval_matches_distance_without_command_inputs(self):
        model=Model()
        rows=[(10.+i*.1,12.,12.,True) for i in range(21)]
        pose,(speed,yaw)=motion_from_feedback(rows,10.,12.,model)
        self.assertAlmostEqual(pose[0],model.motion(12,12)[0]*2)
        self.assertAlmostEqual(pose[1],0.)
        self.assertAlmostEqual(pose[2],0.)
        self.assertEqual(yaw,0.)
        self.assertGreater(speed,0.)

    def test_150ms_latest_300ms_gap_and_trust_checks_remain(self):
        model=Model()
        for rows,start,end in (
            ([(10.,1.,1.,True)],10.,10.151),
            ([(10.,1.,1.,True),(10.301,1.,1.,True)],10.,10.301),
            ([(10.,1.,1.,False)],10.,10.1),
            ([(10.,math.nan,1.,True)],10.,10.1),
            ([(10.,1.,1.,True)],9.9,10.)):
            with self.subTest(rows=rows,start=start,end=end):
                with self.assertRaises(ValueError):
                    motion_from_feedback(rows,start,end,model)
        motion_from_feedback([(10.,1.,1.,True),(10.3,1.,1.,True)],10.,10.45,model)


if __name__=='__main__':
    unittest.main()
