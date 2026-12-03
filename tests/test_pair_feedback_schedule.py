"""CAP1540 feedback-expiry replay through the unchanged BoardMotor/Mssd write path.

No serial object/device is opened. TimedDriver substitutes the low-level driver
calls only; production send_targets, pre-write/pre-pair checks, right-then-left
write order, partial flag, fault latch and rollback all execute unchanged.
The aggregate scheduler+right-ACK delay is observed; its split is simulated,
because the failed run did not save that right transaction's wire record.
"""
from collections import deque
from functools import lru_cache
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from attue.live_board import clocked_loop
from attue.live_control import Executor, Route
from attue.live_planner import LocalPlan

LEGACY = Path('/home/topeet/Desktop/rk_car_runtime_module')
RUN = Path('/home/topeet/Desktop/ATTUE/runs/run_20261123_111804_11b61d84')
sys.path.insert(0, str(LEGACY))
from continuous_follow.hardware import BoardMotor
from continuous_follow.navigation_runtime import WheelModel
from continuous_follow.types import MotionIntent
from car_control_modular.mssd_motor import MssdMotorBackend, MssdMotorConfig, MotionWriteCancelled
sys.path.remove(str(LEGACY))


@lru_cache(maxsize=1)
def chronology():
    rows = [json.loads(line) for line in (RUN/'events.jsonl').read_text().splitlines()]
    plan = next(r for r in rows if r.get('event')=='attue_plan' and r.get('cap')==1540
                and r.get('action')=='pivot_left')
    admission = next(r for r in rows if r.get('event')=='attue_execution_admitted'
                     and r.get('cap')==1540)
    tick = next(r for r in rows if r.get('event')=='attue_tick' and r.get('sequence')==1021)
    finish = next(r for r in rows if r.get('event')=='attue_execution_finished'
                  and r.get('cap')==1540 and r.get('reason')=='wheel_history_gap')
    feedback = [r for r in rows if r.get('event')=='attue_feedback'
                and plan['map_exposure']-.3 < r['sampled_at'] < tick['t']]
    withdrawn = next(r for r in rows if r.get('event')=='attue_pair_withdrawn'
                     and r.get('partial') is True)
    return dict(plan=plan,admission=admission,tick=tick,finish=finish,
                feedback=feedback,withdrawn=withdrawn)


class Clock:
    def __init__(self, now):
        self.now = now
    def __call__(self):
        return self.now
    def advance(self, seconds):
        self.now += max(0., seconds)


class Stop:
    def __init__(self, clock, oversleep=0.):
        self.clock, self.oversleep = clock, oversleep
    def is_set(self):
        return False
    def wait(self, seconds):
        delay, self.oversleep = self.oversleep, 0.
        self.clock.advance(seconds+delay)
        return False


class Trace:
    def __init__(self, clock, stall):
        self.clock, self.stall = clock, stall
        self.rows=[]
        self.on_deferred=None
    def emit(self, event, **fields):
        self.rows.append(dict(event=event,observed_at=self.clock(),**fields))
        if event=='attue_tick' and fields.get('sequence')==1021:
            # Controlled reconstruction of unrecorded scheduling/dispatch time.
            # It is never presented as measured register timing.
            self.clock.advance(self.stall)
        if event=='attue_pair_deferred' and self.on_deferred:
            callback,self.on_deferred=self.on_deferred,None
            callback()


class State:
    error = None
    def __init__(self, route):
        self.route=route
        self.hard=None
        self.invalidations=[]
    def execution_read(self, now):
        return self.route,self.hard
    def validate_execution(self, *args, **kwargs):
        if getattr(self,'driver',None) is not None and self.driver.right_pending:
            self.driver.right_pending=False
            self.driver.clock.advance(.010)
        return None
    def feedback(self, row):
        pass
    def invalidate_wheels(self, timestamp):
        self.invalidations.append(timestamp)


class TimedDriver:
    def __init__(self, clock, right_s):
        self.clock, self.right_s = clock, right_s
        self.trace=[]
        self.reads=0
        self.after_right=None
        self.fail_read=None
        self.right_pending=False
    def record(self, operation, side, value, seconds):
        start=self.clock()
        self.clock.advance(seconds)
        self.trace.append(dict(operation=operation,side=side,value=value,
                               started_at=start,completed_at=self.clock()))
    def set_right_speed(self, value):
        self.record('speed','right',value,self.right_s if value else .01)
        self.right_pending=bool(value)
        if value and self.after_right:
            callback,self.after_right=self.after_right,None
            callback()
    def set_left_speed(self, value):
        self.record('speed','left',value,.005 if value else .01)
    def stop(self, side, mode):
        self.record('stop',side,int(mode),.013319898)
    def read_motor_status(self, side):
        if self.fail_read is not None:
            raise self.fail_read
        # First pair of reads reproduces the logged completed feedback phase;
        # subsequent reads are real calls in this fake bus and consume 20 ms.
        self.record('status',side,None,0. if self.reads<2 else .010)
        self.reads+=1
        # Raw protocol signs from the actual config: logical (-5,+8).
        return SimpleNamespace(speed_rpm=-5 if side=='left' else -8,error_code=0)


def build_case(right_ack_s=.040):
    source=chronology()
    p=source['plan']; admitted=source['admission']; tick=source['tick']
    last=source['feedback'][-1]['sampled_at']
    total=source['finish']['t']-tick['t']
    if not 0<=right_ack_s<=total-.010:
        raise ValueError('right delay must fit the observed aggregate interval')
    clock=Clock(admitted['consumed_at'])
    log=Trace(clock,total-right_ack_s-.010)
    cfg=SimpleNamespace(max_rpm=300,acceleration_rpm_s=100,deceleration_rpm_s=60)
    model=WheelModel(.816814,.5225,.5424,300)
    grid=np.zeros((160,160),np.int8)
    observation=SimpleNamespace(grid=grid,origin=(-2.,-4.),resolution=.05,camera_generation=1)
    plan=LocalPlan(p['action'],p['distance_m'],p['angle_rad'],tuple(map(tuple,p['path_odom'])),
        p['cap'],(1,25),p['map_exposure'],p['target_exposure'],tuple(p['owner']),p['expires'],
        tuple(p['pose']),p['reason'])
    route=Route(plan,observation,grid,accepted_at=admitted['admitted_at'])
    state=State(route)
    config=MssdMotorConfig(port='unused-offline',slave_id=1,baudrate=115200,timeout=.15,
        lib_dir='unused-offline',max_target=300,percent_limit=100,left_sign=-1,right_sign=1,
        forward_target_sign=-1,m1_is_left_wheel=True,exit_parking_mode_on_arm=False,
        stop_mode='emergency',stop_zero_delay_sec=0.,startup_parking_enabled=False)
    logger=logging.getLogger('attue-test-timed-driver');logger.disabled=True
    backend=MssdMotorBackend(config,logger=logger)
    driver=TimedDriver(clock,right_ack_s)
    state.driver=driver
    backend.driver=driver
    motor=BoardMotor.__new__(BoardMotor)
    motor.config=config;motor.backend=backend;motor._stopped=False
    motor._gesture_paused=False;motor._stop_fault=None;motor._last_status={}
    motor._last_stop_write_at=None;motor._last_write_receipt=None
    motor._feedback_recovery_active=False;motor._write_recovery_active=False
    stop=Stop(clock,tick['t']-last-.05)
    ctl=Executor(motor,model,cfg,state,log,stop,MotionIntent,None,clock=clock)
    ctl.cancel_error=MotionWriteCancelled
    history=[(r['sampled_at'],r['left_rpm'],r['right_rpm'],True) for r in source['feedback']]
    ctl.history.extend(row for row in history if row[0]<=admitted['consumed_at'])
    assert ctl._accept(route,clock())
    ctl.history=deque(history[:-1],maxlen=256)
    ctl.last_pair=(-9,9);ctl.last_write=439.761192145
    ctl.last_tick=439.883375103;ctl.sequence=1019
    guards=[]
    def guard(intent,pair_start=False):
        guards.append(dict(phase='pair_start' if pair_start else 'side',
                           sequence=intent.sequence,t=clock(),feedback_at=ctl.history[-1][0]))
        return ctl.guard(intent,pair_start=pair_start)
    motor.motion_guard=guard;motor.motion_pair_guard=lambda intent:guard(intent,pair_start=True)
    clock.now=last
    sensors=SimpleNamespace(done=SimpleNamespace(is_set=lambda:False),error=None,
                           hub=SimpleNamespace(gesture_paused=lambda:state.hard=='gesture_paused'))
    return SimpleNamespace(clock=clock,log=log,cfg=cfg,model=model,state=state,route=route,
        backend=backend,driver=driver,motor=motor,ctl=ctl,stop=stop,sensors=sensors,
        guards=guards,source=source,execution=ctl.execution)


def run_case(case, duration=.28):
    exc=None
    # These production modules all share stdlib time; no real wait or device IO.
    with patch('time.monotonic',case.clock):
        try:
            clocked_loop(case.ctl,case.sensors,case.stop,
                SimpleNamespace(feedback=TimeoutError,cancel=MotionWriteCancelled),
                case.log,duration=duration,clock=case.clock)
        except Exception as error:
            exc=error
    return dict(error=None if exc is None else f'{type(exc).__name__}: {exc}',
        partial=bool(getattr(exc,'partial',False)),refresh_required=bool(getattr(exc,'feedback_refresh_required',False)),
        motion_fault=case.backend.motion_write_fault,finished_at=case.clock(),
        execution_same=case.ctl.execution is case.execution,
        execution_expires_at=case.execution.expires_at,
        source_stamps=[case.route.plan.map_stamp,case.route.plan.target_stamp,case.route.plan.valid_until],
        guards=case.guards,wire=case.driver.trace,events=case.log.rows)


@unittest.skipUnless((RUN/'events.jsonl').is_file(),'requires the named source log, no devices')
class PairFeedbackScheduleTest(unittest.TestCase):
    def test_recorded_aggregate_stall_refreshes_before_right_register_without_zero(self):
        for right_s in (.012,.04,.05):
            with self.subTest(simulated_right_ack_s=right_s):
                case=build_case(right_s)
                result=run_case(case)
                self.assertIsNone(result['error'])
                self.assertIsNone(result['motion_fault'])
                self.assertTrue(result['execution_same'])
                self.assertFalse(case.state.invalidations)
                deferred=[r for r in result['events'] if r['event']=='attue_pair_deferred']
                self.assertTrue(deferred)
                first=next(r for r in result['wire'] if r['operation']=='speed')
                self.assertEqual(first['side'],'right')
                self.assertTrue(any(r['operation']=='status' and r['started_at']>=deferred[0]['observed_at']
                                    and r['completed_at']<=first['started_at'] for r in result['wire']))
                self.assertFalse(any(r['operation']=='stop' or r.get('value')==0
                                     for r in result['wire'] if r['operation']!='status'))
                writes=[r for r in result['events'] if r['event']=='attue_write']
                self.assertTrue(writes)
                self.assertTrue(all(r['sequence']!=1021 for r in writes))
                self.assertGreater(writes[0]['sequence'],1021)

    def test_right_side_stall_beyond_reserve_still_latches_real_partial_fault(self):
        # This alternative split fits the same observed aggregate. The new
        # scheduler cannot guarantee a future serial/scheduling delay's bound.
        case=build_case(.075)
        result=run_case(case)
        self.assertIsNotNone(result['error'])
        self.assertIn('wheel_history_gap',result['error'])
        self.assertTrue(result['partial'])
        self.assertIsNotNone(result['motion_fault'])
        self.assertFalse(result['execution_same'])
        writes=[r for r in result['wire'] if r['operation']=='speed' and r['value']]
        self.assertEqual([r['side'] for r in writes],['right'])
        self.assertFalse(any(r['event']=='attue_write' for r in result['events']))
        self.assertTrue(any(r['operation']=='stop' for r in result['wire']))

    def test_pause_after_right_ack_preserves_actual_partial_isolation(self):
        case=build_case(.005)
        case.log.stall=0.
        case.driver.after_right=lambda:setattr(case.state,'hard','gesture_paused')
        result=run_case(case)
        self.assertTrue(result['partial'])
        self.assertIn('gesture_paused',result['error'])
        self.assertIsNotNone(result['motion_fault'])
        self.assertEqual([r['side'] for r in result['wire'] if r['operation']=='speed' and r['value']],['right'])

    def test_unresolved_300ms_actual_feedback_gap_is_not_relaxed_by_refresh(self):
        case=build_case()
        # Preserve a real historical gap in the active segment, not current age.
        rows=list(case.ctl.history)
        case.ctl.history=deque([rows[0],rows[-1]],maxlen=256)
        result=run_case(case)
        self.assertFalse(any(r['operation']=='speed' and r['value'] for r in result['wire']))
        self.assertFalse(result['execution_same'])

    def test_pause_during_deferred_refresh_stops_before_read_and_cannot_dispatch_old_intent(self):
        case=build_case()
        case.log.on_deferred=lambda:setattr(case.state,'hard','gesture_paused')
        result=run_case(case)
        self.assertIsNone(result['error'])
        self.assertFalse(result['execution_same'])
        self.assertFalse(any(r['operation']=='speed' and r['value'] for r in result['wire']))
        deferred=next(r for r in result['events'] if r['event']=='attue_pair_deferred')
        later=[r for r in result['wire'] if r['started_at']>=deferred['observed_at']]
        self.assertTrue(later)
        self.assertEqual(later[0]['operation'],'stop')

    def test_failed_real_read_after_defer_is_not_swallowed_or_used_as_new_feedback(self):
        case=build_case()
        case.log.on_deferred=lambda:setattr(case.driver,'fail_read',TimeoutError('offline bus timeout'))
        result=run_case(case)
        self.assertIn('TimeoutError: offline bus timeout',result['error'])
        self.assertFalse(any(r['operation']=='speed' and r['value'] for r in result['wire']))
        self.assertEqual(case.ctl.history[-1][0],case.source['feedback'][-1]['sampled_at'])


if __name__=='__main__':
    unittest.main()
