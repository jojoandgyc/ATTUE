"""Recorded pair-boundary and synthetic contact checks with a simulated driver."""
from functools import lru_cache
import json
import logging
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from attue.live_board import clocked_loop
from attue.live_control import Executor, Route
from attue.live_planner import LocalPlan
from test_pair_feedback_schedule import (
    BoardMotor, Clock, MotionIntent, MotionWriteCancelled, MssdMotorBackend,
    MssdMotorConfig, State, Stop, TimedDriver, Trace, WheelModel,
)


RECORDED = (Path('/home/topeet/Desktop/ATTUE/runs/run_20261123_172936_6bff8676')
            / 'events.jsonl')


@lru_cache(maxsize=1)
def cap1439():
    with RECORDED.open() as stream:
        rows = [json.loads(line) for line in stream]
    handoff = next(row for row in rows if row['event']=='attue_route_handoff'
                   and row['cap']==1439)
    admission = next(row for row in rows if row['event']=='attue_execution_admitted'
                     and row['execution_id']==29)
    tick = next(row for row in rows if row['event']=='attue_tick' and row['sequence']==890)
    finish = next(row for row in rows if row['event']=='attue_execution_finished'
                  and row['execution_id']==29)
    prior_tick = next(row for row in rows if row['event']=='attue_tick' and row['sequence']==889)
    prior_write = next(row for row in rows if row['event']=='attue_write' and row['sequence']==886)
    accepted_tick = next(row for row in rows if row['event']=='attue_tick' and row['sequence']==886)
    accepted_prior_tick = next(row for row in rows if row['event']=='attue_tick' and row['sequence']==885)
    accepted_prior_write = next(row for row in rows if row['event']=='attue_write' and row['sequence']==885)
    withdrawn = next(row for row in rows if row['event']=='attue_pair_withdrawn'
                     and row['reason']=='execution_braking_budget')
    right = next(row for row in withdrawn['motor_diagnostics']['recent_wire'] if row['seq']==1378)
    feedback = [(row['sampled_at'],row['left_rpm'],row['right_rpm'],True) for row in rows
                if row['event']=='attue_feedback'
                and handoff['map_exposure']-.3 <= row['sampled_at'] <= tick['t']]
    return SimpleNamespace(handoff=handoff,admission=admission,tick=tick,finish=finish,
                           prior_tick=prior_tick,prior_write=prior_write,right=right,feedback=feedback,
                           accepted_tick=accepted_tick,accepted_prior_tick=accepted_prior_tick,
                           accepted_prior_write=accepted_prior_write)


def cap344():
    with RECORDED.open() as stream:
        rows = [json.loads(line) for line in stream]
    new_hold = next(row for row in rows if row['event']=='attue_route_handoff' and row['cap']==344)
    admission = next(row for row in rows if row['event']=='attue_execution_admitted'
                     and row['execution_id']==6)
    finish = next(row for row in rows if row['event']=='attue_execution_finished'
                  and row['execution_id']==6)
    tick = next(row for row in rows if row['event']=='attue_tick' and row['sequence']==229)
    prior = next(row for row in rows if row['event']=='attue_write' and row['sequence']==228)
    stop = next(row for row in rows if row['event']=='attue_cancel_stop'
                and row['emitted_at']>finish['t'])
    feedback = [(row['sampled_at'],row['left_rpm'],row['right_rpm'],True) for row in rows
                if row['event']=='attue_feedback'
                and admission['map_exposure']-.3<=row['sampled_at']<=tick['t']]
    return SimpleNamespace(hold=new_hold,admission=admission,finish=finish,tick=tick,
                           prior=prior,stop=stop,feedback=feedback)


def route_for(stamp, *, distance=1.2, angle=0., cap=1, ready=None, action='straight',
              owner=(1,1,1), epoch=(1,1), target_stamp=None, expires=None, columns=320,
              reason=None):
    # CAP1439's handoff event has no serialized local grid. Isolate the exact
    # wheel and braking math on a clear synthetic grid; contact is tested below.
    grid = np.zeros((320,columns),np.int8)
    obs = SimpleNamespace(grid=grid,origin=(-2.,-2.),resolution=.02,camera_generation=1)
    plan = LocalPlan(action,distance,angle,(),cap,epoch,stamp,
                     stamp if target_stamp is None else target_stamp,owner,
                     stamp+.25 if expires is None else expires,(0.,0.,0.),reason or action)
    return Route(plan,obs,grid,accepted_at=ready)


def rig(route, history, now, *, right_s=.035):
    clock = Clock(now)
    trace = Trace(clock,0.)
    state = State(route)
    cfg = SimpleNamespace(max_rpm=300,acceleration_rpm_s=100,deceleration_rpm_s=60)
    model = WheelModel(.816814,.5225,.5424,300)
    config = MssdMotorConfig(port='unused-offline',slave_id=1,baudrate=115200,timeout=.15,
        lib_dir='unused-offline',max_target=300,percent_limit=100,left_sign=-1,right_sign=1,
        forward_target_sign=-1,m1_is_left_wheel=True,exit_parking_mode_on_arm=False,
        stop_mode='emergency',stop_zero_delay_sec=0.,startup_parking_enabled=False)
    logger = logging.getLogger('attue-test-pair-braking-preview')
    logger.disabled = True
    backend = MssdMotorBackend(config,logger=logger)
    driver = TimedDriver(clock,right_s)
    backend.driver = driver
    backend.motion_armed = True
    motor = BoardMotor.__new__(BoardMotor)
    motor.config, motor.backend, motor._stopped = config, backend, False
    motor._gesture_paused, motor._stop_fault, motor._last_status = False, None, {}
    motor._last_stop_write_at, motor._last_write_receipt = None, None
    motor._feedback_recovery_active, motor._write_recovery_active = False, False
    ctl = Executor(motor,model,cfg,state,trace,Event(),MotionIntent,None,clock=clock)
    ctl.cancel_error = MotionWriteCancelled
    ctl.history.extend(row for row in history if row[0]<=now)
    assert ctl._accept(route,now)
    ctl.history.extend(row for row in history if row[0]>now)
    motor.motion_guard = ctl.guard
    motor.motion_pair_guard = lambda intent: ctl.guard(intent,pair_start=True)
    return SimpleNamespace(clock=clock,trace=trace,state=state,backend=backend,driver=driver,
                           motor=motor,ctl=ctl,route=route,action=ctl.execution)


def recorded_rig():
    source = cap1439()
    h, a, t = source.handoff, source.admission, source.tick
    route = route_for(h['map_exposure'],distance=h['distance_m'],angle=h['angle_rad'],
        cap=h['cap'],ready=a['admitted_at'],action=h['action'],owner=tuple(h['owner']),
        epoch=tuple(h['epoch']),target_stamp=h['target_exposure'],expires=h['expires'])
    result = rig(route,source.feedback,a['consumed_at'],right_s=source.right['elapsed_ms']/1000)
    result.clock.now = t['t']
    result.ctl.sequence = t['sequence']-1
    result.ctl.last_tick = source.prior_tick['t']
    result.ctl.last_pair = (source.prior_write['left_rpm'],source.prior_write['right_rpm'])
    result.ctl.last_write = source.prior_write['receipt']['completed_at']
    result.ctl.execution_sequence = result.action.execution_id = a['execution_id']
    return result


def write_pair(case, sequence, pair, issued):
    case.ctl.sequence = sequence
    case.ctl.pending = case.route
    case.ctl.pending_execution = case.action
    intent = MotionIntent(sequence,'FOLLOW',1,*pair,issued,issued+.3,case.route.plan.reason,
                          capture_id=case.route.plan.cap,depth_timestamp=case.route.plan.map_stamp)
    with patch('time.monotonic',case.clock):
        return case.motor.write(intent)


def wire(case):
    return [(row['operation'],row['side'],row['value']) for row in case.driver.trace]


ROLLBACK = [('speed','right',0),('speed','left',0),('stop','right',1),('stop','left',1)]


@unittest.skipUnless(RECORDED.is_file(),'requires the named source log, no devices')
class RecordedPairBrakingTest(unittest.TestCase):
    def test_cap1439_seq886_uses_recorded_right_first_and_both_acks(self):
        source = cap1439()
        a, t, p = source.admission, source.accepted_tick, source.accepted_prior_write
        right, left = source.prior_write['receipt']['transactions']
        base = recorded_rig()
        history = [row for row in source.feedback if row[0] <= t['t']]
        case = rig(base.route,history,a['consumed_at'],right_s=right['elapsed_ms']/1000.)
        case.clock.now = t['t']
        case.ctl.sequence = t['sequence']-1
        case.ctl.last_tick = source.accepted_prior_tick['t']
        case.ctl.last_pair = (p['left_rpm'],p['right_rpm'])
        case.ctl.last_write = p['receipt']['completed_at']
        case.action.execution_id = a['execution_id']
        emit = case.trace.emit
        def recorded_dispatch(event, **fields):
            emit(event,**fields)
            if event=='attue_tick':
                case.clock.now = right['started']
        case.trace.emit = recorded_dispatch
        case.driver.after_right = lambda: setattr(case.clock,'now',left['started'])
        case.driver.set_left_speed = lambda value: case.driver.record('speed','left',value,
                                                                      left['elapsed_ms']/1000.)
        with patch('time.monotonic',case.clock):
            case.ctl.tick()
        self.assertEqual(wire(case),[('speed','right',-24),('speed','left',7)])
        self.assertEqual(case.ctl.last_pair,(7,24))
        for observed, expected in zip(case.driver.trace,(right,left),strict=True):
            self.assertEqual(observed['started_at'],expected['started'])
            self.assertAlmostEqual(observed['completed_at'],
                                   expected['started']+expected['elapsed_ms']/1000.,places=8)
        self.assertAlmostEqual((right['started']-history[-1][0])*1000,75.927628,places=6)
        self.assertAlmostEqual(150-(left['started']-history[-1][0])*1000,39.042650,places=6)
        ack = next(row for row in case.trace.rows if row['event']=='attue_write')
        self.assertEqual(ack['sequence'],886)
        self.assertTrue(ack['receipt']['acknowledged'])
        self.assertIsNone(case.backend.motion_write_fault)

    def test_cap344_hold_revokes_seq229_before_either_side_and_acks_stop(self):
        source = cap344()
        a, h, t, p = source.admission, source.hold, source.tick, source.prior
        hold = route_for(h['map_exposure'],distance=h['distance_m'],angle=h['angle_rad'],
            cap=h['cap'],ready=h['production_finished'],action=h['action'],reason=h['reason'],
            owner=tuple(h['owner']),epoch=tuple(h['epoch']),target_stamp=h['target_exposure'],expires=h['expires'])
        previous = route_for(a['map_exposure'],distance=a['distance_m'],angle=a['angle_rad'],
            cap=a['cap'],ready=a['admitted_at'],action=a['action'],owner=tuple(h['owner']),
            epoch=tuple(h['epoch']),target_stamp=a['target_exposure'],expires=a['source_expires_at'])
        case = rig(previous,source.feedback,a['consumed_at'])
        case.ctl.last_pair = (p['left_rpm'],p['right_rpm'])
        case.ctl.last_write = p['receipt']['completed_at']
        case.ctl.sequence = t['sequence']-1
        case.action.execution_id = a['execution_id']
        case.clock.now = t['t']

        def issue_recorded_intent():
            # Stage the already-computed seq229 intent and the new hold
            # crossing the publication boundary before the first guard.
            case.clock.now = source.finish['t']
            case.state.route = hold
            write_pair(case,t['sequence'],(t['left_rpm'],t['right_rpm']),t['t'])

        transactions = dict(zip(('right','left'),source.stop['receipt']['transactions'],strict=True))
        def recorded_stop(side, mode):
            entry = transactions[side]
            case.clock.now = entry['started']
            case.driver.record('stop',side,int(mode),entry['elapsed_ms']/1000.)
        case.driver.stop = recorded_stop
        stop = case.ctl.stop = Stop(case.clock)
        sensors = SimpleNamespace(done=Event(),error=None,hub=SimpleNamespace(gesture_paused=lambda:False))
        errors = SimpleNamespace(feedback=TimeoutError,cancel=MotionWriteCancelled)
        # The last accepted wheel sample is already in the fixture, so omit
        # the synthetic loop-entry poll that did not occur at the source tick.
        with (patch('time.monotonic',case.clock),patch.object(case.ctl,'feedback'),
              patch.object(case.ctl,'tick',side_effect=issue_recorded_intent)):
            clocked_loop(case.ctl,sensors,stop,errors,case.trace,duration=.045,clock=case.clock)
        self.assertLess(t['t'],h['emitted_at'])
        self.assertLess(h['emitted_at'],source.finish['t'])
        self.assertEqual(wire(case),[('stop','right',1),('stop','left',1)])
        revoked = next(row for row in case.trace.rows if row['event']=='attue_pair_withdrawn')
        self.assertEqual(revoked['reason'],'new_action_revoked_pair')
        self.assertFalse(revoked['partial'])
        ack = next(row for row in case.trace.rows if row['event']=='attue_cancel_stop')
        self.assertTrue(ack['receipt']['acknowledged'])
        self.assertEqual(case.ctl.last_pair,(0,0))
        self.assertIsNone(case.backend.motion_write_fault)

    def test_cap1439_original_second_guard_and_new_zero_side_veto(self):
        source = cap1439()
        tick, right, finish = source.tick, source.right, source.finish
        self.assertEqual(right['register'],'0x0041')
        self.assertIn('ffffffe8',right['tx_hex'])  # raw right -24 RPM
        right_ack = right['started']+right['elapsed_ms']/1000
        pair = (tick['left_rpm'],tick['right_rpm'])

        original = recorded_rig()
        self.assertAlmostEqual(original.action.expires_at,source.admission['expires_at'],places=7)
        original.clock.now = right['started']
        # The finish log is emitted after evaluation. Recover the actual
        # progress integration time from its logged, non-rounded counters.
        timing = recorded_rig()
        _,(v,_),_ = timing.action.progress(timing.ctl.history,right_ack,timing.ctl.model)
        guard_at = right_ack+(finish['consumed_distance']-timing.action.consumed_distance)/v
        self.assertLess(right_ack,guard_at)
        self.assertLess(guard_at,finish['t'])
        def validation_after_right(*args, **kwargs):
            if original.driver.right_pending:
                original.driver.right_pending = False
                original.clock.now = guard_at
        original.state.validate_execution = validation_after_right
        # Remove the added preview while retaining the production true-time
        # compatibility, wheel progress, per-side callbacks and wire rollback.
        with patch.object(original.ctl,'_preview_braking',return_value=(float('inf'),0.)):
            with self.assertRaisesRegex(MotionWriteCancelled,'^execution_braking_budget$') as error:
                write_pair(original,tick['sequence'],pair,tick['t'])
        self.assertTrue(error.exception.partial)
        self.assertEqual(wire(original),[('speed','right',-24)]+ROLLBACK)
        first_wire = original.driver.trace[0]
        self.assertAlmostEqual(first_wire['started_at'],right['started'],places=8)
        self.assertAlmostEqual(first_wire['completed_at'],right_ack,places=8)
        self.assertAlmostEqual(original.action.consumed_distance,finish['consumed_distance'],places=9)
        self.assertAlmostEqual(original.action.consumed_angle,finish['consumed_angle'],places=9)

        candidate = recorded_rig()
        candidate.clock.now = right['started']
        with self.assertRaisesRegex(MotionWriteCancelled,'^execution_pair_preview_braking$') as error:
            write_pair(candidate,tick['sequence'],pair,tick['t'])
        self.assertFalse(error.exception.partial)
        self.assertEqual(wire(candidate),[])
        self.assertIsNone(candidate.backend.motion_write_fault)
        preview = next(row for row in candidate.trace.rows if row['event']=='attue_pair_preview_veto')
        self.assertAlmostEqual(preview['current_remaining'],.068465,places=6)
        self.assertAlmostEqual(preview['required_braking'],.065413,places=6)
        self.assertAlmostEqual(preview['projected_remaining'],.052639,places=6)
        self.assertEqual(preview['feedback_at'],source.feedback[-1][0])
        self.assertEqual(tuple(candidate.ctl.history),tuple(source.feedback))
        self.assertAlmostEqual(candidate.action.remaining(),preview['current_remaining'],places=9)
        self.assertEqual(candidate.action.expires_at,source.admission['expires_at'])

    def test_latest_recorded_tick_brakes_normally_before_pair_dispatch(self):
        case = recorded_rig()
        with patch('time.monotonic',case.clock):
            case.ctl.tick()
        self.assertEqual(wire(case),[('stop','right',1),('stop','left',1)])
        self.assertIsNone(case.ctl.execution)
        self.assertEqual(case.ctl.last_pair,(0,0))
        self.assertIsNone(case.backend.motion_write_fault)
        tick = next(row for row in case.trace.rows if row['event']=='attue_tick')
        self.assertEqual((tick['sequence'],tick['reason']),(890,'feedback_braking'))
        self.assertEqual(case.ctl.not_before,float('-inf'))


class PairBrakingPreviewTest(unittest.TestCase):
    def test_ample_budget_accepts_both_sides_with_slow_ack(self):
        case = rig(route_for(10.),[(10.,12.,12.,True)],10.07,right_s=.065)
        case.ctl.last_pair = (12,12)
        receipt = write_pair(case,1,(12,12),10.07)
        self.assertTrue(receipt['acknowledged'])
        self.assertEqual(wire(case),[('speed','right',-12),('speed','left',12)])
        self.assertAlmostEqual(receipt['completed_at'],10.140)
        self.assertIs(case.ctl.execution,case.action)

    def test_new_contact_or_pause_between_sides_still_rolls_back(self):
        for veto in ('measured_contact','gesture_paused','front_ir'):
            with self.subTest(veto=veto):
                case = rig(route_for(10.),[(10.,12.,12.,True)],10.)
                case.ctl.last_pair = (12,12)
                if veto == 'measured_contact':
                    case.state.validate_execution = lambda *args, **kwargs: case.state.error
                    case.driver.after_right = lambda: setattr(case.state,'error',veto)
                else:
                    case.driver.after_right = lambda: setattr(case.state,'hard',veto)
                with self.assertRaisesRegex(MotionWriteCancelled,veto) as error:
                    write_pair(case,1,(12,12),10.)
                self.assertTrue(error.exception.partial)
                self.assertEqual(wire(case),[('speed','right',-12)]+ROLLBACK)
                self.assertIsNotNone(case.backend.motion_write_fault)

    def test_contact_or_map_boundary_only_in_preview_prevents_either_side(self):
        # Leading edge at 1.12 m, true braking ends at 1.1543 m, and the
        # preview reaches 1.1666 m. Both tested boundaries start at 1.16 m.
        for boundary in ('measured_contact','outside_map'):
            with self.subTest(boundary=boundary):
                columns = 158 if boundary=='outside_map' else 320
                case = rig(route_for(10.,columns=columns),[(10.,12.,12.,True)],10.)
                case.ctl.last_pair = (12,12)
                if boundary=='measured_contact':
                    case.route.cells[100,158] = 1
                self.assertTrue(case.ctl.compatible_pair(case.route,10.,(12,12),action=case.action))
                with self.assertRaisesRegex(MotionWriteCancelled,'execution_pair_preview_'+boundary) as error:
                    write_pair(case,1,(12,12),10.)
                self.assertFalse(error.exception.partial)
                self.assertEqual(wire(case),[])
                self.assertIsNone(case.backend.motion_write_fault)

    def test_short_straight_scales_down_and_writes_the_pair(self):
        case = rig(route_for(10.,distance=.012),[(10.,0.,0.,True)],10.)
        with patch('time.monotonic',case.clock):
            case.ctl.tick()
        self.assertEqual(case.ctl.last_pair,(4,4))
        self.assertEqual(wire(case),[('speed','right',-4),('speed','left',4)])

    def test_missing_right_ack_keeps_existing_rollback(self):
        case = rig(route_for(10.),[(10.,12.,12.,True)],10.)
        case.ctl.last_pair = (12,12)
        send = case.driver.set_right_speed
        def fail_ack(value):
            send(value)
            if value:
                raise TimeoutError('missing right ACK')
        case.driver.set_right_speed = fail_ack
        with self.assertRaisesRegex(TimeoutError,'missing right ACK'):
            write_pair(case,1,(12,12),10.)
        self.assertEqual(wire(case),[('speed','right',-12)]+ROLLBACK)
        self.assertIsNotNone(case.backend.motion_write_fault)
