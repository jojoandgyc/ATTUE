"""Safe streaming handoff and the recorded feedback-defer timing, no devices."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_execution_clocked_loop import ExecutionClockedLoopTest
from test_pair_braking_preview import rig, route_for, wire
from test_pair_feedback_schedule import MotionWriteCancelled


RUN=Path('/home/topeet/Desktop/ATTUE/runs/run_20261127_203131_f0a8b307/events.jsonl')


class MotionContinuityTest(unittest.TestCase):
    def fixture(self):
        result=rig(route_for(10.),[(10.,8.,8.,True)],10.)
        result.ctl.last_pair=(8,8)
        result.ctl.last_write=9.99
        result.ctl.last_tick=9.95
        return result

    def test_short_replacement_cannot_retire_the_checked_long_action(self):
        case=self.fixture()
        case.state.route=route_for(10.,cap=2,distance=.005,ready=10.)
        with patch('time.monotonic',case.clock):
            case.ctl.tick()
        self.assertIs(case.ctl.execution,case.action)
        self.assertTrue(wire(case))
        self.assertTrue(all(op=='speed' and rpm for op,_,rpm in wire(case)))
        self.assertTrue(any(r['event']=='attue_candidate_not_admitted' and r['stage']=='replacement'
                            for r in case.trace.rows))

    def test_checked_new_curve_waits_through_both_sides_then_overwrites_without_stop(self):
        case=self.fixture()
        new=route_for(10.,cap=2,distance=1.,angle=-.18,action='arc_right',ready=10.)
        case.driver.after_right=lambda:setattr(case.state,'route',new)
        with patch('time.monotonic',case.clock):
            case.ctl.tick()
            self.assertEqual(case.ctl.execution.route.plan.cap,1)
            self.assertEqual([side for _,side,_ in wire(case)],['right','left'])
            case.clock.advance(.06)
            case.ctl.history.append((case.clock(),*case.ctl.last_pair,True))
            case.ctl.tick()
        self.assertEqual(case.ctl.execution.route.plan.cap,2)
        self.assertEqual([side for _,side,_ in wire(case)],['right','left','right','left'])
        self.assertTrue(all(op=='speed' and rpm for op,_,rpm in wire(case)))
        self.assertEqual(sum(r['event']=='attue_write' and r['receipt']['acknowledged'] for r in case.trace.rows),2)

    def test_candidate_map_with_real_contact_can_still_revoke_in_flight(self):
        case=self.fixture()
        new=route_for(10.,cap=2,distance=1.,angle=-.18,action='arc_right',ready=10.)
        new.cells[100,155]=1  # within the old actual braking envelope
        case.driver.after_right=lambda:setattr(case.state,'route',new)
        with patch('time.monotonic',case.clock):
            with self.assertRaisesRegex(MotionWriteCancelled,'new_map_revoked_pair') as caught:
                case.ctl.tick()
        self.assertTrue(caught.exception.partial)
        self.assertTrue(any(op=='stop' for op,_,_ in wire(case)))

    def test_unknown_alternative_does_not_stop_but_independent_unknown_veto_does(self):
        case=self.fixture()
        proposal=route_for(10.,cap=2,distance=0.,action='hold',reason='no_viable_sweep',ready=10.)
        case.state.route=replace(proposal,plan=replace(proposal.plan,blocker=('unknown',100,158)))
        with patch('time.monotonic',case.clock):
            case.ctl.tick()
            self.assertIs(case.ctl.execution,case.action)
            self.assertTrue(all(op!='stop' for op,_,_ in wire(case)))
            case.state.validate_execution=lambda *a,**k:'unknown_swept_space'
            case.clock.advance(.061)
            case.ctl.history.append((case.clock(),*case.ctl.last_pair,True))
            case.ctl.tick()
        self.assertIsNone(case.ctl.execution)
        self.assertEqual([op for op,_,_ in wire(case)[-2:]],['stop','stop'])

    def test_late_pre_wire_check_requests_real_feedback_before_any_new_speed(self):
        f,clock,motor,calls=ExecutionClockedLoopTest().make()
        initial_emit=f.log.emit
        delayed=False
        def emit(event,**fields):
            nonlocal delayed
            initial_emit(event,**fields)
            if event=='attue_tick' and fields['sequence']==2 and not delayed:
                delayed=True
                clock.advance(.043)
        f.log.emit=emit
        ExecutionClockedLoopTest().run_loop(f,clock,duration=.31)
        deferred=next(r for k,r in f.log.rows if k=='attue_pair_deferred')
        refreshed=next(r for k,r in f.log.rows if k=='attue_pair_feedback_refresh')
        self.assertEqual(refreshed['sequence'],deferred['sequence'])
        self.assertEqual(refreshed['started_at'],refreshed['requested_at'])
        self.assertFalse(refreshed['priority_stopped'])
        self.assertTrue(all(any(pair) for action,_,pair in calls if action=='write'))
        self.assertNotIn(deferred['sequence'],[r['sequence'] for k,r in f.log.rows if k=='attue_write'])

    def test_real_staleness_at_retry_stops_before_slow_feedback_and_never_replays_pair(self):
        f,clock,motor,calls=ExecutionClockedLoopTest().make()
        emit=f.log.emit
        inject=True
        def delayed(event,**fields):
            nonlocal inject
            emit(event,**fields)
            if event=='attue_tick' and fields['sequence']==2 and inject:
                inject=False
                clock.advance(.115)  # .050 + .115: the real sample is 165 ms old
        f.log.emit=delayed
        ExecutionClockedLoopTest().run_loop(f,clock,duration=.31)
        deferred=next(r for k,r in f.log.rows if k=='attue_pair_deferred')
        refreshed=next(r for k,r in f.log.rows if k=='attue_pair_feedback_refresh')
        self.assertGreater(deferred['feedback_age_s'],.15)
        self.assertTrue(refreshed['priority_stopped'])
        later=[(action,pair) for action,t,pair in calls if t>=deferred['t']]
        self.assertEqual(later[:2],[('write',(0,0)),('feedback',None)])
        self.assertNotIn(deferred['sequence'],[r['sequence'] for k,r in f.log.rows if k=='attue_write'])

    @unittest.skipUnless(RUN.is_file(),'requires the 20:31:31 field log')
    def test_recorded_deferral_arrived_after_the_real_150_ms_freshness_limit(self):
        with RUN.open() as stream:
            rows=[r for r in map(json.loads,stream) if r['event'] in (
                'attue_feedback','attue_pair_deferred','attue_write','attue_execution_admitted')]
        defer=next(r for r in rows if r['event']=='attue_pair_deferred' and r['sequence']==669)
        actual_before=next(r for r in reversed(rows) if r['event']=='attue_feedback'
                           and r['sampled_at']<=defer['t'])
        actual_after=next(r for r in rows if r['event']=='attue_feedback' and r['sampled_at']>defer['t'])
        takeover=next(r for r in rows if r['event']=='attue_execution_admitted' and r['execution_id']==8)
        self.assertEqual(takeover['replaces'],7)
        self.assertGreater(defer['t']-actual_before['sampled_at'],.15)
        self.assertGreater(actual_after['sampled_at']-actual_before['sampled_at'],.30)
        self.assertFalse(any(r['event']=='attue_write' and r['sequence']==669 for r in rows))