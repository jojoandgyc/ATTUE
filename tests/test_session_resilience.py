"""Injected runtime faults, no device opens or actual wheel commands."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from attue.continuation_worker import ContinuationResult
from attue.live_board import clocked_loop, shutdown_motor
from attue.live_recovery import LINK_RECOVERY_S
import test_action_publication as publication
import test_execution_clocked_loop as control_loop


class Recovering(RuntimeError):
    pass


class WriteRecovering(RuntimeError):
    reason='motor_write_recovering'
    partial=False


class SessionResilienceTest(unittest.TestCase):
    def test_continuation_failure_keeps_checked_action_and_does_not_hide_new_hazard(self):
        f=publication.ActionPublicationTest()
        f.setUp()
        long=replace(f.route,plan=replace(f.route.plan,distance_m=1.0))
        f.nav._publish(long)
        f.ctl.tick()
        active=f.ctl.execution
        self.assertIsNotNone(active)
        result=ContinuationResult(('latest',),f.nav._publication,None,10.01,10.02,ValueError('broken proposal'))
        f.nav._continuations=SimpleNamespace(latest=lambda:result)
        f.until(10.05)
        self.assertEqual(f.nav.execution_read(f.clock()),(active.route,None))
        f.ctl.tick()
        self.assertIs(f.ctl.execution,active)
        self.assertTrue(any(f.ctl.last_pair))
        f.hub.infrared('front_ir',f.clock())
        f.ctl.tick()
        self.assertEqual(f.ctl.last_pair,(0,0))

    def test_duplicate_status_is_ignored_without_zero_while_original_sample_is_fresh(self):
        helper=control_loop.ExecutionClockedLoopTest()
        f,clock,motor,calls=helper.make()
        good=motor.feedback
        seen=0
        accepted=[]
        f.state.feedback=lambda row:accepted.append(row['timestamp'])
        def read():
            nonlocal seen
            row=good()
            seen+=1
            if seen==2:
                row['timestamp']=accepted[-1]
            return row
        motor.feedback=read
        helper.run_loop(f,clock,duration=.35)
        self.assertTrue(any(k=='attue_feedback_rejected' for k,_ in f.log.rows))
        self.assertTrue(any(k=='attue_feedback_clock_recovered' for k,_ in f.log.rows))
        self.assertEqual(len(accepted),seen-1)
        self.assertTrue(all(any(pair) for kind,_,pair in calls if kind=='write'))

    def test_repeated_clock_rejection_stops_on_old_sample_without_exiting_session(self):
        helper=control_loop.ExecutionClockedLoopTest()
        f,clock,motor,calls=helper.make()
        good=motor.feedback
        motor.feedback=lambda:dict(good(),timestamp=10.)
        helper.run_loop(f,clock,duration=.30)
        self.assertTrue(any(kind=='write' and pair==(0,0) for kind,_,pair in calls))
        self.assertEqual(f.ctl.history[-1][0],10.)
        self.assertTrue(any(k=='attue_session_stop' for k,_ in f.log.rows))

    def exercise_link(self, source, *, bad_proof=False, wrong_sequence=False, persistent=False, pause=False):
        helper=control_loop.ExecutionClockedLoopTest()
        f,clock,motor,calls=helper.make()
        accepted=[]
        f.state.feedback=lambda row:accepted.append(row['timestamp'])
        f.state.invalidate_wheels=lambda stamp:calls.append(('invalidate',stamp,None))
        f.ctl.cancel_error=WriteRecovering
        normal_read,normal_write=motor.feedback,motor.write
        episode=None
        probe_count=0
        old_sequence=None
        def enter():
            nonlocal episode
            episode=clock()
            motor.feedback_recovery_active=True
            motor.feedback_recovery_diagnostics=dict(outcome='in_progress',failed_sequence=501)
            calls.append(('link_fault',clock(),None))
        def write(intent):
            nonlocal old_sequence
            if source=='write' and episode is None and not intent.stop:
                old_sequence=intent.sequence
                enter()
                raise WriteRecovering()
            if motor.feedback_recovery_active:
                self.fail('normal write during exclusive handshake')
            return normal_write(intent)
        def read():
            nonlocal probe_count
            if source=='read' and episode is None and clock()>=10.1-1e-8:
                enter()
                raise Recovering('read ongoing')
            if episode is None:
                return normal_read()
            probe_count+=1
            calls.append(('probe',clock(),probe_count))
            clock.advance(.005)
            if persistent or probe_count==1:
                raise Recovering('link ongoing')
            motor.feedback_recovery_active=False
            motor.feedback_recovery_diagnostics=dict(outcome='recovered',fence_completed=True,
                failed_sequence=500 if wrong_sequence else 501,
                stop_acknowledged=['right'] if bad_proof else ['left','right'],error_codes=dict(left=0,right=0))
            if probe_count==4:
                return dict(timestamp=clock(),left_rpm=1.,right_rpm=1.)  # resets zero count
            return dict(timestamp=clock(),left_rpm=0.,right_rpm=0.)
        motor.write,motor.feedback=write,read
        def new_source():
            f.state.candidate=f.route(cap=5,stamp=clock())
            if pause:
                f.state.hard='gesture_paused'
        new_at=10.405
        clock.events.append((new_at,new_source))
        sensors=SimpleNamespace(done=SimpleNamespace(is_set=lambda:False),hub=SimpleNamespace(gesture_paused=lambda:pause))
        if bad_proof or wrong_sequence or persistent:
            expected='without proven dual STOP' if bad_proof or wrong_sequence else 'recovery deadline exceeded'
            with self.assertRaisesRegex(RuntimeError,expected):
                clocked_loop(f.ctl,sensors,f.ctl.stop,SimpleNamespace(cancel=WriteRecovering,feedback=Recovering),
                             f.log,duration=LINK_RECOVERY_S+1,clock=clock)
            self.assertFalse(any(k=='write' for k,t,_ in calls if t>=episode))
            return
        clocked_loop(f.ctl,sensors,f.ctl.stop,SimpleNamespace(cancel=WriteRecovering,feedback=Recovering),
                     f.log,duration=.55,clock=clock)
        verified=next(r for k,r in f.log.rows if k=='attue_recovery' and r['phase']=='standstill_verified')
        self.assertEqual([r['consecutive_zero'] for k,r in f.log.rows if k=='attue_recovery_stillness'],[1,0,1,2])
        self.assertFalse(any(episode<stamp<verified['verified_at'] for stamp in accepted))
        self.assertFalse(any(k=='write' and any(pair) and episode<=t<new_at for k,t,pair in calls))
        acknowledgements=[r for k,r in f.log.rows if k=='attue_write' and r['sequence']!=old_sequence
                          and r['left_rpm'] and r['right_rpm']]
        self.assertFalse(any(r['sequence']==old_sequence for k,r in f.log.rows if k=='attue_write'))
        if pause:
            self.assertFalse(any(k=='write' and any(pair) and t>=episode for k,t,pair in calls))
        else:
            diagnostic=[(k,r) for k,r in f.log.rows if k in ('attue_candidate_not_admitted','attue_tick',
                'attue_execution_admitted','attue_pair_deferred','attue_recovery')]
            self.assertTrue(acknowledgements,diagnostic)
            self.assertTrue(any(k=='write' and any(pair) and t>=new_at for k,t,pair in calls),diagnostic)

    def test_read_and_write_recovery_keep_session_and_require_fresh_candidate(self):
        for source in ('read','write'):
            with self.subTest(source=source):
                self.exercise_link(source)

    def test_link_deadline_and_invalid_stop_proof_never_authorize_motion(self):
        self.exercise_link('write',bad_proof=True)
        self.exercise_link('write',wrong_sequence=True)
        self.exercise_link('write',persistent=True)

    def test_pause_in_recovery_cannot_rearm(self):
        self.exercise_link('write',pause=True)

    def test_repeated_distinct_recoveries_are_bounded(self):
        f,clock,motor,calls=control_loop.ExecutionClockedLoopTest().make()
        f.state.invalidate_wheels=lambda now:None
        reads=0
        def read():
            nonlocal reads
            reads+=1
            clock.advance(.005)
            if (reads-1)%4==0:
                motor.feedback_recovery_active=True
                motor.feedback_recovery_diagnostics=dict(outcome='in_progress',failed_sequence=reads)
                raise Recovering('new outage')
            motor.feedback_recovery_active=False
            motor.feedback_recovery_diagnostics=dict(outcome='recovered',failed_sequence=reads-(reads-1)%4,
                fence_completed=True,stop_acknowledged=['left','right'],error_codes=dict(left=0,right=0))
            return dict(timestamp=clock(),left_rpm=0.,right_rpm=0.)
        motor.feedback=read
        sensors=SimpleNamespace(done=SimpleNamespace(is_set=lambda:False),hub=SimpleNamespace(gesture_paused=lambda:False))
        with self.assertRaisesRegex(RuntimeError,'recovery rate limit exceeded'):
            clocked_loop(f.ctl,sensors,f.ctl.stop,SimpleNamespace(cancel=WriteRecovering,feedback=Recovering),
                         f.log,duration=2.,clock=clock)
        phases=[r['phase'] for k,r in f.log.rows if k=='attue_recovery']
        self.assertEqual(phases.count('standstill_verified'),2)
        self.assertEqual(phases[-1],'rate_exhausted')
        self.assertFalse(any(k=='write' and any(pair) for k,_,pair in calls))

    def test_terminal_during_exclusive_recovery_does_not_interleave_stop(self):
        helper=control_loop.ExecutionClockedLoopTest()
        f,clock,motor,calls=helper.make()
        motor.feedback_recovery_active=True
        normal=motor.feedback
        attempts=0
        def feedback():
            nonlocal attempts
            if motor.feedback_recovery_active:
                attempts+=1
                calls.append(('handshake_stop',clock(),None))
                if attempts==1:
                    raise Recovering('pending')
                motor.feedback_recovery_active=False
            return normal()
        motor.feedback=feedback
        write=motor.write
        def acknowledge(intent):
            return dict(write(intent),dispatched=True)
        motor.write=acknowledge
        result=shutdown_motor(motor,f.ctl.intent_type,9,f.log,Recovering,clock=clock,sleep=clock.advance)
        self.assertTrue(result['stop_acknowledged'])
        self.assertEqual([r[0] for r in calls[:4]],['handshake_stop','handshake_stop','feedback','write'])
        self.assertTrue(all(pair==(0,0) for kind,_,pair in calls if kind=='write'))