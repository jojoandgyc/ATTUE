"""Explicit stops use the normal writer phase before a potentially slow read."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from attue.live_board import clocked_loop
import test_action_execution as fixtures


class ScheduledClock(fixtures.Clock):
    def __init__(self):
        super().__init__()
        self.events=[]

    def advance(self, seconds):
        end=self.now+max(0.,seconds)
        while self.events and self.events[0][0]<=end:
            stamp,callback=self.events.pop(0)
            self.now=stamp
            callback()
        self.now=end


class Stop:
    def __init__(self, clock):
        self.clock=clock
    def is_set(self):
        return False
    def wait(self, seconds):
        self.clock.advance(seconds)
        return False


class ReadMotor(fixtures.Motor):
    communication_fault=None
    feedback_recovery_active=False
    def __init__(self, clock, calls):
        super().__init__()
        self.clock,self.calls=clock,calls
        self.read_delay=0.
    def set_gesture_paused(self, paused):
        pass
    def feedback(self):
        self.calls.append(('feedback',self.clock(),None))
        self.clock.advance(self.read_delay)
        last=self.commands[-1] if self.commands else None
        return dict(timestamp=self.clock(),left_rpm=last.left_rpm if last else 0.,
                    right_rpm=last.right_rpm if last else 0.)
    def write(self, intent):
        result=super().write(intent)
        self.calls.append(('write',self.clock(),(intent.left_rpm,intent.right_rpm)))
        return result


class ExecutionClockedLoopTest(unittest.TestCase):
    def make(self):
        f=fixtures.ActionExecutionTest()
        f.setUp()
        clock=ScheduledClock()
        calls=[]
        motor=ReadMotor(clock,calls)
        motor.guard=f.ctl.guard
        f.ctl.clock=clock
        f.ctl.motor=motor
        f.ctl.stop=Stop(clock)
        f.ctl.history.clear()
        return f,clock,motor,calls

    def run_loop(self, f, clock, duration=.3):
        sensors=SimpleNamespace(done=SimpleNamespace(is_set=lambda:False),
                                hub=SimpleNamespace(gesture_paused=lambda:bool(f.state.hard)))
        clocked_loop(f.ctl,sensors,f.ctl.stop,SimpleNamespace(feedback=ValueError,cancel=RuntimeError),
                     f.log,duration=duration,clock=clock)

    def test_pause_contact_and_committed_hold_stop_before_due_slow_feedback(self):
        for kind in ('pause','contact','hold'):
            with self.subTest(kind=kind):
                f,clock,motor,calls=self.make()
                def veto():
                    motor.read_delay=.15
                    if kind=='pause':
                        f.state.hard='gesture_paused'
                    elif kind=='contact':
                        f.state.latest='measured_contact'
                    else:
                        f.clock.now=clock()
                        p=replace(f.route().plan,action='hold',distance_m=0.,angle_rad=0.,
                                  cap=2,reason='following_distance')
                        f.state.candidate=replace(f.state.candidate,plan=p,accepted_at=clock())
                clock.events.append((10.1,veto))
                self.run_loop(f,clock)
                zero=next(i for i,row in enumerate(calls) if row[0]=='write' and
                          row[1]>=10.1-1e-8 and row[2]==(0,0))
                reading=next(i for i,row in enumerate(calls) if row[0]=='feedback' and row[1]>=10.1-1e-8)
                self.assertLess(zero,reading)
                self.assertTrue(any(row[0]=='write' and any(row[2]) for row in calls[:zero]))

    def test_priority_stop_cannot_become_motion_if_authority_clears_before_tick(self):
        f,clock,motor,calls=self.make()
        base=f.state.execution_read
        def read(now):
            route,hazard=base(now)
            if hazard:
                f.state.hard=None
            return route,hazard
        f.state.execution_read=read
        def pause():
            f.state.hard='gesture_paused'
            motor.read_delay=.15
        clock.events.append((10.1,pause))
        self.run_loop(f,clock)
        self.assertIn(('write',10.1,(0,0)),[(k,round(t,6),v) for k,t,v in calls])
        at_pause=[v for k,t,v in calls if k=='write' and abs(t-10.1)<1e-6]
        self.assertEqual(at_pause,[(0,0)])

    def test_normal_board_loop_keeps_nonzero_after_source_expiry_without_new_candidate(self):
        f,clock,motor,calls=self.make()
        clock.events.append((10.1,lambda:setattr(f.state,'candidate',None)))
        self.run_loop(f,clock,duration=.7)
        later=[v for k,t,v in calls if k=='write' and t>10.35]
        self.assertTrue(later)
        self.assertTrue(all(any(v) for v in later))

    def test_preflight_read_rebases_feedback_even_between_control_ticks(self):
        f,clock,motor,calls=self.make()
        motor.read_delay=.060
        def read_early(now):
            return len(f.ctl.history)==1
        f.ctl.feedback_refresh_needed=read_early
        self.run_loop(f,clock,duration=.295)
        reads=[t for kind,t,_ in calls if kind=='feedback']
        self.assertGreaterEqual(len(reads),4)
        self.assertAlmostEqual(reads[0],10.)
        self.assertAlmostEqual(reads[1],10.060)
        self.assertAlmostEqual(reads[2],10.160)
        self.assertAlmostEqual(reads[3],10.260)


if __name__=='__main__':
    unittest.main()
