"""No-device regressions for run_20261130_123919_c6ac0d01.

Use archived clock boundaries, with a fake route, bus and injected host delay.
The recording cannot identify the function that consumed each host interval.
"""
import unittest

import test_execution_clocked_loop as clocked


class FieldFeedbackSlotsTest(unittest.TestCase):
    def case(self, start, cap):
        f,clock,motor,calls=clocked.ExecutionClockedLoopTest().make()
        f.clock.now=clock.now=start
        f.state.candidate=f.route(cap=cap)
        return f,clock,motor,calls

    def test_cap118_identical_pair_yields_regular_read_at_its_real_slot(self):
        tick=5034.926022087
        slot=5034.831123488+.10
        f,clock,motor,calls=self.case(tick,118)
        ctl=f.ctl
        ctl.last_pair=(24,24)
        ctl.last_write=5034.705663676
        ctl.feedback_slot_at=slot
        ctl.history.append((5034.861461582,24.,24.,True))
        ctl.motion=lambda route,now,dt: ((24,24),"straight")
        with self.assertRaisesRegex(RuntimeError,"feedback_refresh_before_pair") as thrown:
            ctl.tick(reserve_feedback=True)
        self.assertEqual(thrown.exception.slot_at,slot)
        self.assertFalse(thrown.exception.partial)
        self.assertEqual(motor.registers,[])
        # Give the real writer a new measured sample, then recompute the pair.
        clock.now=slot
        motor.read_delay=.030
        ctl.feedback()
        ctl.feedback_slot_at=slot+.10
        ctl.tick(reserve_feedback=True)
        self.assertEqual([row[0] for row in calls],["feedback","write"])
        self.assertEqual(calls[-1][2],(24,24))

    def cap1107(self, *, late=False, contact=False):
        sampled=5068.236449566
        requested=5068.355546836
        watchdog=5068.428091803
        f,clock,motor,calls=self.case(sampled,1107)
        ctl=f.ctl
        ctl.sequence=663
        v,w=ctl.model.motion(7,13)
        f.state.candidate=f.route(cap=1107,action="arc_left",distance=1.2,angle=1.2*w/v)
        ctl.last_pair=(2,4)
        ctl.last_write=5068.180
        slow=False
        ctl.motion=lambda route,now,dt: ((7,13),"arc_left")
        read=f.state.execution_read
        def expensive_read(now):
            nonlocal slow
            if slow:
                slow=False
                clock.advance(watchdog-requested)
            return read(now)
        f.state.execution_read=expensive_read
        f.state.feedback_priority_snapshot=lambda now,route: (f.state.candidate,f.state.hard)
        normal_feedback=motor.feedback
        def feedback():
            nonlocal slow
            slow=False
            return normal_feedback()
        motor.feedback=feedback
        emit=f.log.emit
        def log(kind,**fields):
            nonlocal slow
            emit(kind,**fields)
            if kind=="attue_tick" and fields["sequence"]==664:
                clock.advance(requested-clock())
            if kind=="attue_pair_deferred" and fields["sequence"]==664:
                slow=True
                motor.read_delay=.072902833
                if late:
                    clock.advance(watchdog-requested)
                if contact:
                    f.state.latest="measured_contact"
        f.log.emit=log
        clocked.ExecutionClockedLoopTest().run_loop(f,clock,duration=.203)
        return f,calls,requested

    def test_cap1107_reads_before_expensive_route_work_and_never_replays_the_old_pair(self):
        f,calls,requested=self.cap1107()
        refreshed=next(r for k,r in f.log.rows if k=="attue_pair_feedback_refresh")
        self.assertEqual(refreshed["sequence"],664)
        self.assertAlmostEqual(refreshed["started_at"],requested)
        self.assertFalse(refreshed["priority_stopped"])
        self.assertFalse(any(k=="attue_write" and r["sequence"]==664 for k,r in f.log.rows))
        self.assertEqual(next(k for k,t,v in calls if t>=requested),"feedback")
        self.assertTrue(any(k=="attue_write" and r["sequence"]>664 and r["left_rpm"]==7
                            and r["right_rpm"]==13 for k,r in f.log.rows))

    def test_actual_sample_expiry_still_stops_before_read(self):
        f,calls,requested=self.cap1107(late=True)
        hold=next(r for k,r in f.log.rows if k=="attue_priority_hold")
        self.assertEqual(hold["reason"],"wheel_history_gap")
        self.assertEqual(next((k,v) for k,t,v in calls if t>=requested),("write",(0,0)))

    def test_approaching_read_slot_after_right_ack_never_splits_healthy_pair(self):
        f,clock,motor,_=self.case(10.,118)
        ctl=f.ctl
        ctl.history.append((10.,0.,0.,True))
        ctl.feedback_slot_at=10.040
        wire=[]
        def right_then_left(intent):
            ctl.guard(intent,pair_start=True)
            # Production guarded_motion_check marks this immediately after
            # the successful pre-pair guard, before returning to the bus owner.
            ctl._pair_guard_passed=True
            wire.append("right")
            clock.advance(.023)
            ctl.guard(intent)
            wire.append("left")
            return {"acknowledged":True}
        motor.write=right_then_left
        ctl.tick(reserve_feedback=True)
        self.assertEqual(wire,["right","left"])

    def test_measured_pair_cost_reserves_wire_before_read_but_does_not_latch(self):
        # Actual seq84 first transaction and dual ACK completion.
        begin=5034.504575186
        end=5034.574995123
        f,clock,_,_=self.case(end,118)
        ctl=f.ctl
        receipt={"dispatched":True,"acknowledged":True,"kind":"speed","transactions":[{
            "function":"0x10","register":"0x0041","stage":"complete",
            "started":begin,"first_rx_ms":19.0}]}
        ctl._pace_after_speed_attempt(begin,end,receipt)
        ctl.history.append((end,0,0,True))
        ctl.feedback_slot_at=end+.05
        with self.assertRaisesRegex(RuntimeError,"feedback_refresh_before_pair"):
            ctl._reserve_feedback_for_pair(end)
        clock.now=end+.41
        ctl.history.append((clock(),0,0,True))
        ctl.feedback_slot_at=clock()+.05
        ctl._reserve_feedback_for_pair(clock())

    def test_new_contact_stops_before_reserved_read(self):
        f,calls,requested=self.cap1107(contact=True)
        hold=next(r for k,r in f.log.rows if k=="attue_priority_hold")
        self.assertEqual(hold["reason"],"measured_contact")
        self.assertEqual(next((k,v) for k,t,v in calls if t>=requested),("write",(0,0)))

    def test_slow_reads_allow_measured_motion_only_while_wire_budget_fits(self):
        # Stress timings, not an assertion that the archived serial link had a
        # constant delay. A strict read-start + 100 ms schedule with a 25 ms
        # wire reserve would never write at all with 80 ms reads.
        for read_s,can_move in ((.080,True),(.130,False)):
            with self.subTest(read_s=read_s):
                f,clock,motor,calls=self.case(10.,118)
                f.ctl.history.append((9.97,0.,0.,True))
                motor.read_delay=read_s
                write=motor.write
                def serial_write(intent):
                    receipt=write(intent)
                    if not intent.stop:
                        clock.advance(.020)
                    return receipt
                motor.write=serial_write
                clocked.ExecutionClockedLoopTest().run_loop(f,clock,duration=.9)
                reads=[t for op,t,_ in calls if op=="feedback"]
                moving=[pair for op,t,pair in calls if op=="write" and any(pair)]
                self.assertGreater(len(reads),5)
                self.assertLessEqual(max(b-a for a,b in zip(reads,reads[1:])),.15+1e-9)
                self.assertEqual(bool(moving),can_move)
                if can_move:
                    self.assertIn((24,24),moving)
