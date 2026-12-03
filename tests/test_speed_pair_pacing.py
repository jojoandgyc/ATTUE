"""Exercise wire-relative pacing, emergency STOP, and recomputation without devices."""
from dataclasses import replace
import unittest

import test_action_execution as fixtures


class PairBus:
    """The first real request may start well after entering write()."""
    def __init__(self, clock, *, setup=0., first_rx=.001, side_time=.003, metadata=True):
        self.clock=clock
        self.setup,self.first_rx,self.side_time=setup,first_rx,side_time
        self.metadata=metadata
        self.guard=None
        self.events=[]
        self.commands=[]
        self.before_speed=None
        self.between_sides=None

    def write(self, intent):
        self.commands.append(intent)
        if intent.stop:
            self.events.append(("stop",self.clock(),intent.capture_id))
            return dict(kind="stop",dispatched=True,acknowledged=True,completed_at=self.clock())
        self.clock.now+=self.setup
        self.guard(intent,pair_start=True)
        if self.before_speed:
            self.before_speed()
        rows=[]
        for side,register in (("right","0x0041"),("left","0x0045")):
            if side=="left":
                if self.between_sides:
                    self.between_sides()
                self.guard(intent)
            stamp=self.clock()
            self.events.append((side,stamp,intent.capture_id))
            self.clock.now+=self.side_time
            rows.append(dict(function="0x10",register=register,stage="complete",rx_uncertain=False,
                             started=stamp,first_rx_ms=self.first_rx*1000))
        return dict(kind="speed",dispatched=True,acknowledged=True,
                    transactions=rows if self.metadata else [],completed_at=self.clock())


class SpeedPairPacingTest(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.ActionExecutionTest()
        self.f.setUp()
        self.ctl,self.clock,self.state=self.f.ctl,self.f.clock,self.f.state
        self.bus=PairBus(self.clock)
        self.bus.guard=self.ctl.guard
        self.ctl.motor=self.bus

    def sample_and_tick(self, stamp, *, cap=None):
        self.clock.now=stamp
        self.ctl.history.append((stamp,0.,0.,True))
        if cap is not None:
            self.state.candidate=self.f.route(cap=cap)
        self.ctl.tick()

    def test_wait_uses_first_wire_reply_and_recomputes_latest_pending_action(self):
        self.bus.setup=.028
        self.bus.first_rx=.003
        self.ctl.tick()
        first=self.bus.events[0][1]
        self.assertAlmostEqual(first,10.028)
        self.assertAlmostEqual(self.ctl.speed_pair_not_before,10.081)
        self.assertEqual([e[0] for e in self.bus.events],["right","left"])
        self.assertAlmostEqual(self.bus.events[1][1]-first,.003)
        # A later call will have no preparation delay. Merely spacing the
        # executor ticks would have let it preempt the actual wire interval.
        self.bus.setup=0.
        self.sample_and_tick(10.051,cap=2)
        self.sample_and_tick(10.069,cap=3)
        self.assertEqual(len(self.bus.commands),1)
        self.assertEqual(self.ctl.last_write,10.034)
        self.sample_and_tick(10.08101,cap=4)
        rights=[(t,cap) for side,t,cap in self.bus.events if side=="right"]
        self.assertEqual([cap for _,cap in rights],[1,4])
        self.assertGreaterEqual(rights[1][0]-rights[0][0],.050)
        self.assertTrue(any(name=="attue_speed_pair_rate_limited" for name,_ in self.f.log.rows))

    def test_stop_bypasses_pacing_and_does_not_erase_previous_speed_budget(self):
        self.ctl.tick()
        original=self.ctl.speed_pair_not_before
        self.state.hard="front_ir"
        self.sample_and_tick(10.020)
        self.assertEqual(self.bus.events[-1],("stop",10.020,0))
        self.assertEqual(self.ctl.speed_pair_not_before,original)
        self.state.hard=None
        self.sample_and_tick(10.035,cap=2)
        self.assertEqual(len(self.bus.commands),2)
        self.sample_and_tick(10.052,cap=3)
        self.assertEqual(self.bus.events[-1][0],"left")
        self.assertEqual(self.bus.events[-1][2],3)

    def test_previous_pair_cannot_continue_after_new_reverse_route_while_limited(self):
        self.ctl.tick()
        self.clock.now=10.025
        self.ctl.history.append((self.clock(),0.,0.,True))
        self.state.candidate=self.f.route(cap=2,action="reverse",distance=-.80)
        self.ctl.tick()
        self.assertEqual(self.bus.commands[-1].reason,"speed_pair_rate_limit_unsafe_hold")
        self.assertTrue(self.bus.commands[-1].stop)
        self.assertEqual(self.bus.events[-1],("stop",10.025,2))

    def test_missing_ack_timing_uses_completion_instead_of_early_timestamp(self):
        self.bus.metadata=False
        self.bus.setup=.028
        self.ctl.tick()
        self.assertAlmostEqual(self.ctl.speed_pair_not_before,10.084)
        self.bus.setup=0.
        self.sample_and_tick(10.070,cap=2)
        self.assertEqual(len(self.bus.commands),1)
        self.sample_and_tick(10.085,cap=3)
        self.assertEqual(self.bus.events[-1][2],3)

    def test_first_reply_plus_exact_fifty_ms_is_a_valid_boundary(self):
        self.clock.now=10.05
        self.ctl.history.append((10.05,0.,0.,True))
        self.bus.first_rx=0.
        self.ctl.tick()
        self.sample_and_tick(10.10,cap=2)
        self.assertEqual([r[2] for r in self.bus.events if r[0]=="right"],[1,2])

    def test_feedback_only_deferral_does_not_consume_a_speed_slot(self):
        def defer():
            self.bus.before_speed=None
            exc=RuntimeError("refresh before pair")
            exc.feedback_refresh_required=True
            exc.partial=False
            raise exc
        self.bus.before_speed=defer
        with self.assertRaisesRegex(RuntimeError,"refresh before pair"):
            self.ctl.tick()
        self.assertFalse(self.bus.events)
        self.sample_and_tick(10.015,cap=2)
        self.assertEqual(self.bus.events[0],("right",10.015,2))

    def test_interrupted_pair_still_paces_following_nonzero_attempt(self):
        def withdraw():
            self.bus.between_sides=None
            self.state.hard="gesture_paused"
        self.bus.between_sides=withdraw
        with self.assertRaisesRegex(RuntimeError,"gesture_paused"):
            self.ctl.tick()
        self.assertEqual([r[0] for r in self.bus.events],["right"])
        self.assertAlmostEqual(self.ctl.speed_pair_not_before,10.053)
        self.sample_and_tick(10.020)
        self.assertEqual(self.bus.events[-1][0],"stop")
        self.state.hard=None
        self.sample_and_tick(10.040,cap=2)
        self.assertEqual([r[0] for r in self.bus.events],["right","stop"])
        self.sample_and_tick(10.060,cap=3)
        self.assertEqual([r[0] for r in self.bus.events],["right","stop","right","left"])


if __name__=="__main__":
    unittest.main()