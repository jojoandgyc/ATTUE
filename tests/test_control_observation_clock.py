"""Freshness checks sample their clock after acquiring current observations."""
from types import SimpleNamespace
import threading
import unittest

from attue.live_control import Executor
from attue.live_sensor import LiveSensorHub
from attue.live_session import Navigation
from test_perception import MOUNT


class ControlObservationClockTest(unittest.TestCase):
    def test_read_checks_ir_at_access_time_instead_of_earlier_tick_time(self):
        stamp = [10.]
        hub = LiveSensorHub(MOUNT, lambda: stamp[0])
        hub.generation = 1
        hub._target_head = (1, 10., (1, 1, 1))
        hub.operator(None)
        hub.infrared(None, 10.)
        plan = SimpleNamespace(action="straight", epoch=(1, 1), target_id=(1, 1, 1),
                               map_stamp=10., target_stamp=10., valid_until=10.25,
                               search_anchor=None)
        route = SimpleNamespace(plan=plan, observation=SimpleNamespace(camera_generation=1))
        nav = Navigation(hub, MOUNT, SimpleNamespace(emit=lambda *a, **k: None),
                         ".", mapper=False, graph=False, clock=lambda: stamp[0])
        nav._publish(route)

        class CompletedResults:
            sampled = False
            def latest(self):
                if not self.sampled:
                    stamp[0] = 10.05
                    hub.infrared(None, stamp[0])
                    self.sampled = True
                return None

        nav._continuations = CompletedResults()
        selected, reason = nav.read(10.)
        self.assertIsNone(reason)
        self.assertIs(selected, route)
        self.assertEqual(plan.map_stamp, 10.)
        self.assertEqual(plan.target_stamp, 10.)
        # The original threshold still rejects genuinely old and invalid future IR.
        stamp[0] = 10.21
        self.assertEqual(nav.read(10.21)[1], "ir_stale")
        hub.infrared(None, 11.)
        self.assertEqual(hub.route_interlock(None, 1, plan), "ir_stale")

    def test_write_guard_rechecks_deadline_after_state_access(self):
        stamp = [10.]
        plan = SimpleNamespace(action="straight", epoch=(1, 1), target_id=(1, 1, 1),
                               valid_until=10.1, search_anchor=None)
        route = SimpleNamespace(plan=plan)
        def read(now):
            stamp[0] = 10.11
            return route, None
        state = SimpleNamespace(read=read)
        executor = Executor(None, SimpleNamespace(max_rpm=80), SimpleNamespace(max_rpm=80),
                            state, None, threading.Event(),
                            None, None, clock=lambda: stamp[0])
        executor.pending = route
        intent = SimpleNamespace(issued_at=10., expires_at=10.1, left_rpm=4, right_rpm=4)
        with self.assertRaisesRegex(RuntimeError, "expired"):
            executor.guard(intent, pair_start=True)


if __name__ == "__main__":
    unittest.main()
