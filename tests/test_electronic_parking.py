"""Exercise ATTUE parking through the native motor and vendor register encoding."""
from configparser import ConfigParser
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from attue.live_board import LEGACY, clocked_loop, shutdown_motor

sys.path.insert(0, str(LEGACY))
sys.path.insert(0, str(Path("/home/topeet/lianzhan/src")))
from car_control_modular.mssd_motor import MotionWriteCancelled
from continuous_follow.types import MotionIntent
from lz30ema_rs485 import LZ30EMAClient

from attue.electronic_parking import ParkingBoardMotor


STOP = [(6, 0x40, 1), (6, 0x44, 1)]


def current(raw):
    return [(6, 0x6D, raw), (6, 0x76, raw), (3, 0x6D, 1), (3, 0x76, 1)]


class Registers(LZ30EMAClient):
    def __init__(self):
        super().__init__(None)
        self.calls = []
        self.words = {0x58: 3000, 0x5F: 120, 0x60: 120, 0x6D: 800, 0x76: 1000,
                      0x08: 47, 0x12: 86}
        self.hook = lambda call: None

    def record(self, *call):
        self.calls.append(call)
        self.hook(call)

    def read_holding_registers(self, address, count):
        self.record(3, address, count)
        return [self.words.get(address + offset, 0) for offset in range(count)]

    def write_single_register(self, address, value):
        self.record(6, address, value)
        self.words[address] = value
        return address, value

    def write_multiple_registers(self, address, values):
        self.record(16, address, tuple(values))
        for offset, value in enumerate(values):
            self.words[address + offset] = value
        return address, len(values)


class ElectronicParkingTest(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.gate = "gesture_waiting"
        self.ir = None
        self.events = []
        self.shutdown = False
        self.route = SimpleNamespace(orderly_hold=True, segments=(), mode="follow", session_id="person",
                                     epoch=(1, 1), target_session=27, valid_until=self.now + 5.)
        nav = SimpleNamespace(error=None, hub=SimpleNamespace(infrared_interlock=lambda: self.ir),
                              motion_scope=lambda now: ("person", (1, 1), self.gate),
                              routes=SimpleNamespace(latest=lambda: self.route, error=None,
                                                     execution_deadline=lambda route: route.valid_until))
        parser = ConfigParser()
        parser.read_dict({"continuous_follow": {"gesture_enabled": "true"}})
        log = SimpleNamespace(emit=lambda event, **kw: self.events.append((event, kw)))
        self.motor = ParkingBoardMotor(parser, nav, lambda: self.shutdown, log, clock=lambda: self.now)
        self.io = Registers()
        guard = SimpleNamespace(rx_uncertain=False, last_transaction=None, recent_wire=(),
                                _first_fault_transaction=None)
        with patch.object(LZ30EMAClient, "from_serial", return_value=self.io), \
                patch("car_control_modular.mssd_motor.install_motor_rtu_guard", return_value=guard), \
                patch("car_control_modular.mssd_motor.time.sleep"):
            self.motor.open()
        self.startup = self.io.calls[:]
        self.io.calls.clear()

    def write(self, reason, pair=(0, 0)):
        with patch("continuous_follow.hardware.time.monotonic", return_value=self.now):
            return self.motor.write(MotionIntent(1, "FOLLOW", 1, *pair, self.now, self.now+.3,
                                                  reason, stop=not any(pair)))

    def pause(self):
        self.gate = "gesture_paused"
        self.motor.set_gesture_paused(True)
        return self.write("gesture_paused")

    def drive(self):
        self.gate = None
        self.write("tracking", (3, 3))
        self.io.calls.clear()

    def test_startup_waits_at_zero_and_transient_or_safety_holds_never_enter_5a(self):
        self.assertIn(current(0), [self.startup[i:i+4] for i in range(len(self.startup)-3)])
        self.assertFalse(any(c[0] == 6 and c[1] in (0x6D, 0x76) and c[2] for c in self.startup))
        for reason in ("gesture_waiting", "wheel_transition", "wheel_history_gap", "route_expired",
                       "route_complete", "front_ir", "measured_contact", "attue_pair_withdrawn",
                       "following_distance_braking", "gesture_paused", "following_distance", "shutdown"):
            self.now += .21
            self.write(reason)
        self.assertEqual(self.io.calls, STOP*12)
        self.now += .21
        self.pause()
        self.now += .21
        self.gate = None
        self.write("following_distance")
        self.assertEqual(self.io.calls, STOP*14)

    def test_gesture_stops_first_sets_5a_reaffirms_stop_then_releases_once_without_motion(self):
        self.drive()
        self.assertTrue(self.pause()["acknowledged"])
        self.assertEqual(self.io.calls, STOP + [(3, 0x58, 1)] + current(500) + STOP)
        self.io.calls.clear()
        self.now += .499
        self.write("gesture_paused")
        self.motor.service_parking()
        self.assertEqual(self.io.calls, STOP)
        self.now += .001
        self.motor.service_parking()
        self.assertEqual(self.io.calls, STOP + current(0))
        for reason in ("route_expired", "gesture_paused", "gesture_paused"):
            self.now += .21
            self.write(reason)
            self.motor.service_parking()
        self.assertEqual(self.io.calls, STOP + current(0) + 3*STOP)

    def test_fresh_arrival_only_and_changing_publication_does_not_repeat_current(self):
        self.drive()
        for name, value in (("valid_until", self.now), ("orderly_hold", False), ("mode", "search"),
                            ("epoch", (9, 1)), ("session_id", "other")):
            with self.subTest(name=name):
                previous = getattr(self.route, name)
                setattr(self.route, name, value)
                self.write("following_distance")
                self.assertEqual(self.io.calls, STOP)
                self.io.calls.clear()
                self.now += .21
                setattr(self.route, name, previous)
        self.write("following_distance")
        self.assertEqual(self.io.calls, STOP + [(3, 0x58, 1)] + current(500) + STOP)
        self.io.calls.clear()
        self.route = SimpleNamespace(**vars(self.route))
        self.motor.service_parking()
        self.assertEqual(self.io.calls, [])
        self.route.target_session = 28
        self.motor.service_parking()
        self.assertEqual(self.io.calls, STOP + current(0))

    def test_resume_verifies_zero_before_guard_or_speed_and_new_park_requires_acked_motion(self):
        self.drive()
        self.pause()
        self.gate = None
        self.io.calls.clear()
        def guard(intent):
            self.assertEqual(self.io.calls, current(0))
            raise MotionWriteCancelled("expired_after_current_clear", partial=False)
        self.motor.motion_guard = guard
        with self.assertRaises(MotionWriteCancelled):
            self.write("track", (3, 3))
        self.now += .21
        self.pause()
        self.assertEqual(self.io.calls, current(0) + STOP)
        self.motor.motion_guard = None
        self.gate = None
        self.write("track", (3, 3))
        self.io.calls.clear()
        self.pause()
        self.assertEqual(self.io.calls, STOP + current(500) + STOP)

    def test_parallel_ir_or_shutdown_vetoes_positive_current(self):
        self.drive()
        self.ir = "front_ir"
        self.pause()
        self.assertEqual(self.io.calls, STOP)
        self.now += .21
        self.ir = None
        self.io.hook = lambda call: setattr(self, "shutdown", True) if call == (3, 0x58, 1) else None
        self.pause()
        self.assertEqual(self.io.calls, STOP*2 + [(3, 0x58, 1)])

    def test_current_limit_below_5a_keeps_immediate_stop(self):
        self.drive()
        self.io.words[0x58] = 490
        self.pause()
        self.assertEqual(self.io.calls, STOP + [(3, 0x58, 1)])
        self.assertEqual(self.events[-1][1]["reason"], "insufficient_current_limit")

    def test_revocation_during_5a_readback_and_shutdown_both_stop_before_release(self):
        self.drive()
        self.io.hook = lambda call: setattr(self, "ir", "front_ir") if call == (3, 0x76, 1) else None
        self.pause()
        self.assertEqual(self.io.calls, STOP + [(3, 0x58, 1)] + current(500) + STOP*2 + current(0))
        self.ir = None
        self.io.hook = lambda call: None
        self.gate = None
        self.write("track", (3, 3))
        self.pause()
        self.io.calls.clear()
        self.write("shutdown")
        self.assertEqual(self.io.calls, STOP + current(0))
        self.motor.close()
        self.assertEqual((self.io.words[0x6D], self.io.words[0x76]), (0, 0))

    def test_partial_setup_and_failed_release_latch_motion_fault_and_cleanup(self):
        self.drive()
        def fail(call):
            if call == (6, 0x76, 500):
                raise OSError("lost second write")
        self.io.hook = fail
        with self.assertRaisesRegex(OSError, "lost second write"):
            self.pause()
        self.assertEqual(self.io.calls[-6:], STOP + current(0))
        self.io.calls.clear()
        with self.assertRaisesRegex(RuntimeError, "parking release fault"):
            self.write("track", (3, 3))
        self.assertFalse(self.io.calls)

    def test_mismatched_zero_readback_cannot_write_speed(self):
        self.drive()
        self.pause()
        def corrupt(call):
            if call == (3, 0x76, 1):
                self.io.words[0x76] = 400
        self.io.hook = corrupt
        self.io.calls.clear()
        with self.assertRaisesRegex(RuntimeError, "parking current readback mismatch"):
            self.write("track", (3, 3))
        self.assertTrue(self.motor.backend.parking_release_fault)
        self.assertFalse(any(call[1] in (0x41, 0x45) for call in self.io.calls))

    def test_link_recovery_retains_exclusive_wire_ownership(self):
        self.drive()
        self.pause()
        self.motor._feedback_recovery_active = True
        self.gate = "front_ir"
        self.now += .8
        self.io.calls.clear()
        self.motor.service_parking()
        self.assertFalse(self.write("front_ir")["acknowledged"])
        self.assertEqual(self.io.calls, [])
        self.motor._feedback_recovery_active = False
        self.motor.service_parking()
        self.assertEqual(self.io.calls, STOP + current(0))

    def test_new_same_person_route_releases_current_without_an_extra_stop(self):
        self.drive()
        self.write("following_distance")
        self.io.calls.clear()
        self.route.orderly_hold = False
        self.route.segments = ("move",)
        self.motor.service_parking()
        self.write("tracking", (3, 3))
        self.assertEqual(self.io.calls[:4], current(0))
        self.assertEqual([c[1] for c in self.io.calls[4:]], [0x41, 0x45])

    def shutdown_cycle(self, timed):
        def clock():
            self.now += .0001
            return self.now
        def sleep(seconds):
            self.now += seconds
        with patch("continuous_follow.hardware.time.monotonic", side_effect=clock):
            return shutdown_motor(self.motor, MotionIntent, 12, self.motor._events, TimeoutError,
                                  duration_park=timed, clock=clock, sleep=sleep)

    def test_normal_timed_end_pulses_once_then_verifies_rest_after_clear(self):
        self.drive()
        status = self.shutdown_cycle(True)
        self.assertTrue(status["stop_acknowledged"])
        self.assertEqual(status["mechanical_stillness"], "confirmed_two_post_ack_zero_samples")
        self.assertEqual(self.io.calls[:4], STOP + [(3, 0x12, 10), (3, 8, 10)])
        self.assertEqual(self.io.calls[4:11], [(3, 0x58, 1)] + current(500) + STOP)
        self.assertEqual(self.io.calls[-8:], current(0) + [(3, 0x12, 10), (3, 8, 10)]*2)
        status_rows = [v for event, v in self.events if event == "attue_stop_feedback"]
        self.assertEqual([v["consecutive_zero"] for v in status_rows[-3:]], [0, 1, 2])
        self.assertEqual((status_rows[0]["left_phase_current_a"], status_rows[0]["right_phase_current_a"]),
                         (.86, .47))

    def test_waiting_or_external_shutdown_never_energizes_terminal_parking(self):
        self.shutdown_cycle(True)
        self.drive()
        self.shutdown_cycle(False)
        self.shutdown = True
        self.shutdown_cycle(True)
        self.assertNotIn((6, 0x6D, 500), self.io.calls)

    def test_signal_during_normal_timed_hold_clears_current_promptly(self):
        self.drive()
        def signal_after_apply(call):
            if call == (3, 0x12, 10) and self.io.words[0x76] == 500:
                self.shutdown = True
        self.io.hook = signal_after_apply
        status = self.shutdown_cycle(True)
        self.assertLess(status["elapsed_s"], .5)
        self.assertEqual(self.io.calls[-10:], STOP + current(0) + [(3, 0x12, 10), (3, 8, 10)]*2)

    def test_duration_boundary_during_ordinary_parking_releases_without_a_second_pulse(self):
        self.drive()
        self.write("following_distance")
        self.assertTrue(self.motor.parking_active)
        status = self.shutdown_cycle(True)
        self.assertTrue(status["stop_acknowledged"])
        self.assertEqual(sum(c == (6, 0x6D, 500) for c in self.io.calls), 1)
        self.assertEqual(self.io.calls[-10:], STOP + current(0) + [(3, 0x12, 10), (3, 8, 10)]*2)

    def test_signal_during_first_5a_readback_requires_two_new_post_release_zeros(self):
        self.drive()
        def signal_at_readback(call):
            if call == (3, 0x76, 1) and self.io.words[0x76] == 500:
                self.shutdown = True
        self.io.hook = signal_at_readback
        self.shutdown_cycle(True)
        self.assertEqual(self.io.calls[-8:], current(0) + [(3, 0x12, 10), (3, 8, 10)]*2)

    def test_current_hardware_fault_prevents_duration_entry(self):
        self.drive()
        self.io.words[0x15] = 2
        with self.assertRaisesRegex(RuntimeError, "hardware fault"):
            self.shutdown_cycle(True)
        self.assertEqual(self.io.calls, STOP + [(3, 0x12, 10)])

    def test_unacknowledged_initial_stop_attempts_both_wheels_and_prohibits_current_setup(self):
        self.drive()
        def fail_right_stop(call):
            if call == STOP[0]:
                raise TimeoutError("right STOP ack")
        self.io.hook = fail_right_stop
        with self.assertRaisesRegex(TimeoutError, "right STOP ack"):
            self.pause()
        self.assertEqual(self.io.calls, STOP)
        self.assertTrue(self.motor.backend.motion_write_fault)

    def test_owner_loop_services_bound_even_when_all_duplicate_writes_are_suppressed(self):
        self.drive()
        self.pause()
        self.io.calls.clear()
        def wait(seconds):
            self.now += seconds
        stop = SimpleNamespace(is_set=lambda: False, wait=wait)
        sensors = SimpleNamespace(done=stop, hub=SimpleNamespace(gesture_paused=lambda: True))
        executor = SimpleNamespace(motor=self.motor, state=SimpleNamespace(error=None),
                                   feedback=lambda: None, tick=lambda: None)
        clocked_loop(executor, sensors, stop, SimpleNamespace(cancel=RuntimeError, feedback=TimeoutError),
                     self.motor._events, duration=.56, clock=lambda: self.now)
        self.assertEqual(self.io.calls, current(0))
