"""Replay exact RTU rollback bytes, then simulate the new read-only verification."""
from collections import deque
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from attue.live_board import LEGACY, clocked_loop

sys.path.insert(0, str(LEGACY))
from car_control_modular.motor_rtu import MotorRtuGuard, _crc
from car_control_modular.mssd_motor import MotionWriteCancelled, MssdMotorBackend, MssdMotorConfig
from continuous_follow.hardware import BoardMotor, MotorFeedbackRecovering
from continuous_follow.types import MotionIntent

from attue.pair_withdrawal import GuardedPairWithdrawal, guarded_motion_check, recover_guarded_partial


RUN = Path(os.environ.get("ATTUE_200515_RUN",
                         "/home/topeet/Desktop/ATTUE/runs/run_20261123_200515_c4be03d6"))


@lru_cache(maxsize=1)
def recording():
    events = list(map(json.loads, (RUN/"events.jsonl").read_text().splitlines()))
    tick = next(e for e in events if e["event"] == "attue_tick" and e["sequence"] == 748)
    withdrawn = next(e for e in events if e["event"] == "attue_pair_withdrawn"
                     and e["reason"] == "edge_metric_unavailable" and e["partial"])
    finished = next(e for e in events if e["event"] == "attue_execution_finished"
                    and e["reason"] == withdrawn["reason"] and e["cap"] == tick["cap"])
    rows = [e for e in withdrawn["motor_diagnostics"]["recent_wire"] if 1096 <= e["seq"] <= 1100]
    state = [(e["sampled_at"], e["left_rpm"], e["right_rpm"])
             for e in events if e["event"] == "attue_stop_feedback" and e["emitted_at"] > withdrawn["emitted_at"]]
    depth = next(e for e in events if e["event"] == "range" and e["range"]["capture_id"] == 1155)
    return tick, finished, rows, state, depth


def packet(body):
    return body + _crc(body).to_bytes(2, "little")


class Clock:
    def __init__(self, now):
        self.now = now
        self.stopped = False

    def __call__(self):
        return self.now

    def wait(self, seconds):
        self.now += seconds

    def is_set(self):
        return self.stopped


class Wire:
    """Mock RTU boundary. Replay only the exact recorded writes from CAP1148."""

    _validate = staticmethod(MotorRtuGuard._validate)

    def __init__(self, clock, records, feedback):
        self.clock = clock
        self.tape = deque(dict(row) for row in records)
        self.feedback = deque(feedback)
        self.recent_wire = deque(maxlen=24)
        self.recent = deque()
        self.last_transaction = None
        self.last_recovery = None
        self.rx_uncertain, self.fault_reason = False, None
        self.operations = []
        self.timeout_on = None
        self.corrupt_on = None
        self.stale_status = False
        self.hardware_status_fault = False

    def can_recover_speed_write_timeout(self, after_sequence):
        return False

    def _row(self, tx, rx, start, done, seq):
        return dict(seq=seq, tx_hex=tx.hex(), rx_hex=rx.hex(), started=start,
                    elapsed_ms=(done-start)*1000, tx_written=len(tx), tx_length=len(tx),
                    expected_rx_length=len(rx), rx_length=len(rx), stage="complete",
                    rx_uncertain=self.rx_uncertain)

    def _remember(self, row):
        self.recent_wire.append(row)
        self.last_transaction = row

    def write(self, key, body):
        self.operations.append(key)
        if self.tape and bytes.fromhex(self.tape[0]["tx_hex"])[:-2] == body:
            row = self.tape.popleft()
            self.clock.now = row["started"] + row["elapsed_ms"]/1000
        else:
            start = self.clock.now
            seq = self.last_transaction["seq"] + 1 if self.last_transaction else 1096
            self.clock.wait(.010)
            row = self._row(packet(body), packet(body[:6]), start, self.clock.now, seq)
        if key == self.timeout_on:
            self.rx_uncertain, self.fault_reason = True, "timed out"
            row.update(stage="read", rx_uncertain=True, rx_hex="", rx_length=0, error="timed out")
            self._remember(row)
            raise TimeoutError("no acknowledgement")
        if key == self.corrupt_on:
            row["rx_hex"] = row["rx_hex"][:-2]+"00"
        row["rx_uncertain"] = self.rx_uncertain
        self._remember(row)

    def read_stop_verification(self, slave, register, count, budget_sec):
        self.operations.append(("verify", register, count))
        seq = self.last_transaction["seq"] + 1
        words = [0]*count
        start = self.clock.now
        done = min(start+.010, start+budget_sec)
        if count == 20:
            scheduled, left, right = self.feedback.popleft() if self.feedback else (None, 1., 0.)
            if scheduled is not None:
                done = scheduled
            if self.stale_status:
                start = 0.
            if self.hardware_status_fault:
                words[3] = 1
            for value, offset in ((int(-right), 1), (int(left), 11)):
                words[offset:offset+2] = ((value >> 16) & 0xffff, value & 0xffff)
        self.clock.now = done
        body = bytes((slave, 3, 0, register, 0, count))
        payload = bytes((slave, 3, 2*count))+b"".join(w.to_bytes(2, "big") for w in words)
        self._remember(self._row(packet(body), packet(payload), start, done, seq))
        return words


class Driver:
    def __init__(self, wire):
        self.wire = wire

    def _speed(self, side, value):
        register = 0x41 if side == "right" else 0x45
        self.wire.write(("speed", side, value),
                        bytes((1, 16, 0, register, 0, 2, 4))+value.to_bytes(4, "big", signed=True))

    def set_right_speed(self, value):
        self._speed("right", value)

    def set_left_speed(self, value):
        self._speed("left", value)

    def stop(self, side, mode):
        register = 0x40 if side == "right" else 0x44
        self.wire.write(("stop", side, mode), bytes((1, 6, 0, register, 0, mode)))


class Trace:
    def __init__(self):
        self.rows = []

    def emit(self, name, **data):
        self.rows.append((name, data))


def fixture(*, reason="edge_metric_unavailable", mark=True, phase="left", recorded=False, feedback=None):
    if recorded:
        tick, finished, rows, measured, _ = recording()
    else:
        tick = dict(cap=1148, sequence=748, t=3., left_rpm=24, right_rpm=7)
        finished, rows, measured = dict(t=3.011), [], [(None, 0., 0.), (None, 0., 0.)]
    clock = Clock(tick["t"])
    trace = Trace()
    wire = Wire(clock, rows, measured if feedback is None else feedback)
    config = MssdMotorConfig(port="offline", slave_id=1, baudrate=115200, timeout=.15,
        lib_dir="offline", max_target=300, percent_limit=100, left_sign=-1, right_sign=1,
        forward_target_sign=-1, m1_is_left_wheel=True, exit_parking_mode_on_arm=False,
        stop_mode="emergency", stop_zero_delay_sec=0., startup_parking_enabled=False)
    logger = logging.getLogger("attue-test-known-partial-recovery")
    logger.disabled = True
    backend = MssdMotorBackend(config, logger=logger)
    backend.driver = Driver(wire)
    backend._rtu_guard = wire
    backend.motion_armed = True
    motor = BoardMotor.__new__(BoardMotor)
    motor.config, motor.backend, motor._stopped = config, backend, False
    motor._gesture_paused, motor._stop_fault, motor._last_status = False, None, {}
    motor._last_stop_write_at, motor._last_write_receipt = None, None
    motor._feedback_recovery_active, motor._write_recovery_active = False, False
    motor._monitor().observe_command(24, 7, False, clock())
    route = SimpleNamespace(plan=SimpleNamespace(cap=tick["cap"], epoch=(1, 2)))
    state = SimpleNamespace(error=None, invalidations=[])
    state.invalidate_wheels = state.invalidations.append
    exe = SimpleNamespace(motor=motor, state=state, clock=clock, pending=route,
        sequence=tick["sequence"], intent_type=MotionIntent, history=[],
        last_pair=(24, 7), last_write=clock(), not_before=clock(), feedback=lambda:None)
    sensors = SimpleNamespace(done=SimpleNamespace(is_set=lambda:False),
                              hub=SimpleNamespace(gesture_paused=lambda:False))
    confirmations = []
    def confirmed(source, when, verified, *, feedback):
        # The backend remains unable to arm at the instant the source barrier is set.
        assert backend.motion_write_fault is not None
        confirmations.append((source, when, verified, feedback))
        exe.not_before = verified
        exe.pending = None
    exe.confirm_partial_stop = confirmed

    def check(intent, *, pair_start=False):
        if reason is not None and (phase == "left" and wire.operations or phase == "first"):
            clock.now = max(finished["t"], clock.now)
            raise MotionWriteCancelled(reason)
    exe.guard = check
    if mark:
        motor.motion_guard = lambda intent:guarded_motion_check(exe,intent)
        motor.motion_pair_guard = lambda intent:guarded_motion_check(exe,intent,pair_start=True)
    else:
        motor.motion_guard = exe.guard
        motor.motion_pair_guard = lambda intent:exe.guard(intent,pair_start=True)

    def tick_once():
        if exe.pending is None:
            clock.stopped = True
            return
        intent = MotionIntent(exe.sequence,"FOLLOW",1,tick["left_rpm"],tick["right_rpm"],
                              tick["t"],tick["t"]+.30,"arc_right",capture_id=tick["cap"])
        return motor.write(intent)
    exe.tick = tick_once
    return SimpleNamespace(clock=clock, exe=exe, sensors=sensors, motor=motor, trace=trace,
                           confirmations=confirmations, wire=wire)


def writer(case):
    with patch("time.monotonic",case.clock):
        clocked_loop(case.exe,case.sensors,case.clock,
                     SimpleNamespace(cancel=MotionWriteCancelled,feedback=MotorFeedbackRecovering),
                     case.trace,duration=6.,clock=case.clock)


class GuardedRecoveryTest(unittest.TestCase):
    def test_archived_cap1148_right_ack_rollback_and_physical_zero_sequence(self):
        if not (RUN/"events.jsonl").is_file():
            self.skipTest("20:05 archive fixture is unavailable")
        tick, finished, rows, measured, depth = recording()
        self.assertEqual((tick["cap"],tick["sequence"],tick["left_rpm"],tick["right_rpm"]),(1148,748,24,7))
        self.assertEqual([r["seq"] for r in rows],[1096,1097,1098,1099,1100])
        self.assertEqual((depth["range"]["capture_id"],depth["range"]["longitudinal_qualified"]),(1155,True))
        self.assertAlmostEqual(depth["range"]["distance_m"],1.521)

        baseline = fixture(recorded=True,mark=False)
        with self.assertRaisesRegex(MotionWriteCancelled,"edge_metric_unavailable"):
            writer(baseline)
        self.assertIsNotNone(baseline.motor.backend.motion_write_fault)
        self.assertEqual(len(baseline.wire.operations),5)

        candidate = fixture(recorded=True)
        writer(candidate)
        self.assertFalse(candidate.wire.tape)
        self.assertEqual(candidate.wire.operations[:5],baseline.wire.operations)
        self.assertEqual(candidate.wire.operations[:5],[('speed','right',-7),('speed','right',0),
            ('speed','left',0),('stop','right',1),('stop','left',1)])
        self.assertEqual(candidate.wire.operations[5:8],[('verify',8,20),('verify',0,3),('verify',8,20)])
        _, cancelled, verified, accepted = candidate.confirmations[0]
        self.assertEqual(cancelled,finished["t"])
        self.assertEqual([s["timestamp"] for s in accepted],[s[0] for s in measured[-2:]])
        self.assertGreater(verified,depth["emitted_at"])
        self.assertEqual(candidate.exe.not_before,verified)
        self.assertIsNone(candidate.motor.backend.motion_write_fault)

    def test_real_executor_rearms_only_after_a_new_current_route(self):
        from attue.live_control import Executor
        from continuous_follow.navigation_runtime import WheelModel
        from test_pair_braking_preview import route_for

        case = fixture()
        clock, motor = case.clock, case.motor
        old = route_for(clock(),cap=1148,epoch=(1,2),ready=clock())
        case.exe.pending = old
        state = SimpleNamespace(route=old,epoch=(1,2),hazard=None,feedback_rows=[])
        def read(now):
            if state.route.plan.epoch != state.epoch:
                return None,"localization_restarting"
            return state.route,state.hazard
        state.read = read
        state.feedback = state.feedback_rows.append
        model = WheelModel(.816814,.5225,.5424,300)
        cfg = SimpleNamespace(max_rpm=300,acceleration_rpm_s=100,deceleration_rpm_s=60)
        executor = Executor(motor,model,cfg,state,case.trace,clock,MotionIntent,None,clock=clock)
        executor.sequence = case.exe.sequence
        executor.cancel_error = MotionWriteCancelled
        with patch("time.monotonic",clock):
            with self.assertRaises(GuardedPairWithdrawal) as exc:
                case.exe.tick()
            self.assertTrue(recover_guarded_partial(executor,exc.exception,case.sensors,clock,case.trace,clock))
            barrier = executor.not_before
            self.assertEqual(barrier,clock())
            self.assertEqual(executor.last_pair,(0,0))
            self.assertEqual(len(state.feedback_rows),2)
            self.assertFalse(motor.backend.motion_armed)

            motor.motion_guard = lambda intent:guarded_motion_check(executor,intent)
            motor.motion_pair_guard = lambda intent:guarded_motion_check(executor,intent,pair_start=True)
            wire_cut = len(case.wire.operations)
            clock.wait(.01)
            executor.tick()
            self.assertIsNone(executor.execution)
            state.route = route_for(clock(),cap=1150,epoch=(1,3),ready=clock())
            executor.tick()
            self.assertIsNone(executor.execution)
            state.epoch = (1,3)
            state.route = route_for(clock(),cap=1151,epoch=state.epoch,ready=clock())
            state.hazard = "gesture_paused"
            executor.tick()
            self.assertIsNone(executor.execution)
            self.assertEqual(case.wire.operations[wire_cut:],[])

            state.hazard = None
            clock.wait(.05)
            state.route = route_for(clock(),cap=1152,epoch=state.epoch,ready=clock())
            self.assertGreater(state.route.plan.map_stamp,barrier)
            executor.tick()
            self.assertIs(executor.execution.route,state.route)
            self.assertEqual([op[:2] for op in case.wire.operations[wire_cut:]],
                             [("speed","right"),("speed","left")])
            self.assertTrue(all(op[2] for op in case.wire.operations[wire_cut:]))

    def test_known_guard_categories_verify_stop_without_issuing_nonzero_left(self):
        for reason in ("loss_search_ended","identity_unconfirmed","gesture_paused","front_ir","side_ir",
                       "new_map_revoked_pair","measured_contact","wheel_history_gap",
                       "wheel_vision_disagreement","execution_braking_budget"):
            with self.subTest(reason=reason):
                case = fixture(reason=reason)
                case.sensors.hub.gesture_paused = lambda:reason == "gesture_paused"
                writer(case)
                self.assertEqual(len(case.confirmations),1)
                self.assertIsNone(case.motor.backend.motion_write_fault)
                self.assertNotIn(('speed','left',24),case.wire.operations)
                self.assertEqual(case.motor._gesture_paused,reason == "gesture_paused")

    def test_pre_right_original_or_unknown_guard_cannot_enter_partial_recovery(self):
        initial = fixture(phase="first")
        with patch("time.monotonic",initial.clock), self.assertRaises(GuardedPairWithdrawal) as found:
            initial.exe.tick()
        self.assertFalse(found.exception.partial)
        self.assertIsNone(found.exception.right_ack_sequence)
        self.assertEqual(initial.wire.operations,[])

        unknown = fixture(reason="perception_worker_exhausted")
        with self.assertRaisesRegex(MotionWriteCancelled,"perception_worker_exhausted"):
            writer(unknown)
        self.assertIsNotNone(unknown.motor.backend.motion_write_fault)
        self.assertEqual(unknown.confirmations,[])

    def test_unknown_right_or_attempted_left_wire_failures_stay_terminal(self):
        for side, value in (("right",-7),("left",24)):
            with self.subTest(side=side):
                case = fixture(reason=None)
                case.wire.timeout_on = ("speed",side,value)
                with self.assertRaises(TimeoutError):
                    writer(case)
                self.assertIn(("speed",side,value),case.wire.operations)
                self.assertNotIn(("verify",8,20),case.wire.operations)
                self.assertTrue(case.wire.rx_uncertain)
                self.assertIsNotNone(case.motor.backend.motion_write_fault)

    def test_bad_rollback_does_not_read_status_or_release_fault(self):
        for defect in ("timeout","bad_crc"):
            with self.subTest(defect=defect):
                case = fixture()
                if defect == "timeout":
                    case.wire.timeout_on = ("stop","right",1)
                else:
                    case.wire.corrupt_on = ("stop","left",1)
                with self.assertRaises(GuardedPairWithdrawal):
                    writer(case)
                self.assertIn(("stop","left",1),case.wire.operations)
                self.assertNotIn(("verify",8,20),case.wire.operations)
                self.assertEqual(case.confirmations,[])
                self.assertIsNotNone(case.motor.backend.motion_write_fault)

    def test_missing_or_stale_post_stop_status_must_not_release_latch(self):
        for stale in (False, True):
            with self.subTest(stale=stale):
                case = fixture(feedback=[])
                case.wire.stale_status = stale
                with self.assertRaisesRegex(RuntimeError,"(lost fresh|unconfirmed)"):
                    writer(case)
                self.assertTrue(case.motor._stopped)
                self.assertIsNotNone(case.motor.backend.motion_write_fault)
                self.assertEqual(case.confirmations,[])

    def test_hardware_fault_in_zero_status_must_not_rearm(self):
        case = fixture()
        case.wire.hardware_status_fault = True
        with self.assertRaisesRegex(RuntimeError,"hardware fault"):
            writer(case)
        self.assertIsNotNone(case.motor.backend.motion_write_fault)
        self.assertFalse(case.motor.backend.motion_armed)
        self.assertEqual(case.confirmations,[])

    def test_nonzero_snapshot_restart_verification_and_terminal_request_does_not_rearm(self):
        case = fixture(feedback=[(None,0.,0.),(None,1.,0.),(None,0.,0.),(None,0.,0.)])
        writer(case)
        samples = [e["consecutive_zero"] for kind,e in case.trace.rows if kind=="attue_guarded_partial_stop_feedback"]
        self.assertEqual(samples,[1,0,1,2])
        cancelled = fixture()
        with patch("time.monotonic",cancelled.clock):
            with self.assertRaises(GuardedPairWithdrawal) as exc:
                cancelled.exe.tick()
            cancelled.clock.stopped = True
            self.assertTrue(recover_guarded_partial(cancelled.exe,exc.exception,cancelled.sensors,
                                                   cancelled.clock,cancelled.trace,cancelled.clock))
        self.assertEqual(cancelled.confirmations,[])
        self.assertIsNotNone(cancelled.motor.backend.motion_write_fault)


if __name__ == "__main__":
    unittest.main()
