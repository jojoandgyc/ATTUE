"""The 19:54 run lost a 25-byte left status after receiving 01 03 14."""
from configparser import ConfigParser
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from attue.live_board import LEGACY

sys.path.insert(0, str(LEGACY))
sys.path.insert(0, str(LEGACY / "tests" / "motor"))
from test_motor_rtu import frame, setup, READ_DATA, READ_LEFT, RIGHT_STOP, LEFT_STOP
from test_motor_rtu_read_recovery import FENCE, snapshot
from continuous_follow.hardware import MotorFeedbackRecovering
from car_control_modular.motor_rtu import RtuLinkUncertain, RtuProtocolError
from car_control_modular.mssd_motor import MotionWriteCancelled
from attue.electronic_parking import ParkingBoardMotor


def board(guard):
    parser = ConfigParser()
    parser.read_dict({"continuous_follow": {"gesture_enabled": "true",
                                            "motor_feedback_recovery_window_sec": "1"}})
    motor = ParkingBoardMotor(parser, None, lambda: False, None)
    driver = SimpleNamespace(read_motor_status=lambda side: guard.transact(READ_LEFT, 25))
    motor.backend._rtu_guard = guard
    with patch.object(motor.backend, "ensure_driver", return_value=driver):
        motor.open()
    return motor, driver


@pytest.mark.parametrize("tail_at", ["buffered", "with_stop", "lost"])
def test_recorded_prefix_reaches_dual_stop_fence_and_fresh_snapshot(tail_at):
    prefix = READ_DATA[:3]
    guard, wire, clock = setup(READ_DATA if tail_at == "buffered" else prefix,
        (READ_DATA[3:] if tail_at == "with_stop" else b"")+RIGHT_STOP,
        LEFT_STOP, FENCE, RIGHT_STOP, LEFT_STOP, snapshot())
    motor, driver = board(guard)
    assert motor._feedback_recovery_window_sec > 0
    # Replay the expensive TX and the two reads seen at seq 503. The board
    # reached the deadline after the byte count and before requesting payload.
    original_read, original_write = wire.read, wire.write
    delays = iter((.012930, .044310))

    def read(count):
        wire.read_delay = next(delays, 0.)
        return original_read(count)

    def write(request):
        wire.write_delay = .102677 if not wire.writes else 0.
        return original_write(request)

    wire.read, wire.write = read, write
    with patch.object(motor.backend, "ensure_driver", return_value=driver):
        with pytest.raises(MotorFeedbackRecovering):
            motor.feedback()
        report = motor.feedback_recovery_diagnostics
        assert motor.feedback_recovery_active and guard.rx_uncertain
        with pytest.raises(MotionWriteCancelled, match="motor_feedback_recovering"):
            motor.write(SimpleNamespace(reason="follow", stop=False))
        assert report["failed_transaction"]["rx_hex"] == "010314"
        assert report["stop_acknowledged"] == [] and not report["fence_completed"]
        assert report["uncredited_stop_responses"] == ["right", "left"]
        assert report["status_fragment"]["disposition"] == (
            "stop_pattern_before_fence" if tail_at == "lost" else "validated_tail_discarded")
        for acknowledgments in ([], ["right"], ["right", "left"]):
            clock.sleep(.05)
            with pytest.raises(MotorFeedbackRecovering):
                motor.feedback()
            report = motor.feedback_recovery_diagnostics
            assert guard.rx_uncertain and report["fence_completed"]
            assert report["stop_acknowledged"] == acknowledgments
        clock.sleep(.05)
        feedback = motor.feedback()
    assert feedback["recovery"]["outcome"] == "recovered"
    assert feedback["recovery"]["error_codes"] == {"right": 0, "left": 0}
    assert {abs(feedback["right_rpm"]), abs(feedback["left_rpm"])} == {7, 21}
    assert not motor.feedback_recovery_active and not guard.rx_uncertain
    assert wire.writes == [READ_LEFT, RIGHT_STOP, LEFT_STOP, frame("01 03 00 00 00 03"),
                           RIGHT_STOP, LEFT_STOP, frame("01 03 00 08 00 14")]


@pytest.mark.parametrize("prefix", [b"\x01", b"\x01\x03", b"\x02\x03\x14", b"\x01\x03\x12",
                                    b"\x01\x03\x14"+bytes(6)+b"\x01"])
def test_unidentified_or_already_faulted_prefix_remains_ineligible(prefix):
    guard, wire, _ = setup(prefix)
    guard.recover_partial_status = True
    with pytest.raises((TimeoutError, RtuProtocolError)):
        guard.transact(READ_LEFT, 25)
    assert not guard.can_recover_status_read_timeout(1, allow_complete_late=True)
    assert guard.rx_uncertain and wire.writes == [READ_LEFT]


@pytest.mark.parametrize("fault", ["stale_crc", "stale_fault", "lost_middle", "new_fault", "missing_snapshot"])
def test_corrupt_or_missing_fence_evidence_never_unlocks_motion(fault):
    original = bytearray(READ_DATA)
    if fault == "stale_fault":
        original[10] = 3
        original = frame(original[:-2])
    if fault == "stale_crc":
        original[-1] ^= 1
    tail = original[4:] if fault == "lost_middle" else original[3:]
    fresh = b"" if fault == "missing_snapshot" else snapshot(left_error=2 if fault == "new_fault" else 0)
    guard, wire, clock = setup(READ_DATA[:3], tail+RIGHT_STOP, LEFT_STOP, FENCE,
                               RIGHT_STOP, LEFT_STOP, fresh)
    guard.recover_partial_status = True
    with pytest.raises(TimeoutError):
        guard.transact(READ_LEFT, 25)
    guard.begin_status_read_recovery(1, budget_sec=.30)
    with pytest.raises((TimeoutError, RtuProtocolError, RuntimeError)) as raised:
        for index in range(8):
            guard.step_status_read_recovery(initial_stops=index == 0)
            clock.sleep(.05)
    if fault == "missing_snapshot":
        assert isinstance(raised.value, TimeoutError)
        assert clock() >= guard.last_recovery["deadline"]
    assert guard.rx_uncertain and guard.last_recovery["outcome"] == "failed"
    assert all(packet[1] == 3 or packet in (RIGHT_STOP, LEFT_STOP) for packet in wire.writes)


def test_ordinary_driver_and_noncooperative_recovery_keep_their_previous_policy():
    guard, wire, _ = setup(READ_DATA[:3])
    with pytest.raises(TimeoutError):
        guard.transact(READ_LEFT, 25)
    assert not guard.can_recover_status_read_timeout(1, allow_complete_late=True)
    guard.recover_partial_status = True
    assert not guard.can_recover_status_read_timeout(1)
    with pytest.raises(RtuLinkUncertain):
        guard.recover_status_read_timeout(1)
    assert wire.writes == [READ_LEFT] and guard.rx_uncertain


def test_ambiguous_remaining_crc_byte_matching_stop_echo_is_never_credited():
    # If the one missing byte could be both the tail of the old frame and
    # the slave address of a STOP response, do not guess a packet boundary.
    packet = frame(bytes.fromhex("01 03 14 00 7d") + bytes(18))
    assert packet[-1:] == RIGHT_STOP[:1]
    guard, wire, _ = setup(packet[:-1], packet[-1:]+RIGHT_STOP, LEFT_STOP)
    guard.recover_partial_status = True
    with pytest.raises(TimeoutError):
        guard.transact(READ_LEFT, 25)
    guard.begin_status_read_recovery(1)
    with pytest.raises(RtuProtocolError, match="ambiguous"):
        guard.step_status_read_recovery(initial_stops=True)
    assert guard.rx_uncertain and not guard.last_recovery["fence_completed"]
    assert wire.writes == [READ_LEFT, RIGHT_STOP, LEFT_STOP]


def test_complete_stop_echo_inside_truncated_old_payload_cannot_prove_a_wheel_stopped():
    guard, wire, clock = setup(READ_DATA[:3], b"", LEFT_STOP, FENCE, b"")
    guard.recover_partial_status = True
    with pytest.raises(TimeoutError):
        guard.transact(READ_LEFT, 25)
    # Only eight old payload bytes appear after the timeout. Their value is
    # identical to the first right STOP echo. The right STOP never replies.
    wire.pending += RIGHT_STOP
    guard.begin_status_read_recovery(1, budget_sec=.24)
    guard.step_status_read_recovery(initial_stops=True)
    assert guard.last_recovery["uncredited_stop_responses"] == ["right", "left"]
    assert guard.last_recovery["stop_acknowledged"] == []
    clock.sleep(.05)
    guard.step_status_read_recovery()
    assert guard.last_recovery["fence_completed"] and guard.rx_uncertain
    assert guard.last_recovery["stop_acknowledged"] == []
    with pytest.raises(TimeoutError, match="expired"):
        for _ in range(8):
            clock.sleep(.05)
            guard.step_status_read_recovery()
    assert guard.rx_uncertain and guard.last_recovery["stop_acknowledged"] == []
    assert frame("01 03 00 08 00 14") not in wire.writes
