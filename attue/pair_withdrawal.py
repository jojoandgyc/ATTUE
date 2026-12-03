"""Recover a provably withdrawn second-side write on the existing motor owner."""
import math

from car_control_modular.motor_rtu import RtuProtocolError, _check_crc, dual_wheel_status_is_zero
from car_control_modular.mssd_motor import MotionWriteCancelled, PivotPairTimeMismatch


# Only normal decisions emitted by the ATTUE guard can mark a withdrawal.
# A transport exception, unidentified interlock or device fault stays terminal.
_DECISION_WITHDRAWALS = frozenset({
    "edge_metric_unavailable", "identity_unconfirmed", "loss_search_ended",
    "loss_search_timeout", "loss_detector_stale", "target_stale",
    "owner_or_camera_changed", "camera_rebinding", "camera_rebound_requires_new_gesture",
    "gesture_paused", "gesture_waiting", "gesture_identity_unconfirmed", "requested",
    "front_ir", "side_ir", "ir_stale", "search_sighting_revoked_by_ir",
    "new_action_revoked_pair", "new_map_revoked_pair", "exploration_superseded",
    "localization_restarting", "wheel_history_gap", "wheel_vision_disagreement",
    "latest_depth_stale", "latest_depth_geometry_changed", "no_current_depth_evidence",
    "measured_contact", "measured_contact_alignment_unavailable", "unknown_swept_space", "outside_map",
    "new_observation_requires_route", "following_distance", "target_direction_changed",
    "execution_changed_or_transaction_expired", "execution_budget_or_sweep_revoked_pair",
    "execution_braking_budget",
    "alignment_bearing_unavailable", "alignment_bearing_stale", "alignment_bearing_superseded",
    "alignment_bearing_revoked_by_ir", "alignment_depth_stale", "alignment_geometry_unavailable",
    "alignment_centered",
})

_CLEAN_PRE_WRITE_WITHDRAWALS = frozenset({
    "execution_changed_or_transaction_expired", "execution_pair_preview_braking",
    "new_action_revoked_pair", "new_map_revoked_pair", "following_distance_view_expired",
    # These revoke motion, not the independently sampled encoder history.
    # Never include a feedback/history fault or wheel/vision disagreement here.
    "ir_stale", "edge_metric_unavailable", "localization_restarting",
})


class GuardedPairWithdrawal(PivotPairTimeMismatch):
    """Request the legacy driver to mark its pre-left guard call site.

    The existing sentinel supplies a right ACK sequence only at that call
    site and the exact fault latch only after the driver tried its rollback.
    ATTUE verifies the actual arc or straight command independently.
    """

    def __init__(self, reason, intent, route, cancelled_at, *, before_first_speed=False, detail=None):
        super().__init__()
        self.args = (reason,)
        self.reason = reason
        self.intent = intent
        self.route = route
        self.cancelled_at = cancelled_at
        self.before_first_speed = before_first_speed
        self.detail = detail


def keep_wheel_history(motor, withdrawal, diagnostics, history, now):
    """A verified pre-SPEED decision is not a fresh sample or an RTU failure."""
    if (type(withdrawal) is not GuardedPairWithdrawal or withdrawal.partial is not False
            or not withdrawal.before_first_speed or withdrawal.right_ack_sequence is not None
            or withdrawal.reason not in _CLEAN_PRE_WRITE_WITHDRAWALS
            or not isinstance(diagnostics,dict) or diagnostics.get("rx_uncertain") is not False
            or any(key not in diagnostics or diagnostics[key] is not None for key in
                   ("first_fault","motion_write_fault","parking_release_fault"))
            or diagnostics.get("stop_motion_fault",False)
            or motor.feedback_recovery_active or motor.communication_fault or not history):
        return False
    stamp,left,right,accepted=history[-1]
    return (accepted is True and all(map(math.isfinite,(stamp,left,right,now)))
            and 0<=now-stamp<=.15+1e-9)


def guarded_motion_check(executor, intent, *, pair_start=False):
    route = executor.pending
    same_intent = not intent.stop and intent.sequence == executor.sequence and route is not None
    try:
        executor.guard(intent, pair_start=pair_start)
    except MotionWriteCancelled as exc:
        if (type(exc) is MotionWriteCancelled and not exc.partial
                and not getattr(exc, "feedback_refresh_required", False)
                and exc.reason in _DECISION_WITHDRAWALS | _CLEAN_PRE_WRITE_WITHDRAWALS and same_intent):
            # The pinned driver calls pre_write_check, pre_pair_check, RIGHT,
            # then pre_write_check before LEFT. The per-intent marker is set
            # only after pre_pair_check passes, not by a generic exception.
            before_first = pair_start or getattr(executor,"_pair_guard_passed",None) is False
            raise GuardedPairWithdrawal(exc.reason, intent, route, executor.clock(),
                      before_first_speed=before_first, detail=getattr(exc,"decision_detail",None)) from exc
        raise
    if pair_start and same_intent:
        executor._pair_guard_passed = True


def _fault_is_ours(motor, guard, fault):
    backend = motor.backend
    return (guard.rx_uncertain is False and guard.fault_reason is None
            and backend.motion_write_fault == fault and backend.parking_release_fault is None
            and not motor.feedback_recovery_active and not motor.communication_fault
            and motor._stop_fault is None)


def _wire_row(guard, row, sequence, request, reply_length, oldest, now):
    """Validate the exact transaction and return its actual completion stamp."""
    try:
        tx, rx = bytes.fromhex(row["tx_hex"]), bytes.fromhex(row["rx_hex"])
        start = row["started"]
        elapsed = row["elapsed_ms"] / 1000.
        done = start + elapsed
        if (row["seq"] != sequence or row["stage"] != "complete" or row.get("error")
                or row["rx_uncertain"] is not False or row.get("timeout_restore_error")
                or row["tx_length"] != len(tx) or row["tx_written"] != len(tx)
                or row["rx_length"] != reply_length or row["expected_rx_length"] != reply_length
                or tx[:-2] != request or not math.isfinite(elapsed) or elapsed <= 0
                or not oldest <= start < done <= now):
            return None
        _check_crc(tx)
        guard._validate(tx, rx, reply_length)
    except (KeyError, TypeError, ValueError, IndexError, RtuProtocolError):
        return None
    return start, done, rx


def _rollback_proof(motor, withdrawal, now):
    guard = motor.backend._rtu_guard
    seq, fault = withdrawal.right_ack_sequence, withdrawal.rollback_fault
    intent = withdrawal.intent
    expected_fault = f"CONTINUOUS:{type(withdrawal).__name__}:{withdrawal.reason}"
    if (guard is None or type(seq) is not int or seq <= 0 or fault != expected_fault
            or not intent.issued_at <= withdrawal.cancelled_at <= now
            or not _fault_is_ours(motor, guard, fault)):
        return None
    rows = motor._wire_records(seq - 1)
    if len(rows) != 5:
        return None

    slave = motor.config.slave_id
    raw = intent.right_rpm * motor.config.forward_target_sign * motor.config.right_sign
    requests = (
        bytes((slave, 0x10, 0, 0x41, 0, 2, 4)) + int(raw).to_bytes(4, "big", signed=True),
        bytes((slave, 0x10, 0, 0x41, 0, 2, 4, 0, 0, 0, 0)),
        bytes((slave, 0x10, 0, 0x45, 0, 2, 4, 0, 0, 0, 0)),
        bytes((slave, 0x06, 0, 0x40, 0, 1)),
        bytes((slave, 0x06, 0, 0x44, 0, 1)),
    )
    done = intent.issued_at
    for offset, (row, request) in enumerate(zip(rows, requests)):
        wire = _wire_row(guard, row, seq + offset, request, 8, done, now)
        if wire is None:
            return None
        start, done, _ = wire
        if (offset == 0 and done > withdrawal.cancelled_at
                or offset == 1 and start < withdrawal.cancelled_at):
            return None
    return guard, slave, done


def _feedback_sample(motor, words, since, completed_at):
    """Pass the guarded dual-wheel snapshot through the usual STOP monitor."""
    def signed_speed(offset, sign):
        raw = (words[offset] << 16) | words[offset + 1]
        signed = raw - (1 << 32) if raw & (1 << 31) else raw
        return float(signed * sign * motor.config.forward_target_sign)

    return motor._check_stop_feedback(dict(timestamp=completed_at,
        left_rpm=signed_speed(11, motor.config.left_sign),
        right_rpm=signed_speed(1, motor.config.right_sign)), since)


def recover_guarded_partial(executor, withdrawal, sensors, stop, log, clock):
    """Keep the fault latched through the original rollback and standstill check."""
    if type(withdrawal) is not GuardedPairWithdrawal or withdrawal.partial is not True:
        return False
    motor = executor.motor
    proof = _rollback_proof(motor, withdrawal, clock())
    if proof is None:
        return False

    guard, slave, stopped_at = proof
    right_seq = withdrawal.right_ack_sequence
    fault = withdrawal.rollback_fault
    sequence = right_seq + 4
    log.emit("attue_guarded_partial_recovery", phase="rollback_acknowledged",
        cap=withdrawal.intent.capture_id, sequence=withdrawal.intent.sequence,
        reason=withdrawal.reason, right_speed_ack=right_seq,
        stop_acks=[sequence - 1, sequence], stopped_at=stopped_at)
    motor._stopped = True
    motor._last_stop_write_at = stopped_at
    motor._last_stop_reason = "attue_guarded_partial_recovery"
    motor._last_status = {}
    motor._monitor().observe_command(0, 0, True, stopped_at)

    # Use the same five-second ceiling as terminal STOP. Status responses
    # are fenced by a different reply length on the same guarded RTU link.
    last, deadline = stopped_at, stopped_at + 5.
    zero_samples = []
    verified_motion_samples = []
    register, count = 8, 20
    while not stop.is_set() and clock() < deadline:
        if not _fault_is_ours(motor, guard, fault):
            raise RuntimeError("motor fault changed during guarded partial recovery") from withdrawal
        words = guard.read_stop_verification(slave, register, count, deadline - clock())
        rows = motor._wire_records(sequence)
        request = bytes((slave, 3, 0, register, 0, count))
        wire = _wire_row(guard, rows[0], sequence + 1, request, 5 + 2*count, last, clock()) if len(rows) == 1 else None
        if wire is None or wire[1] >= deadline or (
                wire[2][3:-2] != b"".join(word.to_bytes(2, "big") for word in words)):
            raise RuntimeError("guarded partial recovery lost fresh stop verification") from withdrawal
        _, last, _ = wire
        sequence += 1
        if count == 20:
            zero = dual_wheel_status_is_zero(words)
            motor.set_gesture_paused(sensors.hub.gesture_paused())
            sample = _feedback_sample(motor, words, sequence - 1, last)
            verified_motion_samples.append(sample)
            if not zero:
                zero_samples.clear()
            else:
                # The terminal standstill logic already requires consecutive
                # observations. A long status gap cannot carry an old zero.
                if zero_samples and last - zero_samples[-1][1]["timestamp"] > .30:
                    zero_samples.clear()
                zero_samples.append((sequence, sample))
            log.emit("attue_guarded_partial_stop_feedback", sampled_at=last,
                left_rpm=sample["left_rpm"], right_rpm=sample["right_rpm"],
                wire_sequence=sequence, consecutive_zero=len(zero_samples))
            if len(zero_samples) == 2:
                if stop.is_set():
                    return True
                if not _fault_is_ours(motor, guard, fault):
                    raise RuntimeError("motor fault changed after guarded partial recovery") from withdrawal
                verified_at = clock()
                # The axle contact map still needs the genuine coast readings
                # between rollback and standstill. They are not admissible
                # action feedback and are published only after the full proof.
                publish=getattr(sensors.hub,'verified_rollback_history',None)
                if callable(publish):
                    publish(tuple(verified_motion_samples[:-2]))
                executor.confirm_partial_stop(withdrawal.route, withdrawal.cancelled_at,
                    verified_at, feedback=tuple(sample for _, sample in zero_samples))
                backend = motor.backend
                backend._invalidate_speed_evidence()
                backend.stop_write_generation += 1
                backend.motion_armed = backend.normal_zero_hold = False
                backend.motion_write_fault = None
                log.emit("attue_guarded_partial_recovery", phase="standstill_verified",
                    sequence=withdrawal.intent.sequence, verified_at=verified_at,
                    zero_status_sequences=[seq for seq, _ in zero_samples],
                    retained_coast_samples=len(verified_motion_samples)-2 if callable(publish) else 0,
                    status_fence_sequence=sequence - 1)
                return True
            register, count = 0, 3
            stop.wait(.05)
        else:
            register, count = 8, 20

    if stop.is_set():
        # The outer shutdown still verifies a separate terminal STOP. Leave
        # the fault latched and never grant fresh-route authority here.
        return True
    raise RuntimeError("guarded partial STOP acknowledged; two fresh zero samples unconfirmed") from withdrawal
