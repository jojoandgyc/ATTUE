"""Delayed feedback keeps the actual paired motion only within its checked window."""
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
import math

import pytest

from attue.live_board import clocked_loop
from attue.live_control import WheelFeedbackRejected
from test_feedback_path_resume import ResumeBench


def running_pair():
    bench = ResumeBench()
    ctl = bench.executor
    ctl.last_feedback_read = (ctl.history[-1][0], .030)
    ctl._recent_reads.append(ctl.last_feedback_read)
    bench.now = 10.16
    return bench


def test_feedback_log_keeps_per_register_timing_and_slow_read_chunks():
    b = running_pair()
    ctl = b.executor
    read_trace = [dict(started_at=10.010, completed_at=10.065, wall_ms=55.,
                       thread_cpu_ms=.1, requested_bytes=25, received_bytes=25)]
    transactions = [dict(function="0x03", stage="complete", register="0x0012", seq=4,
                         expected_rx_length=25, started=10.0, elapsed_ms=65., first_rx_ms=10.,
                         tx_completed_at=10.003, deadline_at=10.15, rx_length=25,
                         read_calls=1, read_trace=read_trace, read_trace_dropped=0),
                    dict(function="0x03", stage="complete", register="0x0008", seq=5,
                         expected_rx_length=25, started=10.07, elapsed_ms=11., first_rx_ms=4.,
                         rx_length=25, read_calls=1, read_trace=read_trace)]
    ctl.motor.feedback = lambda: dict(timestamp=10.081, left_rpm=6., right_rpm=7.,
                                      transactions=transactions)
    ctl.state.feedback = lambda _row: None
    b.now = 10.10
    assert ctl.feedback() == (6.,7.)
    row = next(fields for event, fields in reversed(b.events) if event == "attue_feedback")
    left, right = row["status_reads"]
    assert left["side"] == "left" and left["register"] == "0x0012" and left["rx_length"] == 25
    assert left["tx_completed_at"] == 10.003 and left["deadline_at"] == 10.15
    assert left["read_trace"] == read_trace and left["read_trace"] is not read_trace
    assert right["side"] == "right" and "read_trace" not in right
    assert row["sampled_at"] == 10.081 and row["sample_age_at_read_end_ms"] == pytest.approx(19.)
    assert row["read_thread_cpu_ms"] >= 0.


@pytest.mark.parametrize('cause', [
    'too_late', 'slow_read', 'prior_slow_read', 'near_endpoint', 'off_course',
    'different_goal', 'restrict', 'no_knot', 'opposite', 'short_lease', 'no_ack', 'new_epoch',
])
def test_no_extra_read_without_useful_and_current_motion(cause):
    b = running_pair()
    ctl = b.executor
    stamp = ctl.history[-1][0]
    if cause == 'too_late':
        b.now = stamp + .25
    elif cause == 'slow_read':
        ctl.last_feedback_read = (stamp, .095)
        ctl._recent_reads.append(ctl.last_feedback_read)
    elif cause == 'prior_slow_read':
        ctl._recent_reads.appendleft((stamp-.1, .095))
    elif cause == 'near_endpoint':
        b.pose = (.799, 0., 0.)
    elif cause == 'off_course':
        b.pose = (.4, .35, 0.)
    elif cause == 'different_goal':
        b.planner.submit(replace(b.goal, identity=(2,2,3)), None, session_id=b.session,
                         epoch=b.epoch, pose=b.route.start)
    elif cause == 'restrict':
        b.publish(legs=(), restrict=True)
    elif cause == 'no_knot':
        b.world.pose_at = lambda stamp: None
    elif cause == 'opposite':
        ctl.history[-1] = (stamp, -5., -5., True)
    elif cause == 'short_lease':
        ctl._last_command = replace(ctl._last_command, valid_until=b.now+.16)
    elif cause == 'no_ack':
        ctl._acknowledged_route = None
    else:
        b.world.epoch = (2,2)
    assert ctl.delayed_feedback_deadline(b.now) == -math.inf
    expected = {'off_course': 'swept_clearance', 'short_lease': 'route_time_for_braking',
                'slow_read': 'round_trip_budget', 'too_late': 'sample_age',
                'different_goal': 'route_authority_withdrawn', 'new_epoch': 'scope_or_route_changed'}
    if cause in expected:
        assert ctl.delayed_feedback_rejection == expected[cause]


class SimStop:
    def __init__(self, bench):
        self.bench = bench

    def is_set(self):
        return False

    def wait(self, timeout):
        self.bench.now += timeout


@pytest.mark.parametrize('during,expected', [
    ('healthy', 'feedback_restored'), ('pause', 'stop'), ('obstacle', 'stop'), ('overrun', 'stop'),
    ('invalid', 'invalid_sample'), ('retry', 'feedback_restored'), ('late_invalid', 'invalid_sample'),
    ('faster_than_remaining_lease', 'stop'),
])
def test_delayed_real_loop_prioritizes_read_then_rechecks_without_refreshing_the_old_knot(during, expected):
    b = running_pair()
    ctl = b.executor
    initial = tuple(b.requests)
    old_sample, left, right, _ = ctl.history[-1]
    actions = []
    def read():
        actions.append('read')
        assert tuple(b.requests) == initial and ctl.last_pair == (initial[-1].left_rpm, initial[-1].right_rpm)
        b.now += .101 if during == 'overrun' else .065 if during == 'late_invalid' else .032
        if during in ('invalid', 'late_invalid') or during == 'retry' and len(actions) == 1:
            raise WheelFeedbackRejected('duplicate wheel sample')
        if during == 'pause':
            b.hazard = 'gesture_paused'
        if during == 'obstacle':
            b.publish(legs=(), restrict=True)
        speeds = (200., 200.) if during == 'faster_than_remaining_lease' else (left, right)
        ctl.history.append((b.now, *speeds, True))
        ctl.last_feedback_read = (b.now, .032)
        ctl._recent_reads.append(ctl.last_feedback_read)
    ctl.feedback = read
    ctl.motor.communication_fault = None
    ctl.motor.feedback_recovery_active = False
    ctl.motor.set_gesture_paused = lambda paused: None
    stop = SimStop(b)
    hub = SimpleNamespace(gesture_paused=lambda:bool(b.hazard))
    sensors = SimpleNamespace(done=SimpleNamespace(is_set=lambda:False), hub=hub)
    clocked_loop(ctl, sensors, stop, SimpleNamespace(feedback=KeyError, cancel=RuntimeError),
                 ctl.log, duration=.01, clock=lambda:b.now)
    event, = [r for name, r in b.events if name == 'attue_feedback_read_hold']
    attempts = 2 if during in ('invalid', 'retry') else 1
    assert actions == ['read'] * attempts
    assert event['read_attempts'] == attempts
    assert event['outcome'] == expected
    assert event['previous_sample_at'] == old_sample
    assert event['finish_by'] <= old_sample + .25
    if expected == 'feedback_restored':
        assert not any(intent.stop for intent in b.requests[len(initial):])
        assert ctl.history[-1][0] > old_sample
    else:
        assert b.requests[-1].stop


def test_elapsed_sample_never_permits_new_speed_or_second_side_of_a_partial_write():
    b = running_pair()
    ctl = b.executor
    original = b.requests[-1]
    intent = replace(original, expires_at=b.now+.3)
    ctl._pending_command = ctl._last_command
    with pytest.raises(RuntimeError) as error:
        ctl.guard(intent, pair_start=True)
    assert getattr(error.value, 'feedback_refresh_required', False)
    ctl._pair_guard_passed = True
    with pytest.raises(RuntimeError) as error:
        ctl.guard(intent)
    assert not getattr(error.value, 'feedback_refresh_required', False)


def test_priority_hold_records_which_read_admission_failed():
    b = running_pair()
    ctl = b.executor
    ctl._recent_reads.append((ctl.history[-1][0], .12))
    ctl.motor.communication_fault = None
    ctl.motor.feedback_recovery_active = False
    ctl.motor.set_gesture_paused = lambda paused: None
    ctl.feedback = lambda: setattr(b, "now", b.now+.02)
    sensors = SimpleNamespace(done=SimpleNamespace(is_set=lambda:False),
                              hub=SimpleNamespace(gesture_paused=lambda:False))
    clocked_loop(ctl, sensors, SimStop(b), SimpleNamespace(feedback=KeyError, cancel=RuntimeError),
                 ctl.log, duration=.01, clock=lambda:b.now)
    event, = [r for name, r in b.events if name == 'attue_priority_hold']
    assert event['reason'] == 'wheel_history_gap'
    assert event['feedback_read_rejected'] == 'round_trip_budget'


def test_unwritten_successor_does_not_displace_exact_acknowledged_read_geometry():
    b = running_pair()
    ctl = b.executor
    old = b.route
    newer = b.publish()
    ctl.follower.tick(newer, session_id=b.session, epoch=b.epoch, pose=ctl._acknowledged_leg.path.start,
                      measured_pair=(2., 2.), now=10.10, acknowledged_route=old, acknowledged_pair=ctl.last_pair)
    assert ctl.follower.route is newer
    assert ctl._acknowledged_route is old
    assert ctl.delayed_feedback_deadline(b.now) == pytest.approx(ctl.history[-1][0]+.25)
    b.publish(legs=(), restrict=True)
    assert ctl.delayed_feedback_deadline(b.now) == -math.inf


def test_cap321_unwritten_offer_cannot_buy_exhausted_braking_time():
    b = running_pair()
    ctl = b.executor
    # Preserve the recorded wheel age and the expiry offset from the last
    # acknowledged revision. This path uses synthetic clear geometry.
    stamp = ctl.history[-1][0]
    b.now = stamp + .154715
    ctl.history[-1] = (stamp, 23., 24., True)
    ctl.last_pair = (24, 24)
    ctl._last_command = replace(ctl._last_command, left_rpm=24, right_rpm=24, valid_until=b.now+.280561)
    newer = b.publish()
    ctl.follower.tick(newer, session_id=b.session, epoch=b.epoch, pose=ctl._acknowledged_leg.path.start,
                      measured_pair=(23., 24.), now=stamp+.08, acknowledged_route=b.route,
                      acknowledged_pair=ctl.last_pair)
    assert ctl.delayed_feedback_deadline(b.now) == -math.inf
    assert ctl.delayed_feedback_rejection == "route_time_for_braking"


def test_cap178_pose_age_crossing_before_first_register_requests_real_feedback():
    b = running_pair()
    ctl = b.executor
    original = b.requests[-1]
    stamp = ctl.history[-1][0]
    b.now = stamp + .106
    ctl._pending_command = ctl._last_command
    original_scope = ctl.state.motion_scope

    def coverage(at, epoch):
        b.now = stamp + .158
        return at - stamp <= .15

    b.world.has_pose_at = coverage
    intent = replace(original, expires_at=b.now + .3)
    with pytest.raises(RuntimeError, match="feedback_refresh_before_pair") as error:
        ctl.guard(intent, pair_start=True)
    assert error.value.feedback_refresh_required and not error.value.partial
    # Genuine current-scope loss still fences even an unsent write.
    ctl.state.motion_scope = lambda at: (*original_scope(at)[:2], "localization_restarting")
    with pytest.raises(RuntimeError, match="localization_restarting") as error:
        ctl.guard(intent, pair_start=True)
    assert not getattr(error.value, "feedback_refresh_required", False)


def test_feedback_bridge_passes_absolute_deadline_to_single_rtu_owner():
    b = running_pair()
    ctl = b.executor
    spans = []

    @contextmanager
    def window(until):
        spans.append(("enter", until))
        try:
            yield
        finally:
            spans.append(("exit", until))

    rtu = SimpleNamespace(supports_speed_deadline=True, speed_write_until=window)
    ctl.motor.backend = SimpleNamespace(_rtu_guard=rtu)

    def fault():
        spans.append(("read", b.now))
        raise TimeoutError("RTU response missing")

    ctl.feedback = fault
    until = ctl.delayed_feedback_deadline(b.now)
    with pytest.raises(TimeoutError, match="response missing"):
        ctl.feedback_until(until)
    assert spans == [("enter", until), ("read", b.now), ("exit", until)]
    rtu.supports_speed_deadline = False
    assert ctl.delayed_feedback_deadline(b.now) == -math.inf
    assert ctl.delayed_feedback_rejection == "status_deadline_unavailable"


def test_confirmed_cruise_prioritizes_read_without_waiting_for_an_offer():
    b = running_pair()
    ctl = b.executor
    stamp = ctl.history[-1][0]
    b.now = stamp + .08
    ctl._recent_reads.appendleft((stamp-.12, .075))
    assert ctl.feedback_read_start_by(b.now) is None
    assert ctl.feedback_read_start_by(b.now, deferred=True) == pytest.approx(stamp+.075)
    ctl.last_pair = (35, 35)
    ctl._last_command = replace(ctl._last_command, left_rpm=35, right_rpm=35)
    assert ctl.feedback_read_start_by(b.now) == pytest.approx(stamp+.075)
    b.now = stamp + .151
    assert ctl.delayed_feedback_deadline(b.now) == -math.inf
    assert ctl.delayed_feedback_rejection == "cruise_feedback_unavailable"
