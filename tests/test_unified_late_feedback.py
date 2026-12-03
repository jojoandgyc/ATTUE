"""A delayed encoder sample can carry one bounded read on the already acknowledged path."""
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
    ('invalid', 'invalid_sample'), ('faster_than_remaining_lease', 'stop'),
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
        b.now += .101 if during == 'overrun' else .032
        if during == 'invalid':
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
    assert actions == ['read']
    assert event['outcome'] == expected
    assert event['previous_sample_at'] == old_sample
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
