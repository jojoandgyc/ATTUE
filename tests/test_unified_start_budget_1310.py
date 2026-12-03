"""Stopped starts from run_20261202_131004_ac87b630; no transport or camera."""
from dataclasses import dataclass, replace
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from attue.live_board import LEGACY, clocked_loop
from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute, WheelCommand
from attue.unified_motor import UnifiedExecutor
from test_live_board import Cancel, Clock, Recovering


# First register start, first RX (ms), companion start, first RX (ms), pair ACK.
# Original clock, rounded to microseconds. These are the last 12 complete
# SPEED receipts available before STOP 596, including the slow pair 595.
PRIOR_WRITES = (
    (4957.436376, 3.710, 4957.445769, 13.497, 4957.467045),
    (4957.551054, 15.081, 4957.569994, 6.406, 4957.578010),
    (4957.667058, 4.672, 4957.682793, 33.631, 4957.728017),
    (4957.864223, 6.520, 4957.871078, 10.383, 4957.883351),
    (4959.054380, 3.928, 4959.065981, 11.945, 4959.098319),
    (4959.760639, 13.805, 4959.776542, 8.092, 4959.786906),
    (4959.880124, 5.057, 4959.901013, 3.541, 4959.906933),
    (4960.613351, 5.690, 4960.630343, 12.276, 4960.649722),
    (4961.529944, 26.307, 4961.570756, 11.723, 4961.604050),
    (4963.302684, 14.629, 4963.318610, 6.209, 4963.332364),
    (4963.611714, 6.171, 4963.630190, 14.213, 4963.652618),
    (4963.730494, 17.141, 4963.807636, 8.772, 4963.851297),
)


@dataclass(frozen=True)
class Start:
    tick: float
    sampled: float
    read_ms: float
    next_read: float
    guard: float
    route_until: float
    requested_turn: int


# Guard times = last measured feedback timestamp + recorded age at preflight.
# 622's regular feedback slot had passed by the guard (refresh 621, line 12087).
STARTS = {
    598: Start(4964.095069, 4964.094769, 63.996, 4964.180760, 4964.095489, 4964.368602, 9),
    611: Start(4965.370727, 4965.365346, 81.671, 4965.389013, 4965.371132, 4965.856842, 7),
    613: Start(4965.583735, 4965.581887, 34.026, 4965.648434, 4965.584702, 4965.856842, 7),
    622: Start(4966.579709, 4966.564013, 132.489, 4966.581443, 4966.594701, 4966.825329, 7),
}


def executor(now):
    return UnifiedExecutor(None, SimpleNamespace(max_rpm=300),
                           SimpleNamespace(max_rpm=300, acceleration_rpm_s=100, deceleration_rpm_s=60),
                           SimpleNamespace(routes=SimpleNamespace()), None, None, None, None,
                           clock=lambda: now)


@pytest.mark.parametrize('wheels,asked,tick,stamp,previous_read,read_s,slot,guard,expiry,pair_s,expected', [
    # 16:23 run. Full status costs use the recorded lower bound in each case.
    ((9,10),(10,8),16563.175200,16563.164002,(16563.024374,.033228),.037486,
     16563.231301,16563.223037,16563.998537,.037377,'fits'),  # sequence 283
    ((6,6),(6,6),16570.401523,16570.389763,(16570.282203,.056692),.025071,
     16570.470778,16570.418551,16570.610345,.029599,'brake'),  # sequence 368
    ((5,3),(6,6),16591.964849,16591.958463,(16591.858156,.082230),.031118,
     16592.033281,16592.027611,16592.551705,.039127,'read'),  # sequence 598
])
def test_post_stop_residual_motion_reserves_the_recent_read_and_actual_brake(
        wheels, asked, tick, stamp, previous_read, read_s, slot, guard, expiry, pair_s, expected):
    ctl = executor(tick)
    ctl.history.append((stamp, *wheels, True))
    ctl.last_feedback_read = (stamp, read_s)
    ctl._recent_reads.extend((previous_read, ctl.last_feedback_read))
    ctl.last_pair, ctl.last_write = (0, 0), stamp-.02
    ctl.feedback_slot_at, ctl.last_speed_pair_duration_s = slot, pair_s
    cmd = WheelCommand(*asked, 'tracking', 1, 's', (1,1), expiry)
    ctl._pending_command = ctl._prepare_start_slot(cmd, tick, tick)
    if expected == 'fits':
        ctl._reserve_feedback_for_pair(guard)
        return
    if expected == 'brake':
        assert guard+.110+max(*wheels,*asked)/60 >= expiry
    else:
        assert guard+pair_s+read_s < stamp+.150
        assert guard+pair_s+previous_read[1] >= stamp+.150
    with pytest.raises(RuntimeError, match='feedback_refresh_before_pair') as deferred:
        ctl._reserve_feedback_for_pair(guard)
    assert deferred.value.partial is False


def record_pair(ctl, row, *, shift=0., companion=True):
    first, first_rx, second, second_rx, done = row
    registers = [('0x0041', first, first_rx)]
    if companion:
        registers.append(('0x0045', second, second_rx))
    tx = [dict(function='0x10', register=address, stage='complete', rx_uncertain=False,
               started=start+shift, first_rx_ms=rx)
          for address, start, rx in registers]
    ctl._pace_after_speed_attempt(first+shift, done+shift, dict(
        kind='speed', dispatched=True, acknowledged=True, completed_at=done+shift, transactions=tx))


def start_reservation(ctl, case):
    ctl.last_pair, ctl.last_write = (0, 0), 4963.925
    ctl.history.append((case.sampled, 0., 0., True))
    ctl.last_feedback_read = case.sampled, case.read_ms/1000.
    ctl.feedback_slot_at = case.next_read
    ctl._execution_deadline = lambda route: case.route_until
    request = WheelCommand(-case.requested_turn, case.requested_turn, 'tracking', 172,
                           'recorded', (1, 1), case.route_until)
    ctl.clock = lambda: case.tick
    selected = ctl._prepare_start_slot(request, case.tick, case.tick)
    ctl._pending_command = selected
    ctl.clock = lambda: case.guard
    return selected


@pytest.mark.parametrize('sequence, should_fit', [(598, False), (611, False), (613, True), (622, False)])
def test_recorded_start_reprices_only_an_aged_isolated_slow_ack(sequence, should_fit):
    case = STARTS[sequence]
    ctl = executor(case.tick)
    for row in PRIOR_WRITES:
        record_pair(ctl, row)
    selected = start_reservation(ctl, case)
    _, budget, until = ctl._startup_write_window
    assert budget == pytest.approx(.120803 if sequence == 598 else .074106, abs=2e-5)
    if should_fit:
        assert (selected.left_rpm, selected.right_rpm) == (-2, 2)
        assert case.guard + budget < until
        assert case.guard + budget + case.read_ms/1000. < case.sampled + .150
        assert case.guard + budget + .110 + 2/60 < case.route_until
        ctl._reserve_feedback_for_pair(case.guard)
    else:
        with pytest.raises(RuntimeError, match='feedback_refresh_before_pair') as failure:
            ctl._reserve_feedback_for_pair(case.guard)
        assert failure.value.partial is False


@pytest.mark.parametrize('history', ['only_one', 'repeated_slow', 'older_burst', 'missing_companion'])
def test_cap1240_needs_credible_recent_wire_history(history):
    case = STARTS[613]
    ctl = executor(case.tick)
    if history != 'only_one':
        for i, row in enumerate(PRIOR_WRITES[:-1]):
            record_pair(ctl, row, shift=-30. if history == 'older_burst' else 0.,
                        companion=not (history == 'missing_companion' and i == 5))
            if history == 'repeated_slow' and i == 4:
                record_pair(ctl, PRIOR_WRITES[-1], shift=-4.3)
    record_pair(ctl, PRIOR_WRITES[-1])
    start_reservation(ctl, case)
    with pytest.raises(RuntimeError, match='feedback_refresh_before_pair'):
        ctl._reserve_feedback_for_pair(case.guard)


def test_estimate_reduction_cannot_skip_the_explicit_read_reservation():
    # 74ms fits before this regular slot, but the pending 82ms status read
    # would then miss the real wheel deadline. The pair must still reserve both.
    case = replace(STARTS[611], next_read=STARTS[611].tick+.15)
    ctl = executor(case.tick)
    for row in PRIOR_WRITES:
        record_pair(ctl, row)
    start_reservation(ctl, case)
    with pytest.raises(RuntimeError, match='feedback_refresh_before_pair'):
        ctl._reserve_feedback_for_pair(case.guard)


def test_waiting_for_fresh_wheels_does_not_resurrect_a_discounted_outlier():
    case = STARTS[613]
    later = replace(case, tick=case.tick+30., sampled=case.sampled+30.,
                    next_read=case.next_read+30., guard=case.guard+30., route_until=case.route_until+30.)
    ctl = executor(later.tick)
    for row in PRIOR_WRITES:
        record_pair(ctl, row)
    start_reservation(ctl, later)
    assert ctl._startup_write_window[1] == pytest.approx(.074106, abs=2e-5)
    ctl._reserve_feedback_for_pair(later.guard)


def test_completed_motor_link_recovery_uses_cold_start_cost_and_new_wheel_history():
    # Close enough to #595 for both its raw and clamped estimates to be live.
    verified = PRIOR_WRITES[-1][-1]+.080
    ctl = executor(verified)
    published = []
    ctl.state = SimpleNamespace(routes=SimpleNamespace(set_motion=lambda value: None),
                                invalidate_wheels=lambda stamp: None, feedback=published.append)
    for row in PRIOR_WRITES:
        record_pair(ctl, row)
    ctl.fence_motor_recovery(verified-.060)
    assert ctl.last_pair is None and not ctl.history
    # The recovery caller has obtained the two successive post-handshake zero readings.
    ctl.history.extend([(verified-.024, 0., 0., True), (verified-.002, 0., 0., True)])
    ctl.confirm_motor_recovery(verified)
    assert ctl._stationary_pair_budget(verified) == pytest.approx(.050)
    assert ctl.not_before >= verified
    assert published == [dict(timestamp=verified-.002, left_rpm=0., right_rpm=0.)]
    assert list(ctl.history) == [(verified-.002, 0., 0., True)]


def test_cap1240_sequence613_delivers_both_registers_and_the_next_status_read():
    with patch.object(sys, 'path', [str(LEGACY), *sys.path]):
        from continuous_follow.navigation_runtime import WheelModel
        from continuous_follow.types import MotionIntent
    case = STARTS[613]
    pose = Pose(1.319516844, .369519134, .804195388)
    route = GlobalRoute('recorded', (1, 1), 172, 80, pose, (Segment(0., .209439510),),
                        case.route_until, mode='search', source_cap=1240, restriction_revision=55)
    clock = Clock()
    clock.t = case.tick - case.read_ms/1000.
    state = SimpleNamespace(routes=SimpleNamespace(latest=lambda: route, executing=lambda rev: None,
                            execution_deadline=lambda active: active.valid_until, set_motion=lambda *a, **kw: None),
                            world=SimpleNamespace(epoch=route.epoch, pose_at=lambda now: (pose.x, pose.y, pose.yaw)),
                            error=None, feedback=lambda row: None, motion_scope=lambda now: ('recorded', (1, 1), None))
    events, registers, reads = [], [], []

    def emit(kind, **values):
        events.append((kind, values))
        if kind == 'attue_tick' and values['sequence'] == 613:
            clock.t = case.guard

    def feedback():
        reads.append(clock())
        if len(reads) == 1:
            clock.t = case.tick
            stamp = case.sampled
        else:
            # Counterfactual durations from real pair 646 and its successor
            # status read. No successful wire transaction exists at 613.
            clock.wait(.047911462)
            clock.stopped = True
            stamp = clock()
        return dict(timestamp=stamp, left_rpm=0., right_rpm=0.)

    def write(intent):
        assert not intent.stop
        ctl.guard(intent, pair_start=True)
        ctl.guard(intent)
        registers.append(('right', intent.right_rpm, clock()))
        clock.wait(.006461)
        ctl.guard(intent)
        registers.append(('left', intent.left_rpm, clock()))
        clock.wait(.007499)
        return dict(kind='speed', dispatched=True, acknowledged=True, completed_at=clock())

    motor = SimpleNamespace(feedback=feedback, write=write, feedback_recovery_active=False,
                            communication_fault=None, set_gesture_paused=lambda value: None)
    ctl = UnifiedExecutor(motor, WheelModel(.816814, .5225, .5424, 300),
                          SimpleNamespace(max_rpm=300, acceleration_rpm_s=100, deceleration_rpm_s=60),
                          state, SimpleNamespace(emit=emit), clock, MotionIntent, None, clock=clock)
    ctl.last_pair, ctl.last_write, ctl.sequence = (0, 0), 4963.925, 612
    ctl.cancel_error = Cancel
    for row in PRIOR_WRITES:
        record_pair(ctl, row)
    ctl.follower.tick(route, session_id=route.session_id, epoch=route.epoch, pose=pose,
                      measured_pair=(0., 0.), now=4965.487709722)
    ctl.follower.sync_acknowledged_pair((0, 0))  # sequence 612 deferred before first SPEED
    sensors = SimpleNamespace(done=SimpleNamespace(is_set=lambda: False),
                              hub=SimpleNamespace(gesture_paused=lambda: False))
    clocked_loop(ctl, sensors, clock, SimpleNamespace(cancel=Cancel, feedback=Recovering),
                 ctl.log, clock=clock, duration=.3)
    ack = next(e for kind, e in events if kind == 'attue_write' and e['sequence'] == 613)
    selected = next(e for kind, e in events if kind == 'attue_route_tracking')
    assert selected['original_pair'] == (-7, 7)
    assert (ack['left_rpm'], ack['right_rpm']) == (-2, 2)
    assert [(side, rpm) for side, rpm, stamp in registers] == [('right', 2), ('left', -2)]
    assert ack['receipt']['acknowledged']
    done = ack['receipt']['completed_at']
    assert done == pytest.approx(case.guard+.013960, rel=0, abs=1e-7)
    assert len(reads) == 2 and done <= reads[1]
    assert reads[1]+.047911462 < case.sampled+.150
    assert done+.110+2/60 < case.route_until
