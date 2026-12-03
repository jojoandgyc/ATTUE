"""Stopped-to-moving serial arbitration from run_20261201_212952_226e9069."""
from types import SimpleNamespace
import sys
from unittest.mock import patch

import pytest

from attue.live_board import LEGACY, clocked_loop
from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute
from attue.unified_motor import UnifiedExecutor
from test_live_board import Cancel, Clock, Recovering


def field_start(*, cap=909, between_sides=None, slow_cycles=False, measured=(0., 0.)):
    """Field clocks through first preflight; inject observed adjacent wire costs after that."""
    with patch.object(sys, "path", [str(LEGACY), *sys.path]):
        from continuous_follow.navigation_runtime import WheelModel
        from continuous_follow.types import MotionIntent
    if cap == 909:
        route_start = (-.0105147541, .031416808, -.7198697513)
        observed = (-.0121128394, .031502826, -.7190257573)
        seg = Segment(0., .06669097757)
        prior_start, prior_ack = 35919.348063448, 35919.374002751
        start, sampled, tick = 35925.880180599, 35925.952318443, 35925.964454386
        preflight, deadline = 35925.982909420, 35926.5695813045
        # Actual later seq528's field ACK interval and next post-522 status-read span.
        pair_s, second_read_s = .026325460, .050135067
    elif cap == 511:
        # 16:23:51, tick 283. The previous STOP was acknowledged; the two
        # encoders were still returning 9/10. The next real status took 42ms.
        route_start = (.4933111381, .0789688909, .3634491807)
        observed = (.5273803228, .0951442175, .3247500890)
        seg = Segment(.5347199192, -.1680812372)
        prior_start, prior_ack = 16562.610768845, 16562.648146167
        start, sampled, tick = 16563.131303330, 16563.164001559, 16563.175199823
        preflight, deadline = 16563.223303794, 16563.9985368195
        pair_s, second_read_s = prior_ack - prior_start, .042215951
    else:
        route_start = (.0545759738, -.0215586670, .1604763510)
        observed = (.0545757803, -.0215574550, .1568044218)
        seg = Segment(.3, -.08026238418)
        prior_start, prior_ack = 35943.620986532, 35943.682753264
        start, sampled, tick = 35945.250379117, 35945.326576276, 35945.332309714
        preflight, deadline = 35945.337653496, 35945.4893112205
        pair_s, second_read_s = .061766732, .101147152
    if slow_cycles:
        # Both operations independently succeed, but can never fit together.
        prior_ack = prior_start+.120
        second_read_s = .080
        deadline = tick+2.
    clock = Clock()
    clock.t = start
    epoch = (1, 0)
    revision, map_revision = {909: (60, 86), 511: (56, 41), 1374: (113, 109)}[cap]
    route = GlobalRoute("s", epoch, revision, map_revision, Pose(*route_start), (seg,), deadline,
                        mode="search" if cap == 909 else "follow", source_cap=cap)
    latest, expiry = [route], [deadline]
    state = SimpleNamespace(
        routes=SimpleNamespace(latest=lambda: latest[0], executing=lambda revision: None,
                               execution_deadline=lambda r: expiry[0], set_motion=lambda *a, **kw: None),
        world=SimpleNamespace(epoch=epoch, pose_at=lambda now: observed), error=None,
        feedback=lambda row: None, motion_scope=lambda now: ("s", epoch, None),
        invalidate_wheels=lambda stamp: None)
    records, reads, writes = [], [], []
    def emit(event, **row):
        records.append((event, clock(), row))
        if event == 'attue_tick' and row['sequence'] == 1:
            clock.t = preflight
    def feedback():
        reads.append(clock())
        if len(reads) == 1:
            clock.t = tick
            stamp = sampled
        else:
            clock.wait(second_read_s)
            stamp = clock()
            # End the fixture after its real successor read.
            clock.stopped = not slow_cycles or len(reads) >= 6
        return dict(timestamp=stamp, left_rpm=measured[0], right_rpm=measured[1])
    def write(intent):
        if not intent.stop:
            ctl.guard(intent, pair_start=True)
            ctl.guard(intent)
            writes.append(('right', intent.right_rpm, clock()))
            clock.wait(pair_s/2)
            if between_sides == 'restrict':
                expiry[0] = clock()+.02
            elif between_sides == 'stall':
                clock.wait(.16)
            ctl.guard(intent)
            writes.append(('left', intent.left_rpm, clock()))
            clock.wait(pair_s/2)
        return dict(acknowledged=True, dispatched=True, kind='stop' if intent.stop else 'speed')
    motor = SimpleNamespace(feedback=feedback, write=write, feedback_recovery_active=False,
                            communication_fault=None, set_gesture_paused=lambda value: None)
    ctl = UnifiedExecutor(motor, WheelModel(.816814, .5225, .5424, 300),
                          SimpleNamespace(max_rpm=300, acceleration_rpm_s=100, deceleration_rpm_s=60),
                          state, SimpleNamespace(emit=emit), clock, MotionIntent, None, clock=clock)
    ctl.cancel_error = Cancel
    ctl.last_pair, ctl.last_write = (0, 0), start-.5
    if cap == 511:
        ctl.last_write = 16562.984337315
        ctl.follower._scope = ("s", epoch)
        ctl.follower._last_tick = 16563.034444986
        ctl.follower.sync_acknowledged_pair((0, 0))
    ctl._pace_after_speed_attempt(prior_start, prior_ack, dict(dispatched=True, acknowledged=True,
        kind='speed', transactions=[dict(function='0x10', register='0x0041', stage='complete',
                                         started=prior_start, first_rx_ms=8.)]))
    sensors = SimpleNamespace(done=SimpleNamespace(is_set=lambda: False),
                              hub=SimpleNamespace(gesture_paused=lambda: False))
    clocked_loop(ctl, sensors, clock, SimpleNamespace(cancel=Cancel, feedback=Recovering),
                 ctl.log, clock=clock, duration=1.)
    return records, reads, writes


def test_cap909_paired_ack_within_original_feedback_and_braking_budgets():
    records, reads, writes = field_start()
    assert [(side, rpm) for side, rpm, t in writes] == [('right', 2), ('left', -2)]
    ack = next(t for e, t, r in records if e == 'attue_write' and r['sequence'] == 1)
    assert ack == pytest.approx(35926.00923488, rel=0, abs=1e-7)
    assert ack <= reads[1] and reads[1]+.050135067 < 35925.952318443+.150
    assert ack+.11+2/60 < 35926.5695813045


def test_cap1374_short_lease_requests_immediate_read_without_first_side():
    records, reads, writes = field_start(cap=1374)
    assert not writes
    row = next(r for e, t, r in records if e == 'attue_pair_deferred')
    assert row['stationary_start_waiting']
    assert reads[1] == pytest.approx(35945.337653496, rel=0, abs=1e-7)
    assert reads[1] < row['reserved_slot_at']


@pytest.mark.parametrize('event', ['restrict', 'stall'])
def test_start_slot_loses_authority_between_speed_registers(event):
    records, reads, writes = field_start(between_sides=event)
    assert [side for side, rpm, t in writes] == ['right']
    assert not any(e == 'attue_write' and r['left_rpm'] for e, t, r in records)
    withdrawn = next(r for e, t, r in records if e == 'attue_pair_withdrawn')
    # The pinned driver's rollback tests exercise these exact two decisions
    # after a right ACK, including the proof required to release its latch.
    assert withdrawn['reason'] == ('execution_braking_budget' if event == 'restrict' else 'wheel_history_gap')


@pytest.mark.parametrize("measured", [(0., 0.), (1., 1.)])
def test_repeated_slow_reads_and_writes_do_not_turn_into_continuous_status_polling(measured):
    records, reads, writes = field_start(cap=1374, slow_cycles=True, measured=measured)
    assert not writes
    assert len(reads) == 6
    deferrals = [r for e, t, r in records if e == 'attue_pair_deferred']
    assert len(deferrals) >= 3
    assert sum(row['start_read_pulled_forward'] for row in deferrals) == 1
    assert min(b-a for a, b in zip(reads[1:-1], reads[2:])) >= .100-1e-8


def test_cap511_post_stop_coast_can_rejoin_on_the_same_feedback_slot():
    events, reads, writes = field_start(cap=511, measured=(9., 10.))
    assert [(side, rpm) for side, rpm, _ in writes] == [('right', 8), ('left', 10)]
    ack = next(t for event, t, r in events if event == 'attue_write' and r['sequence'] == 1)
    assert ack == pytest.approx(16563.260681116, rel=0, abs=1e-7)
    assert ack <= reads[1]
    assert reads[1] + .042215951 < 16563.164001559 + .150


def test_cap511_opposite_coast_does_not_receive_the_post_stop_slot():
    events, _, writes = field_start(cap=511, measured=(-9., -10.))
    assert not writes
    assert not any(event == 'attue_route_tracking' and 'start_pair_complete_by' in row
                   for event, _, row in events)


def test_cap511_route_cut_after_first_side_rejects_companion_on_coast():
    events, _, writes = field_start(cap=511, measured=(9., 10.), between_sides='restrict')
    assert [side for side, rpm, t in writes] == ['right']
    assert not any(e == 'attue_write' and r['sequence'] == 1 for e, _, r in events)
