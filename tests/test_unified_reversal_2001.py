"""CAP1218 wire contention and CAP1249 residual motion; no devices."""
from dataclasses import replace
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from attue.live_board import LEGACY, clocked_loop
from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute, RouteFollower
from attue.unified_motor import UnifiedExecutor
from test_live_board import Cancel, Clock, Recovering
from test_unified_execution import Axle


EPOCH = (1, 0)
SEARCH = GlobalRoute("run", EPOCH, 77, 96, Pose(.910508455, .455271061, -.742336321),
                     (Segment(0., -.818725502),), 30620.0918170505, mode="search", source_cap=1207)
FOLLOW = GlobalRoute("run", EPOCH, 78, 97, Pose(.906293599, .455601419, -.745948341),
                     (Segment(.170179010, .017816426),), 30620.0927690505, source_cap=1218)
POSE = (.905563850, .456291952, -.763534609)


def replay(*, slow_status=True, settle=False, fault=None):
    with patch.object(sys, "path", [str(LEGACY), *sys.path]):
        from continuous_follow.navigation_runtime import WheelModel
        from continuous_follow.types import MotionIntent
    t = Clock()
    log, sides, reads = [], [], []
    before = 30619.487343257
    reads_before = [(.080636184 if slow_status else .034, (0., 0.)), (.034252748, (0., 0.))]
    latest, limit = [SEARCH], [SEARCH.valid_until]
    def pose(now):
        if now < 30619.564562362:
            return (FOLLOW.start.x, FOLLOW.start.y, FOLLOW.start.yaw)
        return POSE
    def offer():
        if t() < 30619.564562362 or not latest[0].segments:
            return latest[0]
        return FOLLOW
    def emit(kind, **row):
        log.append((kind, t(), row))
        if kind == 'attue_tick' and row['sequence'] == 662:
            t.t = 30619.583313424   # recorded first preflight
    def feedback():
        reads.append(t())
        if reads_before:
            elapsed, wheels = reads_before.pop(0)
            t.wait(elapsed)
            stamp = t()
        elif len(reads) == 3:
            t.t = 30619.525923644
            stamp, wheels = 30619.520552740, (3., -6.)
        else:
            elapsed = .085582141 if slow_status else .034
            t.wait(elapsed)
            stamp = t()-.0049
            wheels = (0., 0.) if settle else (7., -4.)
        return dict(timestamp=stamp, left_rpm=wheels[0], right_rpm=wheels[1])
    def write(intent):
        transactions = []
        if intent.stop:
            t.wait(.006418836)  # field STOP tick emission to first register
            sides.append((intent.sequence, 'stop_right', 0, t()))
            t.wait(.009979994)
            sides.append((intent.sequence, 'stop_left', 0, t()))
            t.wait(.013010917)
        else:
            if fault == "fenced":
                latest[0] = replace(FOLLOW, revision=79, segments=(), restriction_revision=79)
            if fault == "expired":
                limit[0] = t()
            if fault == "brake_window":
                limit[0] = t()+.2  # 6 RPM and reaction alone need .210 s.
            if fault == "host_delay":
                t.wait(.045)
            ctl.guard(intent, pair_start=True)
            sides.append((intent.sequence, 'right', intent.right_rpm, t()))
            transactions.append(dict(function='0x10', register='0x0041', stage='complete',
                                     started=t(), first_rx_ms=8.))
            t.wait(.009053685)
            ctl.guard(intent)
            sides.append((intent.sequence, 'left', intent.left_rpm, t()))
            t.wait(.017039605)
        return dict(acknowledged=True, dispatched=True, kind='stop' if intent.stop else 'speed',
                    transactions=transactions)
    model = WheelModel(.816814, .5225, .5424, 300)
    state = SimpleNamespace(world=SimpleNamespace(epoch=EPOCH, pose_at=pose),
                            routes=SimpleNamespace(latest=offer, executing=lambda rev: None,
                                execution_deadline=lambda route: limit[0] if route is SEARCH else route.valid_until,
                                set_motion=lambda *args, **options: None),
                            motion_scope=lambda now: ("run", EPOCH, None), invalidate_wheels=lambda at: None,
                            feedback=lambda row: None, error=None)
    bus = SimpleNamespace(feedback=feedback, write=write, feedback_recovery_active=False,
                          communication_fault=None, set_gesture_paused=lambda value: None)
    ctl = UnifiedExecutor(bus, model, SimpleNamespace(max_rpm=300, acceleration_rpm_s=100, deceleration_rpm_s=60),
                          state, SimpleNamespace(emit=emit), t, MotionIntent, None, clock=t)
    ctl.cancel_error = Cancel
    for at in (30619.252855096, 30619.387069075):
        t.t = at
        ctl.feedback()
    ctl._pace_after_speed_attempt(30619.334023558, 30619.360116848,
        dict(kind='speed', dispatched=True, acknowledged=True, transactions=[dict(
            function='0x10', register='0x0041', stage='complete', started=30619.334023558, first_rx_ms=8.)]))
    t.t = 30619.461592958
    ctl._last_command = ctl.follower.tick(SEARCH, session_id='run', epoch=EPOCH, pose=SEARCH.start,
                                         measured_pair=(9,-9), now=t())
    ctl._acknowledged_route = SEARCH
    ctl.follower.sync_acknowledged_pair((9,-9))
    ctl.last_write, ctl.last_pair, ctl.sequence = 30619.36005035, (9,-9), 660
    t.t = before
    def wait(seconds):
        # Recorded wakeup for the first control tick after the new route.
        next_tick = t()+seconds
        t.t = 30619.575123342 if before+.049 < next_tick < before+.051 else next_tick
    t.wait = wait
    sensors = SimpleNamespace(done=SimpleNamespace(is_set=lambda: False),
                              hub=SimpleNamespace(gesture_paused=lambda: False))
    clocked_loop(ctl, sensors, t, SimpleNamespace(cancel=Cancel, feedback=Recovering), ctl.log,
                 clock=t, duration=.38)
    return log, sides, reads


@pytest.mark.parametrize('slow', [True, False])
def test_first_cap1218_transition_reaches_both_registers_before_another_status_read(slow):
    events, sides, reads = replay(slow_status=slow)
    first = next(row for kind, _, row in events if kind == 'attue_route_tracking' and row['reason']=='wheel_transition')
    assert first['requested_pair'] == (6, -6)
    assert [(side, rpm) for _, side, rpm, _ in sides[:2]] == (
        [('stop_right', 0), ('stop_left', 0)] if slow else [('right', -6), ('left', 6)])
    receipt = next((at, row) for kind, at, row in events if kind == 'attue_write')
    assert receipt[0] <= reads[3]
    if slow:
        assert receipt[0] == pytest.approx(30619.612723171, rel=0., abs=1.e-8)
    else:
        assert reads[3]+.034 < 30619.520552740+.150
        assert receipt[0]+.11+6/60 < SEARCH.valid_until
    assert all(rpm <= 0 for _, side, rpm, _ in sides if side == 'right')


@pytest.mark.parametrize('fault', ['fenced', 'expired', 'host_delay', 'brake_window'])
def test_no_speed_side_after_revocation_expiry_or_consumed_transition_slot(fault):
    events, sides, _ = replay(slow_status=False, fault=fault)
    assert [(side, rpm) for _, side, rpm, _ in sides[:2]] == [('stop_right', 0), ('stop_left', 0)]
    assert not any(kind=='attue_write' and row['sequence']==662 for kind, _, row in events)


def test_new_feedback_and_valid_follow_geometry_reconnect_after_actual_settling():
    events, sides, _ = replay(settle=True)
    assert [(side, rpm) for _, side, rpm, _ in sides[:2]] == [('stop_right', 0), ('stop_left', 0)]
    joined = next((at, row) for kind, at, row in events if kind=='attue_write' and row['execution_id']==78)
    assert min(joined[1]['left_rpm'], joined[1]['right_rpm']) > 0
    assert joined[0] < FOLLOW.valid_until


@pytest.mark.parametrize("segment,wheels,conflict", [
    (Segment(0., 1.), (-9, 9), Segment(.5, 0.)),
    (Segment(.5, 0.), (9, 9), Segment(-.5, 0.)),
    (Segment(.5, .6), (6, 9), Segment(-.5, 0.)),
])
def test_same_checked_pivot_straight_and_arc_rejoin_while_rolling(segment, wheels, conflict):
    model = Axle()
    f = RouteFollower(model, max_rpm=24, accel_rpm_s=100, brake_rpm_s=60)
    base = Pose(0., 0., 0.)
    a = GlobalRoute("s", EPOCH, 1, 1, base, (segment,), 11.2)
    v, w = model.motion(*wheels)
    for step in range(4):
        now = 10.+.05*step
        pose = Segment(v*(now-10.), w*(now-10.)).advance(base)
        offer = a if step<2 else replace(a, revision=step, start=pose,
                                         segments=(conflict if step == 2 else segment,))
        cmd = f.tick(offer, session_id="s", epoch=EPOCH, pose=pose, measured_pair=wheels, now=now)
        if step == 2:
            assert cmd.reason == "wheel_transition"
    assert cmd.reason == "tracking" and cmd.revision == 3
    assert f.permits_rejoin(cmd, pose, wheels, now)
    # Movement well outside the 10 cm route tolerance during a blocked guard.
    assert not f.permits_rejoin(cmd, Pose(pose.x, pose.y+.15, pose.yaw), wheels, now+.03)


def test_same_scope_restriction_retains_measured_yaw_and_short_pivot_cannot_overshoot():
    f = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60)
    left = GlobalRoute("s", EPOCH, 1, 1, Pose(0.,0.,0.), (Segment(0.,1.),), 11.2)
    straight = replace(left, revision=2, restriction_revision=2, start=Pose(0.,0.,.065),
                       segments=(Segment(.6,0.),))
    for t, yaw, path, wheels in [(10.,0.,left,(-9,9)), (10.05,.025,left,(-9,9)),
                                 (10.10,.050,straight,(-9,9)), (10.15,.080,straight,(0,0))]:
        cmd = f.tick(path, session_id="s", epoch=EPOCH, pose=Pose(0.,0.,yaw), measured_pair=wheels, now=t)
    assert (cmd.left_rpm, cmd.right_rpm) == (0,0)
    short = replace(left, revision=3, restriction_revision=2, start=Pose(0.,0.,.106),
                    segments=(Segment(0.,.04),))
    cmd = f.tick(short, session_id="s", epoch=EPOCH, pose=short.start, measured_pair=(-9,9), now=10.2)
    assert cmd.revision != 3
    cmd = f.tick(straight, session_id="s", epoch=EPOCH, pose=short.start, measured_pair=(0,0), now=10.25)
    assert cmd.revision == 3 and cmd.left_rpm < 0 < cmd.right_rpm


def test_expired_reversal_does_not_resume_old_turn_and_second_episode_replans_once():
    f = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60)
    path = GlobalRoute("s", EPOCH, 1, 1, Pose(0.,0.,0.), (Segment(0.,1.),), 14.)
    def tick(t, offer, wheels):
        cmd = f.tick(offer, session_id="s", epoch=EPOCH, pose=path.start, measured_pair=wheels, now=t)
        f.sync_acknowledged_pair((cmd.left_rpm, cmd.right_rpm))
        return cmd
    tick(10., path, (-9,9))
    sign = 1
    for episode in range(2):
        start = 10.05 + episode*.5
        opposite = replace(path, revision=2+episode*2, segments=(Segment(0.,-sign),),
                           valid_until=start+.02)
        assert tick(start, opposite, (-9*sign,9*sign)).reason == "wheel_transition"
        for gap in (.05, .10, .15):
            cmd = tick(start+gap, opposite, (-6*sign,6*sign))
            assert cmd.reason == "wheel_transition"
        assert (cmd.left_rpm, cmd.right_rpm) == (0,0)
        assert f.request_settled_replan((0,0),(0,0))
        assert not f.request_settled_replan((0,0),(0,0))
        path = replace(opposite, revision=3+episode*2, valid_until=14.)
        cmd = tick(start+.20, path, (0,0))
        assert cmd.revision == path.revision and cmd.left_rpm*sign > 0
        f.acknowledge_route(path)
        sign *= -1
