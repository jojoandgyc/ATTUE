"""21:58 field decisions. The clock, RTU replies and optional renewal are simulated."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from attue.planner import Pose, Segment
from attue.unified_execution import WheelCommand
from test_bounded_start_2125 import board


def field_pair(monkeypatch, cap):
    ctl, _, serial, clock = board(monkeypatch)
    if cap == 1279:
        now, revision, until = 36628.275238512, 224, 36628.8021156015
        start = Pose(7.201966, .693118, 1.892495)
        arc = Segment(.696903, .474041)
        pose, preceding = (7.190802, .740058, 1.896613), (36628.233713, 1.890189)
        stamp, wheels, old, requested = 36628.225113, (18.,24.), (16,24), (14,22)
        first, rx, ack = 36628.236646, .004542, 36628.252781
        reads = ((36628.016351,.020062), (36628.136034,.027600), (stamp,.015661))
        next_read = 36628.30955
        pivot, pivot_until, successor = (7.195119,.727112,1.888777), 36628.668300, .206668
    else:
        now, revision, until = 36625.647113208, 197, 36626.05989325549
        start = Pose(7.076368, .606415, 1.363415)
        arc = Segment(.214960,.393860)
        pose, preceding = (7.083551,.638722,1.407817), (36625.561707,1.389180)
        stamp, wheels, old, requested = 36625.636296, (12.,26.), (9,24), (7,18)
        first, rx, ack = 36625.391977, .010716, 36625.416686
        reads = ((36625.387624,.025950), (36625.547826,.060567), (stamp,.041218))
        next_read = 36625.695235
        pivot, pivot_until, successor = (7.080496,.621342,1.385762), 36626.326488, .186816
    route = replace(ctl.follower.route, revision=revision, start=start, segments=(arc,), valid_until=until)
    offered = replace(route, revision=revision+2, start=Pose(*pivot), segments=(Segment(0.,successor),),
                      valid_until=pivot_until, mode='align')
    ctl.state.routes.latest = lambda: offered
    ctl.state.world.pose_at = lambda t: pose
    ctl.follower.route = None
    ctl.follower.tick(route, session_id=route.session_id, epoch=route.epoch, pose=start,
                      measured_pair=(0.,0.), now=now-.3)
    ctl.follower._pose_sample = preceding
    ctl.follower._observe_pose(now- (.002389 if cap==1279 else .010110), Pose(*pose))
    ctl._acknowledged_leg = ctl.follower.execution_leg(0)
    ctl.follower.sync_acknowledged_pair(old)
    ctl._acknowledged_route = route
    ctl._last_command = WheelCommand(*old, 'tracking', revision, route.session_id, route.epoch, until)
    ctl._pending_command = replace(ctl._last_command, left_rpm=requested[0], right_rpm=requested[1],
                                   reason='wheel_transition')
    ctl.last_pair, ctl.last_write = old, ack
    ctl._recent_speed_span = (ack,.025)
    ctl.last_speed_pair_duration_s = ack-first
    ctl.speed_pair_not_before = first + rx + .050
    ctl.history.clear()
    ctl.history.append((stamp,*wheels,True))
    ctl.last_feedback_read = reads[-1]
    ctl._recent_reads.extend(reads)
    ctl.feedback_slot_at = next_read
    clock.now = now
    serial.read_delay = .002
    plan = SimpleNamespace(cap=cap, map_stamp=stamp, target_id=(1,), action='global_route')
    def write():
        ticket = SimpleNamespace(execution_id=revision, expires_at=ctl._pending_command.valid_until)
        return ctl._write_transition(requested, clock(), ticket, route, dict(
            plan=plan, reserve_feedback=True, deferred=clock()<ctl.speed_pair_not_before,
            previous_hazard='', force_hold_reason=None))
    return ctl, serial, clock, write


def test_cap1279_can_wait_for_pacing_without_writing_stop(monkeypatch):
    ctl, serial, clock, write = field_pair(monkeypatch,1279)
    assert ctl._deceleration_window(ctl.follower.route, ctl.speed_pair_not_before) is None
    assert write() == (14,22)
    assert ctl.last_pair == (16,24) and not serial.writes
    assert ctl.paced_transition_at == ctl.speed_pair_not_before
    # A fresh authorization for this same finite arc arrives before dispatch.
    # The old motor receipt and its logged validity remain unchanged.
    clock.now = ctl.paced_transition_at
    route = ctl.follower.route
    live = clock()+.70
    ctl._execution_deadline = lambda r: live if r is route else r.valid_until
    ctl._pending_command = replace(ctl._pending_command, valid_until=live)
    assert write() == (14,22)
    receipts = [r['receipt'] for name,r in ctl.log.rows if name=='attue_write']
    assert len(receipts)==1 and receipts[0]['kind']=='speed' and receipts[0]['acknowledged']
    assert ctl.last_pair == (14,22)


@pytest.mark.parametrize('cap', [1204, 1279])
def test_no_pair_is_dispatched_after_its_braking_boundary(monkeypatch, cap):
    ctl, serial, clock, write = field_pair(monkeypatch, cap)
    clock.now = max(clock(), ctl.speed_pair_not_before)
    serial.responses.clear()
    send = serial.write

    def respond_to_stop(request):
        assert request[1] == 6
        serial.responses.append(request)
        return send(request)

    serial.write = respond_to_stop
    assert write() == (0, 0)
    assert ctl.last_pair == (0, 0)
    assert len(serial.writes) == 2


@pytest.mark.parametrize('kind', ['restriction', 'endpoint', 'stale_wheels', 'pause'])
def test_pacing_does_not_keep_invalid_motion(monkeypatch, kind):
    ctl, _, clock, _ = field_pair(monkeypatch,1279)
    route = ctl.follower.route
    if kind == 'restriction':
        r=ctl.state.routes.latest()
        ctl.state.routes.latest=lambda: replace(r, restriction_revision=r.revision)
    elif kind == 'endpoint':
        end=route.segments[0].advance(route.start)
        ctl.state.world.pose_at=lambda _: (end.x,end.y,end.yaw)
    elif kind == 'stale_wheels':
        ctl.history.append((clock()-.151,18.,24.,True))
    else:
        ctl.stop=SimpleNamespace(is_set=lambda:True)
    assert not ctl._can_hold_to_speed_slot(route,ctl.speed_pair_not_before)


def test_cap1204_old_time_does_not_override_renewed_same_leg(monkeypatch):
    ctl, serial, clock, write = field_pair(monkeypatch,1204)
    route = ctl.follower.route
    # The recorded decision was made with 0.41 s of temporal authority.
    # Compare the same wheel/pose sample with the current arc revalidated.
    live=clock()+.70
    ctl._execution_deadline=lambda r: live if r is route else r.valid_until
    ctl._pending_command=replace(ctl._pending_command, valid_until=live)
    assert write()==(7,18)
    assert ctl.last_pair==(7,18)
    assert len(serial.writes)==2
