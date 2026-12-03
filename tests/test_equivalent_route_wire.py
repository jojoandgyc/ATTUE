"""An identical offer can wait while the original acknowledged route remains executable."""
from dataclasses import replace

import pytest

from attue.planner import Segment
from test_feedback_path_resume import ResumeBench
from test_unified_routes import START


def publish(b, *, goal=None, **changes):
    original = b.route
    data = b.planner._input
    if goal is not None:
        data = replace(data, goal=goal)
    args = dict(legs=original.segments, start=original.start, reason=original.reason,
                deadline=original.valid_until, map_rev=original.map_revision,
                clearance=original.clearance_m, speed_limit=original.speed_limit_rpm)
    args.update(changes)
    with b.planner._cv:
        assert b.planner._publish(data, **args)
    return b.planner.latest()


def at_constant_speed(pivot=False):
    b = ResumeBench()
    if pivot:
        b.goal = replace(b.goal, mode='search', direction=-1)
        b.planner.submit(b.goal, None, session_id=b.session, epoch=b.epoch, pose=START)
        b.route = publish(b, legs=(Segment(0., -.8),), reason='search_heading')
        b.pose = (0., 0., 0.)
    for step in range(1, 5):
        b.tick(10. + step*.053, b.executor.last_pair)
    assert b.executor.last_pair == ((9, -9) if pivot else (24, 24))
    assert b.executor._acknowledged_route is b.route
    return b


@pytest.mark.parametrize('pivot', [False, True])
def test_equivalent_offer_keeps_original_pair_until_the_normal_refresh(pivot):
    b = at_constant_speed(pivot)
    old = b.route
    ack = b.executor.last_write
    sent = len(b.requests)
    newer = publish(b)
    assert newer is not old and replace(newer, revision=old.revision) == old
    for offset in (.06, .105, .16):
        b.tick(ack + offset, b.executor.last_pair)
        assert b.executor.last_write == ack and len(b.requests) == sent
        assert b.executor._acknowledged_route is old and b.planner._executing == old.revision
        assert b.last_command()['execution_expires_at'] == old.valid_until
    b.tick(ack + .212, b.executor.last_pair)
    assert len(b.requests) == sent + 1 and not b.requests[-1].stop
    assert b.executor._acknowledged_route is newer and b.planner._executing == newer.revision


def test_repeated_equivalent_offers_do_not_start_new_time_budget():
    b = at_constant_speed()
    deadline = b.route.valid_until
    for at in (10.29, 10.35, 10.43, 10.50, 10.65, 10.85):
        latest = publish(b)
        assert latest.valid_until == deadline
        b.tick(at, b.executor.last_pair)
        assert b.last_command()['execution_expires_at'] == deadline
        if at == 10.43:
            # A third equal offer must not restart the wire-refresh clock.
            assert b.executor._acknowledged_route is latest
    b.tick(deadline+.01, (0., 0.))
    assert b.last_command()['reason'] == 'route_expired' and b.requests[-1].stop


@pytest.mark.parametrize('change', ['route', 'shorter_lease', 'target', 'evidence_extended', 'restriction', 'operator_pause'])
def test_real_changes_still_reach_the_first_eligible_wire_tick(change):
    b = at_constant_speed()
    ack = b.executor.last_write
    if change == 'route':
        new = publish(b, legs=(Segment(.85, 0.),))
    elif change == 'shorter_lease':
        new = publish(b, deadline=b.route.valid_until-.10)
    elif change == 'evidence_extended':
        new = publish(b)
        environment, deadline = b.planner._route_evidence[new.revision]
        b.planner._route_evidence[new.revision] = (environment + .1, deadline + .1)
    elif change == 'target':
        new = publish(b, goal=replace(b.goal, evidence_at=b.goal.evidence_at+.02, cap=b.goal.cap+1))
    elif change == 'restriction':
        new = b.publish(legs=(), restrict=True)
    else:
        new = publish(b)
        b.hazard = 'gesture_paused'
    b.tick(ack+.07, b.executor.last_pair)
    if change in ('restriction', 'operator_pause'):
        assert b.requests[-1].stop and b.executor._acknowledged_route is None
    else:
        assert b.executor.last_write > ack and not b.requests[-1].stop
        assert b.executor._acknowledged_route is new


def test_one_rpm_braking_change_still_reaches_the_wire_during_identical_offer():
    b = at_constant_speed()
    b.tick(10.426, b.executor.last_pair)
    b.tick(10.635, b.executor.last_pair)
    assert b.executor.last_pair == (24, 24)
    sent = len(b.requests)
    publish(b)
    # Remaining lease now calls for 23 RPM. The old command is only 70 ms old.
    b.tick(10.705, b.executor.last_pair)
    assert len(b.requests) == sent+1
    assert (b.requests[-1].left_rpm, b.requests[-1].right_rpm) == (23, 23)
    assert b.executor._acknowledged_route is b.route
    # This real speed change on A cannot restart the original 200 ms clock.
    b.tick(10.845, b.executor.last_pair)
    assert b.executor._acknowledged_route is b.planner.latest()
