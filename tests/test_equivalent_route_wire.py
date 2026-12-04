"""An identical offer can wait while the original acknowledged route remains executable."""
from dataclasses import replace

import pytest

from attue.planner import Pose, Segment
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


def test_remapped_search_pivot_retains_its_ack_and_stops_on_the_next_restriction():
    b = at_constant_speed(pivot=True)
    old = b.route
    ack = b.executor.last_write
    sent = len(b.requests)
    # The remapped pivot starts 1.8 mm away and 0.07 rad further along,
    # exactly as in CAP821. Both terminate at the same absolute heading.
    b.pose = (.0004, -.0018, -.10)
    successor = publish(b, start=Pose(.0003, -.00177, -.07),
                        legs=(Segment(0., -.73),), map_rev=old.map_revision+1)
    b.tick(ack+.068, (8., -7.))
    assert len(b.requests) == sent and b.executor.last_write == ack
    assert b.executor._acknowledged_route is old and b.planner._executing == old.revision
    assert b.last_command()['execution_id'] == old.revision < successor.revision
    b.publish(legs=(), restrict=True)
    b.tick(ack+.116, (8., -7.))
    assert len(b.requests) == sent+1 and b.requests[-1].stop


def test_restriction_published_during_review_stops_in_this_tick(monkeypatch):
    b = at_constant_speed(pivot=True)
    old = b.route
    ack = b.executor.last_write
    sent = len(b.requests)
    b.pose = (.0004, -.0018, -.10)
    publish(b, start=Pose(.0003, -.00177, -.07),
            legs=(Segment(0., -.73),), map_rev=old.map_revision+1)
    original = b.executor.follower.can_keep_equivalent_offer

    def review(*args, **kwargs):
        assert original(*args, **kwargs)
        b.publish(legs=(), restrict=True)
        return True

    monkeypatch.setattr(b.executor.follower, 'can_keep_equivalent_offer', review)
    b.tick(ack+.068, (8., -7.))
    assert len(b.requests) == sent+1 and b.requests[-1].stop


@pytest.mark.parametrize('change', ['heading', 'axle', 'reversal', 'coasting', 'braking', 'source', 'restriction'])
def test_different_or_unreachable_pivot_is_considered_immediately(change):
    b = at_constant_speed(pivot=True)
    old = b.route
    ack = b.executor.last_write
    b.pose = (.0004, -.0018, -.10)
    start = Pose(.0003 if change != 'axle' else .13, -.00177, -.07)
    angle = {'heading': -.81, 'reversal': .73}.get(change, -.73)
    goal = replace(b.goal, cap=b.goal.cap+1) if change == 'source' else b.goal
    new = publish(b, goal=goal, start=start, legs=(Segment(0., angle),), map_rev=old.map_revision+1,
                  restrict=change == 'restriction')
    wheels = (8., -7.)
    if change == 'coasting':
        wheels = (11., 5.)
    if change == 'braking':
        wheels = (60., -60.)
    assert not b.executor.follower.can_keep_equivalent_offer(
        new, old, ack+.068, b.executor._execution_deadline, pose=Pose(*b.pose),
        measured=wheels, pair=b.executor.last_pair)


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
