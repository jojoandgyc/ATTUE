from dataclasses import replace
from unittest.mock import patch

import pytest

from attue.planner import Segment
from attue.unified_continuation import continuation_deadline
from attue.unified_routes import (
    UnifiedRoutePlanner, _LocalCandidate, _MapHistory, _near_goal_legs, _serves_first_edge,
    pending_route_contact,
)
from test_adaptive_metric_first_leg import measured, progress
from test_unified_routes import SCOPE, START, goal


def station(arc, stamp, cap):
    end = arc.advance(START)
    return replace(goal(at=stamp, xy=(end.x, end.y)), heading=end.yaw, cap=cap)


@pytest.mark.parametrize('timing', ['before', 'during'])
@pytest.mark.parametrize('case', ['clear', 'obstacle', 'reverse', 'different_person', 'provisional', 'full_brake'])
def test_updated_forward_station_can_use_only_its_rechecked_shared_entry(timing, case):
    now, published = [10.], []
    planner = UnifiedRoutePlanner(published.append, clock=lambda: now[0])
    view = measured()
    history = _MapHistory(.1).update(view, SCOPE, 1)
    old_edge = Segment(1.6, .11202859)
    g = station(old_edge, 9.98, 1727)
    newer = station(Segment(1.745, .104), 10.01, 1742)
    w = replace(progress(), velocity=.0204, yaw_rate=.0274, peak_rpm=2.)
    if case == 'reverse':
        newer = station(Segment(-.1, 0.), 10.01, 1742)
    if case == 'different_person':
        newer = replace(newer, identity=(1, 1, 2))
    if case == 'provisional':
        newer = replace(newer, evidence_kind='provisional_range')
    planner.submit(g, None, session_id='run', epoch=SCOPE, pose=START)
    planner.set_motion(w)
    planner._geometry = history
    planner.submit_near_map(view, epoch=SCOPE)
    c = _LocalCandidate(planner._input, view, START, old_edge, continuation_deadline(view,w,g)[0],
                        planner._fence, w, history, .1, None)
    applied = []

    def update():
        if applied:
            return
        applied.append(True)
        now[0] = 10.02
        planner.submit(newer, None, session_id='run', epoch=SCOPE, pose=START)
        if case == 'obstacle':
            blocker = measured(10.01)
            blocker.cells[50, 32] = 1  # Inside the swept first 30 cm.
            planner.submit_near_map(blocker, epoch=SCOPE)
        if case == 'full_brake':
            planner.set_motion(replace(w, feedback_at=10.01, velocity=1.4, peak_rpm=100.))

    if timing == 'before':
        update()

    def during(*args, **kwargs):
        update()
        return pending_route_contact(*args, **kwargs)

    with patch('attue.unified_routes.pending_route_contact', side_effect=during):
        ok = planner._offer_first_leg(c)
    assert ok is (case == 'clear')
    if not ok:
        assert not published
        return
    desired = _near_goal_legs(newer, START)[0]
    assert not _serves_first_edge(old_edge, desired, .1)
    assert len(published) == 1 and published[0].source_cap == 1742
    entry, = published[0].segments
    assert entry.distance == pytest.approx(.30)
    assert entry.angle == pytest.approx(old_edge.angle * .30 / 1.6)
    assert _serves_first_edge(entry, desired, .1)
    assert published[0].valid_until == pytest.approx(view.stamp + .75)
