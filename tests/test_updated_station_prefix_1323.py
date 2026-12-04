"""A new sighting can bring the same station just inside the end of a checked approach."""
from dataclasses import replace
from unittest.mock import patch

import pytest

from attue.planner import Segment
from attue.unified_continuation import continuation_deadline
from attue.unified_routes import (
    UnifiedRoutePlanner, _LocalCandidate, _MapHistory, _serves_first_edge, _trim_for_new_station,
    pending_route_contact,
)
from test_adaptive_metric_first_leg import edge, measured, progress
from test_unified_routes import SCOPE, START, goal


def test_1709_1714_keeps_the_checked_curvature_without_crossing_the_new_endpoint():
    original = Segment(1.5758122823, .1962509848)
    desired = Segment(1.5711752713, .1944312523)
    g = goal()
    new = replace(g, evidence_at=g.evidence_at+.167)
    assert not _serves_first_edge(original, desired, .1)
    clipped = _trim_for_new_station(original, (desired,), g, new, .1)
    assert clipped.distance == desired.distance
    assert clipped.angle/clipped.distance == pytest.approx(original.angle/original.distance)
    assert _serves_first_edge(clipped, desired, .1)
    for other in (replace(new, identity=(1, 2, 4)), replace(new, evidence_kind='provisional_range'), g):
        assert _trim_for_new_station(original, (desired,), g, other, .1) is None
    for other_leg in (Segment(1.57, -.20), Segment(0., .6), Segment(-.35, 0.)):
        assert _trim_for_new_station(original, (other_leg,), g, new, .1) is None


@pytest.mark.parametrize('timing', ['before', 'during'])
@pytest.mark.parametrize('change', ['clear', 'obstructed', 'unobserved', 'insufficient_braking'])
def test_single_publisher_rechecks_shortened_endpoint_and_current_brakes(timing, change):
    now = [10.]
    routes, trace = [], []
    p = UnifiedRoutePlanner(routes.append, clock=lambda: now[0], trace=lambda _, **data: trace.append(data))
    w, view = progress(), measured()
    g = goal(xy=(1.5758, 0.))
    new = replace(goal(at=10.01, xy=(1.5711, 0.)), cap=101)
    if change == 'unobserved':
        # Only the front of the original endpoint sees free space at x=2.5.
        view.cells[:] = -1
        view.cells[50, 45] = 0
        new = replace(new, station_xy=(1.36, 0.))
    geom = _MapHistory(.1).update(view, SCOPE, 1)
    p.submit(g, None, session_id='run', epoch=SCOPE, pose=START)
    p.set_motion(w)
    p._geometry = geom
    p.submit_near_map(view, epoch=SCOPE)
    leg, _, _ = edge(g, view, geom)
    assert leg == Segment(1.5758, 0.)
    c = _LocalCandidate(p._input, view, START, leg, continuation_deadline(view,w,g)[0],
                        p._fence,w,geom,.1,None)
    applied = []

    def change_goal():
        if applied:
            return
        applied.append(True)
        now[0] = 10.02
        p.submit(new, None, session_id='run', epoch=SCOPE, pose=START)
        if change == 'obstructed':
            blocker = measured(10.01)
            blocker.cells[50, 42] = 1
            p.submit_near_map(blocker, epoch=SCOPE)
        elif change == 'insufficient_braking':
            p.set_motion(replace(w, feedback_at=10.01, velocity=1.4, peak_rpm=100.))

    if timing == 'before':
        change_goal()

    def during(*args, **kwargs):
        change_goal()
        return pending_route_contact(*args, **kwargs)

    with patch('attue.unified_routes.pending_route_contact', side_effect=during):
        accepted = p._offer_first_leg(c)
    assert accepted is (change in ('clear', 'unobserved'))
    if accepted:
        assert len(routes) == 1 and routes[0].segments == (Segment(new.station_xy[0], 0.),)
        assert routes[0].source_cap == 101
        offers = [r for r in trace if r.get('phase') == 'first_leg_published']
        assert len(offers) == 1 and offers[0]['station_trimmed']
        assert offers[0]['station_trimmed_at_commit'] == (timing == 'during')
        assert not any(r.get('reason') == 'station_shortened_during_check' for r in trace)
    else:
        assert not routes


@pytest.mark.parametrize('case', ['late', 'wheels_moving', 'nonzero_ack'])
def test_shorter_station_during_review_cannot_reuse_late_or_moving_stop_envelope(case):
    now = [10.]
    routes = []
    p = UnifiedRoutePlanner(routes.append, clock=lambda: now[0])
    g, w, view = goal(xy=(1.302, 0.)), progress(), measured()
    if case == 'wheels_moving':
        w = replace(w, velocity=.10, peak_rpm=8.)
    if case == 'nonzero_ack':
        w = replace(w, acknowledged_motion=(.10, 0., 8.))
    geom = _MapHistory(.1).update(view, SCOPE, 1)
    p.submit(g, None, session_id='run', epoch=SCOPE, pose=START)
    p.set_motion(w)
    p._geometry = geom
    p.submit_near_map(view, epoch=SCOPE)
    leg, _, _ = edge(g, view, geom, advance=w)
    assert leg == Segment(1.302, 0.)
    c = _LocalCandidate(p._input, view, START, leg, continuation_deadline(view,w,g)[0],
                        p._fence,w,geom,.1,None)
    new = replace(goal(at=10.05, xy=(1.300, 0.)), cap=101)

    def during(*args, **kwargs):
        now[0] = 10.55 if case == 'late' else 10.05
        p.submit(new, None, session_id='run', epoch=SCOPE, pose=START)
        p.set_motion(replace(w, feedback_at=now[0]))
        return pending_route_contact(*args, **kwargs)

    with patch('attue.unified_routes.pending_route_contact', side_effect=during):
        result = p._commit_first_leg(c, 10.)
    expected = 'insufficient_braking_time' if case == 'late' else 'station_shortened_during_check'
    assert result == expected
    assert not routes
