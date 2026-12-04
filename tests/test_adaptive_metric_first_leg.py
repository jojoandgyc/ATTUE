"""Low-speed first edges from the confirmed person's current station."""
from dataclasses import replace
import threading
from unittest.mock import patch

import pytest

from attue.planner import Pose, Segment
from attue.unified_continuation import RouteProgress
from attue.unified_execution import GlobalRoute
from attue.unified_routes import (
    UnifiedRoutePlanner, _MapHistory, _check_station_prefix, _near_goal_legs,
    _serves_first_edge, _solve, _supports_remaining_route,
)
from test_unified_routes import SCOPE, START, frame, goal, wait_for


def progress():
    return RouteProgress(None, START, 0, 0., 9.99, 0., 0., 0., 60., (0., 0., 0.), ('run', SCOPE))


def edge(g, view, history, *, advance=None):
    desired = _near_goal_legs(g, START)[0]
    return _check_station_prefix(
        g, advance or progress(), START, desired, view, history, 10., clearance=.10,
        retained_contact=None, sources=(), allow_extension=True)


def measured(at=9.98):
    return replace(frame(at=at), source_depth_valid=True)


@pytest.mark.parametrize(('kind', 'expected'), [
    ('clear', 1.6), ('far_obstacle', .8), ('closer_obstacle', .30),
    ('history_obstacle', .8), ('unknown_corridor', 1.6),
    ('outside_depth_grid', .30), ('wall_at_entry', None)])
def test_length_depends_on_actual_depth_and_history(kind, expected):
    view, archived = measured(), measured(9.92)
    if kind == 'far_obstacle':
        view.cells[50, 42] = 1  # x=2.2 beyond the near entry and the 80 cm prefix.
    elif kind == 'closer_obstacle':
        view.cells[50, 37] = 1
    elif kind == 'history_obstacle':
        archived.cells[50, 42] = 1
    elif kind == 'unknown_corridor':
        view.cells[:] = -1
        view.cells[10, 65] = 0  # Only a return away from the driving corridor.
    elif kind == 'outside_depth_grid':
        view = replace(view, cells=view.cells[:, :37])
    elif kind == 'wall_at_entry':
        view.cells[50, 33] = 1
    geom = _MapHistory(.1).update(archived, SCOPE, 1)
    leg, reason, hit = edge(goal(xy=(2., 0.)), view, geom)
    if expected is None:
        assert leg is None and reason == 'near_route_obstructed' and hit is not None
    else:
        assert leg == Segment(expected, 0.) and reason == 'verified'
    if kind == 'unknown_corridor':
        assert view.cells[50, 35] == -1


@pytest.mark.parametrize(('mode', 'xy', 'evidence', 'value'), [
    ('follow', (1.28, 0.), 'metric', 1.28),
    ('follow', (.52, 0.), 'metric', .52),
    ('follow', (2., 0.), 'provisional_range', .30),
    ('follow', (2., 0.), 'last_metric_course', .30),
    ('follow', (-1., 0.), 'metric', -.30),
    ('search', (0., 0.), 'metric', 0.),
])
def test_station_limits_and_nonmetric_actions(mode, xy, evidence, value):
    g = replace(goal(kind=mode, xy=xy), evidence_kind=evidence, heading=.6 if mode=='search' else 0.)
    view = measured()
    geom = _MapHistory(.1).update(view, SCOPE, 1)
    leg, _, _ = edge(g, view, geom)
    assert leg.distance == pytest.approx(value)
    if mode == 'search':
        assert leg.angle == pytest.approx(.25)


def test_closer_updated_station_cannot_authorize_overshooting_old_extended_edge():
    g = goal(xy=(1.35, 0.))
    route = GlobalRoute('run', SCOPE, 2, 1, START, (Segment(1.35, 0.),), 10.5,
                        'follow', 'global_first_leg', source_goal=g)
    closer = replace(goal(at=10.04, xy=(1.20, 0.)), cap=101)
    assert not _supports_remaining_route(route, closer, Pose(.08, 0., 0.))
    assert not _serves_first_edge(route.segments[0], _near_goal_legs(closer, START)[0], .1)


@pytest.mark.parametrize('wheel_source', ['measured', 'acknowledged'])
def test_extended_edge_must_hold_both_stopping_envelopes(wheel_source):
    view = measured()
    geom = _MapHistory(.1).update(view, SCOPE, 1)
    wheels = progress()
    velocity = 100. * .816814 / 60.
    if wheel_source == 'measured':
        wheels = replace(wheels, velocity=velocity, peak_rpm=100.)
    else:
        wheels = replace(wheels, acknowledged_motion=(velocity, 0., 100.))
    seg, why, _ = edge(goal(xy=(1.28, 0.)), view, geom, advance=wheels)
    assert seg is None and why == 'insufficient_braking_distance'


def test_only_global_worker_publishes_long_first_edge_while_tail_is_busy():
    entered, release = threading.Event(), threading.Event()
    published = []
    planner = UnifiedRoutePlanner(lambda r: published.append((threading.current_thread().name,r)), clock=lambda: 10.)
    def solving(*args, **kwargs):
        entered.set()
        assert release.wait(4.)
        return _solve(*args, **kwargs)
    with patch('attue.unified_routes._solve', solving):
        planner.start()
        try:
            planner.submit(goal(xy=(1.28,0.)), measured(9.90), session_id='run', epoch=SCOPE, pose=START)
            assert entered.wait(2.)
            planner.set_motion(progress())
            planner.submit_near_map(measured(), epoch=SCOPE)
            wait_for(lambda: planner.latest() is not None)
            assert published[0][0] == 'attue-route-publication'
            assert published[0][1].reason == 'global_first_leg'
            assert published[0][1].segments == (Segment(1.28,0.),)
        finally:
            release.set()
            planner.close()
