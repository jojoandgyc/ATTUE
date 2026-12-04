from dataclasses import replace
import math

import numpy as np
import pytest

from attue.planner import Pose, Segment
from attue.unified_continuation import NearContact
from attue.unified_routes import (
    RouteMap, _Geometry, _MeasuredGrid, _camera_sight, _clear_prefix, _follow_bypass, _path_clear,
    _side_station, _solve, _to_point,
)
from test_unified_routes import goal


START = Pose(.5327202751, -.1048932532, .4216979740)
TARGET = replace(goal(), target_xy=(4.1765081005, .7267094969),
                 station_xy=(1.8158218268, .2940892046), heading=.1812492042)


def geometry(*, with_side_obstacle=False):
    # CAP344. Three occupied world squares overlap the ideal arc. An additional
    # measured obstacle on the other side can also block a modest steering change.
    cells = np.zeros((320, 320), np.int8)
    if with_side_obstacle:
        cells[186, 186] = 1
    direction = _MeasuredGrid.from_cells(cells == 1, .05)
    cells[165:168, 190] = 1
    return _Geometry(cells, (-7.5, -8.15), .05, _MeasuredGrid.from_cells(cells == 1, .05),
                     44, 10., direction_grid=direction)


def check_arrival(grid, legs):
    assert _path_clear(grid, START, legs)
    pose = START
    for leg in legs:
        pose = leg.advance(pose)
    assert _camera_sight(TARGET, pose) == pytest.approx((0., 1.4), abs=.01)


def test_sparse_history_chooses_continuous_checked_curve_to_following_distance():
    grid = geometry()
    ideal = _to_point(START, TARGET.station_xy, TARGET.heading, reverse=True, stop=.08, align=.08)
    assert not _path_clear(grid, START, ideal)
    baseline = _solve(TARGET, START, replace(grid, direction_grid=None), ())[0]
    assert baseline[0].distance == 0. and abs(baseline[0].angle) > math.radians(30.)
    legs, reason, _ = _solve(TARGET, START, grid, ())
    assert reason == 'follow_station'
    assert legs[0].distance >= .29 and abs(legs[0].angle) < math.radians(15.)
    assert legs[1].distance > 1.
    check_arrival(grid, legs)


def test_safe_prefix_includes_complete_exit_and_does_not_shrink_to_repeated_steps():
    grid = geometry(with_side_obstacle=True)
    legs, _, _ = _solve(TARGET, START, grid, ())
    assert .15 <= legs[0].distance < .22 and abs(legs[0].angle) < math.radians(3.)
    assert legs[1].distance == 0. and legs[2].distance > 1.
    check_arrival(grid, legs)
    # No new depth: at the end of the first arc the turn and departure
    # are still available, even if the planner is asked to solve again.
    after = legs[0].advance(START)
    onward, _, _ = _solve(TARGET, after, grid, ())
    assert onward[0].distance == 0. and onward[1].distance > 1.
    assert _path_clear(grid, after, onward)


@pytest.mark.parametrize('source', ['independent_static', 'retained_contact'])
def test_independent_occupancy_on_direct_path_uses_ordinary_checked_detour(source):
    grid = geometry()
    if source == 'independent_static':
        grid = replace(grid, direction_grid=grid.grid)
    else:
        frame = RouteMap(grid.cells, grid.origin, grid.resolution, (0., 0., 0.), 10., 42,
                         static=grid.cells)
        grid = replace(grid, retained_contact=NearContact.measured(frame, 166, 190))
    plan = _solve(TARGET, START, grid, ())
    assert plan == _solve(TARGET, START, replace(grid, direction_grid=None), ())
    assert plan[0][0].distance == 0.
    check_arrival(grid, plan[0])


@pytest.mark.parametrize('side', [-1, 1])
def test_symmetric_straight_course_prefers_measured_rotation_when_both_arcs_fit(side):
    cells = np.zeros((161, 180), np.int8)
    direction = _MeasuredGrid.from_cells(cells == 1, .05)
    cells[80, 77] = 1  # centred on the axis, 2.875 m forward
    grid = _Geometry(cells, (-1., -4.025), .05, _MeasuredGrid.from_cells(cells == 1, .05),
                     1, 10., clearance=.03, direction_grid=direction)
    start = Pose(0., 0., 0.)
    target = replace(TARGET, target_xy=(5.4, 0.), station_xy=(3., 0.), heading=0.)
    stations = [(target.station_xy, target.heading)]
    direct = _to_point(start, *stations[0])
    prefix, clear = _clear_prefix(grid, start, direct)
    assert not clear
    # The selected fallback turns against current rotation. Both smaller
    # rolling alternatives avoid the measured square and reach a station.
    pivot, departure = Segment(0., -side*.9), Segment(2., 0.)
    end = departure.advance(pivot.advance(start))
    bypass = (pivot, departure, *_to_point(end, *_side_station(target, side*.175)))
    assert _path_clear(grid, start, bypass)
    for sign in (-1, 1):
        lead = Segment(.30, sign*.175)
        tail = _to_point(lead.advance(start), *_side_station(target, -sign*.175))
        assert _path_clear(grid, start, (lead, *tail))
    legs = _follow_bypass(grid, start, target, bypass, side*.15, None, direct, prefix, stations)
    assert legs[0].distance > 0. and side * legs[0].angle > 0.
    assert _path_clear(grid, start, legs)
