from dataclasses import replace
import math
from threading import Event

import numpy as np
import pytest

from attue.planner import Pose, Segment
from attue.swept_geometry import braking_horizon
from attue.unified_continuation import NearContact, RouteProgress
from attue.unified_routes import RouteMap, UnifiedRoutePlanner, _Geometry, _MeasuredGrid, _camera_sight, _clear_prefix, _solve, _to_point, _unsupported_follow_turn
from attue.unified_world import UnifiedWorld
from test_unified_routes import SCOPE, START, frame, goal, wait_for


def test_cap853_partial_side_turn_requires_an_exit_before_publication():
    # Reproduce revision 137 with the only two measured cells needed to reject
    # the direct arc and truncate the alternate station's 44.7-degree turn.
    start = Pose(6.83570927, -.41761424, 1.06060616)
    follow = replace(goal(), target_xy=(8.22163699, 2.47708016),
                     station_xy=(7.20502298, .30302957), heading=1.13339247)
    world = np.zeros((240, 240), dtype=np.int8)
    world[177, 177] = 1
    near = np.zeros((80, 80), dtype=np.int8)
    near[77, 35] = 1
    view = RouteMap(near, (-.5, -4.), .05, (6.76502105, -.35467666, .84200322),
                    10., 825, static=near)
    geometry = _Geometry(world, (-1.2, -8.4), .05, _MeasuredGrid.from_cells(world == 1, .05),
                         64, 10.).for_solve(start, NearContact.measured(view, 77, 35), 10.2)
    direct = _to_point(start, follow.station_xy, follow.heading, reverse=True, stop=.08, align=.08)
    assert not _clear_prefix(geometry, start, direct)[1]
    checked, all_clear = _clear_prefix(geometry, start, (Segment(0., -.7809), Segment(2.09, 0.)))
    assert not all_clear and len(checked) == 1
    assert checked[0].distance == 0. and checked[0].angle < -.4

    offered = []
    legs, reason, _ = _solve(follow, start, geometry, (), publish_prefix=offered.append,
                             interrupted=lambda: True)
    assert not offered
    assert not legs and reason == 'no_reachable_route'


def test_person_to_left_checked_right_bypass_is_still_selected():
    cells = np.zeros((100, 100), np.int8)
    cells[45, 47] = 1
    geometry = _Geometry(cells, (-1., -2.), .05, _MeasuredGrid.from_cells(cells == 1, .05), 1, 10.)
    target = (3.2, .2)
    station, heading = UnifiedWorld(None)._station((0., 0., 0.), target, visible=True)
    follow = replace(goal(), target_xy=target, station_xy=station, heading=heading)
    legs, reason, _ = _solve(follow, START, geometry, ())
    assert reason == 'follow_station'
    assert legs[0].distance == 0. and legs[0].angle < 0.
    assert legs[1].distance > 1.
    assert _clear_prefix(geometry, START, legs) == (legs, True)
    end = START
    for leg in legs:
        end = leg.advance(end)
    angle, distance = _camera_sight(follow, end)
    assert angle == pytest.approx(0., abs=1.e-6)
    assert distance == pytest.approx(1.4)


def test_cap344_checked_bypass_preserves_camera_bearing_during_departure():
    # Two historical cells suffice to reproduce the recorded blocked direct
    # route. Treat both as real obstacles even if depth cleaning is disabled.
    cells = np.zeros((320, 320), np.int8)
    cells[166:168, 190] = 1
    geometry = _Geometry(cells, (-7.5, -8.15), .05, _MeasuredGrid.from_cells(cells == 1, .05), 44, 10.)
    start = Pose(.5327202751, -.1048932532, .4216979740)
    follow = replace(goal(), target_xy=(4.1765081005, .7267094969),
                     station_xy=(1.8158218268, .2940892046), heading=.1812492042)
    direct = _to_point(start, follow.station_xy, follow.heading, reverse=True, stop=.08, align=.08)
    assert not _clear_prefix(geometry, start, direct)[1]
    original = (Segment(0., -.8707331869), Segment(2.3498902562, 0.), Segment(0., 1.3302844172))
    assert _clear_prefix(geometry, start, original)[1]
    half_fov = math.radians(42.7)  # 1280 x 720 Gemini field calibration
    assert _camera_sight(follow, original[0].advance(start))[0] > half_fov
    legs, reason, _ = _solve(follow, start, geometry, ())
    assert reason == 'follow_station' and _clear_prefix(geometry, start, legs)[1]
    pivot, departure, alignment = legs
    after = pivot.advance(start)
    assert pivot.distance == 0. and original[0].angle < pivot.angle < 0.
    assert departure.distance > 1.
    assert _camera_sight(follow, after)[0] < half_fov
    assert _camera_sight(follow, departure.advance(after, .30/departure.distance))[0] < half_fov
    assert sum(abs(leg.angle) for leg in legs) < sum(abs(leg.angle) for leg in original)
    end = alignment.advance(departure.advance(after))
    assert _camera_sight(follow, end) == pytest.approx((0., 1.4), abs=.01)


@pytest.mark.parametrize('coast_yaw', [-.18, .18])
def test_equivalent_bypasses_prefer_the_direction_of_measured_rotation(coast_yaw):
    cells = np.zeros((120, 140), np.int8)
    cells[59:61, 69] = 1
    geometry = _Geometry(cells, (-2., -3.), .05, _MeasuredGrid.from_cells(cells == 1, .05), 1, 10.)
    person = (3.67, 0.)
    station, heading = UnifiedWorld(None)._station((0., 0., 0.), person, visible=True)
    follow = replace(goal(), target_xy=person, station_xy=station, heading=heading)
    legs, reason, _ = _solve(follow, START, geometry, (), coast_yaw=coast_yaw)
    assert reason == 'follow_station' and _clear_prefix(geometry, START, legs)[1]
    assert legs[0].distance == 0. and legs[0].angle * coast_yaw > 0.
    assert legs[1].distance > 1.


@pytest.mark.parametrize('age, session, fresh', [(.10, 'test', True), (.20, 'test', False), (.10, 'other', False)])
def test_global_solve_receives_recent_rotation_for_its_own_session(monkeypatch, age, session, fresh):
    planner = UnifiedRoutePlanner(clock=lambda: 10.2)
    captured = []

    def observe(*args, **kwargs):
        captured.append(kwargs['coast_yaw'])
        return _solve(*args, **kwargs)

    monkeypatch.setattr('attue.unified_routes._solve', observe)
    planner.submit(goal(), frame(), session_id='test', epoch=SCOPE, pose=START)
    planner.set_motion(RouteProgress(None, START, 0, 0., 10.2-age, 0., -.5, 12., 100.,
                                     scope=(session, SCOPE)))
    planner.start()
    try:
        wait_for(lambda: bool(captured))
        assert captured[0] == pytest.approx(-.5 * braking_horizon(12., 100.) if fresh else 0.)
    finally:
        planner.close()


def test_turn_away_needs_useful_travel_before_another_maneuver():
    follow = replace(goal(), target_xy=(3.2, .2))
    turn = Segment(0., -.5)
    back = Segment(-.4, 0.)
    short = Segment(.05, 0.)
    long = Segment(.4, 0.)
    for tail in [(short,), (back,), (back, long), (short, Segment(0., .5), long)]:
        assert _unsupported_follow_turn(follow, START, (turn, *tail))
    assert not _unsupported_follow_turn(follow, START, (turn, short, short))
    reverse_goal = replace(follow, target_xy=(1.6, .2), station_xy=(-.8, .2))
    assert not _unsupported_follow_turn(reverse_goal, START, (turn, back))


@pytest.mark.parametrize('side', [-1, 1])
def test_new_contact_removing_exit_retires_bypass_but_late_offer_does_not(side):
    planner = UnifiedRoutePlanner(clock=lambda: 10.1)
    follow = replace(goal(), target_xy=(3.2, side*.2))
    planner.submit(follow, None, session_id='test', epoch=SCOPE, pose=START)
    turning = Segment(0., -side*.5)
    departure = Segment(.4, 0.)
    data = planner._input
    assert planner._publish(data, (turning, departure), START, 'obstacle_detour', 11., 1)
    bypass = planner.latest()
    assert not planner._publish(data, (turning,), START, 'global_first_leg', 10.9, 1)
    assert planner.latest() is bypass
    assert planner._publish(data, (turning,), START, 'measured_route_limit', 11., 2,
                            restrict=True, basis=bypass)
    assert not planner.latest().segments
    assert planner.latest().restriction_revision > bypass.revision


@pytest.mark.parametrize('mode,angle', [('follow', .05), ('align', -.5), ('search', -.5)])
def test_standalone_turn_toward_person_and_explicit_heading_objectives(mode, angle):
    planner = UnifiedRoutePlanner(clock=lambda: 10.1)
    objective = replace(goal(), mode=mode, target_xy=(3.2, .2))
    planner.submit(objective, None, session_id='test', epoch=SCOPE, pose=START)
    turn = Segment(0., angle)
    assert planner._publish(planner._input, (turn,), START, 'measured_route_limit', 11., 1)
    assert planner.latest().segments == (turn,)


def test_rejected_late_turn_waits_for_changed_input_and_can_then_publish(monkeypatch):
    rejected, retried_unchanged = Event(), Event()
    solved = []
    turn = Segment(0., -.3)
    bypass = (turn, Segment(.6, 0.))

    def solve(objective, pose, geometry, visited, **kwargs):
        if objective.cap in solved:
            retried_unchanged.set()
        solved.append(objective.cap)
        # First the publisher receives only a truncated turn. A later input
        # provides the checked translational exit from the same turn.
        if objective.cap == 100:
            return (turn,), 'measured_route_limit', None
        return bypass, 'obstacle_detour', None

    def trace(name, **fields):
        if fields.get('phase') == 'discarded' and fields.get('reason') == 'turn_has_no_checked_departure':
            rejected.set()

    monkeypatch.setattr('attue.unified_routes._solve', solve)
    planner = UnifiedRoutePlanner(trace=trace, clock=lambda: 10.2)
    scope = dict(session_id='test', epoch=SCOPE, pose=START)
    planner.start()
    try:
        planner.submit(goal(), frame(), **scope)
        assert rejected.wait(2.)
        assert not retried_unchanged.wait(.1)
        planner.submit(replace(goal(at=10.1), cap=101), None, **scope)
        wait_for(lambda: planner.latest() is not None and planner.latest().segments == bypass)
        assert solved == [100, 101]
    finally:
        planner.close()
