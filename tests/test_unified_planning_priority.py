from dataclasses import replace
import math
import threading
from unittest.mock import patch

import numpy as np
import pytest

from attue.planner import Segment
from attue.unified_execution import GlobalRoute
from attue.unified_routes import (
    RouteMap, UnifiedRoutePlanner, _MapHistory, _approach_before_side_turn, _clear_prefix, _near_goal_legs,
    _path_clear, _solve, _supports_remaining_route, _to_point,
)
from attue.unified_world import UnifiedWorld
from test_unified_routes import SCOPE, START, frame, goal, wait_for


def test_reachable_alternate_station_is_checked_before_any_detour():
    source = frame()
    # A measured obstacle blocks the first station without blocking the ring.
    source.cells[50, 55] = 1
    geometry = _MapHistory(source.resolution).update(source, SCOPE, 1)
    target = replace(goal(xy=(4., 0.)), target_xy=(6.4, 0.))
    assert not _clear_prefix(geometry, START, (Segment(4., 0.),))[1]

    with patch("attue.unified_routes._detour") as detour:
        legs, reason, _ = _solve(target, START, geometry, ())

    detour.assert_not_called()
    assert reason == "follow_station"
    assert _clear_prefix(geometry, START, legs)[1]
    end = START
    for leg in legs:
        end = leg.advance(end)
    assert math.dist((end.x, end.y), target.target_xy) == pytest.approx(2.4)
    assert end.yaw == pytest.approx(math.atan2(-end.y, 6.4-end.x))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('contact_x, forward_lead', [(1.60, True), (1.45, False)])
def test_approach_before_side_turn_preserves_a_checked_exit(side, contact_x, forward_lead):
    target = (3.67, side * .05)
    station, heading = UnifiedWorld(None)._station((0., 0., 0.), target, visible=True)
    follow = replace(goal(), target_xy=target, station_xy=station, heading=heading)
    cells = np.zeros((120, 140), dtype=np.int8)
    cells[60, math.floor((contact_x + 2.) / .05)] = 1
    source = RouteMap(cells, (-2., -3.), .05, (0., 0., 0.), 10., 462)
    geometry = _MapHistory(.05).update(source, SCOPE, 1)
    nominal, clear = _clear_prefix(geometry, START, _near_goal_legs(follow, START))
    assert not clear and nominal[0].distance > .15

    legs, reason, _ = _solve(follow, START, geometry, ())
    assert reason == 'follow_station' and _path_clear(geometry, START, legs)
    end = START
    for leg in legs:
        end = leg.advance(end)
    # The side station must still face the person at the requested camera standoff.
    target_yaw = math.atan2(target[1]-end.y, target[0]-end.x)
    assert end.yaw == pytest.approx(target_yaw)
    assert math.dist((end.x, end.y), target) == pytest.approx(2.4, abs=.002)
    if forward_lead:
        assert legs[0].distance == pytest.approx(.30)
        assert abs(legs[0].angle) < math.radians(2.)
    else:
        # The untrimmed clear prefix leads too close to the obstacle to swing
        # the vehicle's nose. Moving into it would lose this side station.
        join = nominal[0].advance(START)
        blocked_exit = _to_point(join, (end.x, end.y), end.yaw, reverse=True, stop=.08, align=.08)
        assert not _path_clear(geometry, join, blocked_exit)
        assert legs[0].distance == 0. and abs(legs[0].angle) > math.radians(30.)


@pytest.mark.parametrize('camera_xy', [(1., -.3), (0., 0.)])
def test_clear_approach_before_pivot_depends_on_route_progress(camera_xy):
    geometry = _MapHistory(.1).update(frame(), SCOPE, 1)
    target = replace(goal(), target_xy=(3., 1.03), camera_xy=camera_xy)
    turn = math.radians(42.)
    alternate = (Segment(0., turn), Segment(1.4, 0.))
    end = alternate[1].advance(alternate[0].advance(START))
    route = dict(ideal_prefix=(Segment(.25, .15),), alternate=alternate, xy=(end.x, end.y), heading=end.yaw)

    # The pivot improves the camera bearing in only one of the two mounts.
    # Both can make the same forward progress and still reach the checked exit.
    chosen = _approach_before_side_turn(geometry, START, target, **route)
    assert chosen[0] == route['ideal_prefix'][0]
    assert _path_clear(geometry, START, chosen)
    actual = START
    for leg in chosen:
        actual = leg.advance(actual)
    assert (actual.x, actual.y, actual.yaw) == pytest.approx((end.x, end.y, end.yaw))


def test_local_hint_can_accelerate_a_complete_globally_checked_solution():
    source = frame()
    source.cells[49, 36:38] = 1
    geometry = _MapHistory(source.resolution).update(source, SCOPE, 1)
    target = replace(goal(xy=(3., 0.)), target_xy=(5.4, 0.))
    seed = Segment(.30, -.25)
    with patch("attue.unified_routes._detour", return_value=()) as detour:
        unseeded = _solve(target, START, geometry, ())
        assert unseeded[1] == "measured_route_limit" and detour.called
        detour.reset_mock()
        legs, reason, _ = _solve(target, START, geometry, (), local_candidate=seed)
        detour.assert_not_called()
    assert reason == "follow_station" and legs[0] == seed and len(legs) > 1
    assert _clear_prefix(geometry, START, legs) == (legs, True)
    end = START
    for leg in legs:
        end = leg.advance(end)
    assert math.dist((end.x, end.y), target.target_xy) == pytest.approx(2.4)


def test_blocked_local_hint_cannot_override_a_global_map_contact():
    source = frame(wall=True)
    geometry = _MapHistory(source.resolution).update(source, SCOPE, 1)
    seed = Segment(4., 0.)
    assert not geometry.safe(START, seed)
    legs, reason, _ = _solve(goal(xy=(4., 0.)), START, geometry, (), local_candidate=seed)
    assert reason == "obstacle_detour" and legs
    assert _clear_prefix(geometry, START, legs) == (legs, True)


@pytest.mark.parametrize("distance", [1., -1.])
def test_same_person_continuing_along_straight_route_preserves_its_existing_endpoint(distance):
    source = goal(xy=(distance, 0.))
    route = GlobalRoute("run", SCOPE, 7, 3, START, (Segment(distance, 0.),), 11., source_goal=source)
    newer = replace(source, evidence_at=10.4, station_xy=(distance*1.6, 0.))
    assert _supports_remaining_route(route, newer, START)
    assert not _supports_remaining_route(route, replace(newer, station_xy=(distance*.5, 0.)), START)
    assert not _supports_remaining_route(route, replace(newer, station_xy=(distance*1.6, .5)), START)
    assert not _supports_remaining_route(route, replace(newer, identity=(5, 9, 12)), START)
    assert not _supports_remaining_route(replace(route, segments=(Segment(distance, .3),)), newer, START)


def test_small_station_update_at_following_distance_cannot_extend_an_old_approach():
    source = goal(xy=(.18, 0.))
    route = GlobalRoute("run", SCOPE, 7, 3, START, (Segment(.18, 0.),), 11., source_goal=source)
    near = replace(source, evidence_at=10.4, station_xy=(.03, 0.))
    assert not _supports_remaining_route(route, near, START)


def test_verified_prefix_reaches_route_mailbox_while_detour_is_running():
    entered, release = threading.Event(), threading.Event()
    traces, published = [], []
    source = frame(wall=True)
    planner = UnifiedRoutePlanner(published.append, clock=lambda: 10.,
                                  trace=lambda _, **row: traces.append(row))

    def slow_detour(geometry, pose, xy, heading, grid, interrupted):
        entered.set()
        while not release.wait(.003):
            if interrupted():
                return ()
        return ()

    with patch("attue.unified_routes._detour", slow_detour), \
         patch("attue.unified_routes.DETOUR_BUDGET_S", .35):
        planner.start()
        try:
            planner.submit(goal(xy=(4.,0.)), source, session_id="run", epoch=SCOPE, pose=START)
            assert entered.wait(2.)
            wait_for(lambda: bool(published))
            prefix, = published
            assert not any(row.get("phase") == "solve_finished" for row in traces)
            assert prefix.reason == "measured_route_limit" and prefix.segments
            geometry = _MapHistory(source.resolution).update(source, SCOPE, 1)
            assert _clear_prefix(geometry, prefix.start, prefix.segments)[1]
            assert prefix.valid_until == goal().valid_until
            wait_for(lambda: any(row.get("detour_interruption") == "time_budget" for row in traces))
            assert published == [prefix]
        finally:
            release.set()
            planner.close()


def test_a_new_destination_interrupts_an_active_detour():
    entered, release = threading.Event(), threading.Event()
    traces, published = [], []
    planner = UnifiedRoutePlanner(published.append, clock=lambda: 10.2,
                                  trace=lambda _, **row: traces.append(row))

    def slow_detour(geometry, pose, xy, heading, grid, interrupted):
        entered.set()
        while not release.wait(.003):
            if interrupted():
                return ()
        return ()

    with patch("attue.unified_routes._detour", slow_detour), \
         patch("attue.unified_routes.DETOUR_BUDGET_S", 2.):
        planner.start()
        try:
            scope = dict(session_id="run", epoch=SCOPE, pose=START)
            planner.submit(goal(xy=(4.,0.)), frame(wall=True), **scope)
            assert entered.wait(2.)
            planner.submit(replace(goal(at=10.2, xy=(0.,0.)), cap=101), None, **scope)
            wait_for(lambda: published and published[-1].source_cap == 101)
            assert any(row.get("detour_interruption") == "superseded" for row in traces)
            assert published[-1].reason == "following_distance"
            assert not published[-1].segments
        finally:
            release.set()
            planner.close()


def test_contact_arriving_during_validation_is_rechecked_before_publication():
    solve_started, solve_release = threading.Event(), threading.Event()
    sweep_started, sweep_release = threading.Event(), threading.Event()
    traces, published = [], []

    class Contact:
        expires_at = 11.

        def blocks(self, start, legs, clearance):
            return bool(legs)

    def delayed_solve(g, pose, geometry, visited, **options):
        if geometry.revision == 1:
            solve_started.set()
            assert solve_release.wait(3.)
        return _solve(g, pose, geometry, visited, **options)

    def delayed_sweep(geometry, pose, legs):
        if threading.current_thread().name == 'attue-route-publication' and geometry.revision == 2:
            sweep_started.set()
            assert sweep_release.wait(3.)
        return _clear_prefix(geometry, pose, legs)

    planner = UnifiedRoutePlanner(published.append, clock=lambda: 10.3,
                                  trace=lambda _, **row: traces.append(row))
    with patch("attue.unified_routes._solve", delayed_solve), \
         patch("attue.unified_routes._clear_prefix", delayed_sweep):
        planner.start()
        try:
            planner.submit(goal(), frame(), session_id="run", epoch=SCOPE, pose=START)
            assert solve_started.wait(2.)
            assert planner.submit_map(frame(at=10.1), epoch=SCOPE)
            wait_for(lambda: planner._seen_map == 2)
            solve_release.set()
            assert sweep_started.wait(2.)
            with planner._cv:
                planner._near_contact = Contact()
            sweep_release.set()
            wait_for(lambda: any(row.get("reason") == "near_obstacle_retained" for row in traces))
            assert any(row.get("reason") == "newer_contact_during_check" for row in traces)
            assert not published
        finally:
            solve_release.set()
            sweep_release.set()
            planner.close()


def test_raster_trace_reports_queue_build_and_publish_separately():
    now = [10.]
    ready = threading.Event()
    traces = {}
    original = _MapHistory.update

    def build(history, source, epoch, revision):
        now[0] = 10.25
        return original(history, source, epoch, revision)

    def trace(event, *, phase, **details):
        if event == "attue_route_map":
            traces[phase] = details
            if phase == "available":
                ready.set()

    planner = UnifiedRoutePlanner(clock=lambda: now[0], trace=trace)
    with patch("attue.unified_routes._MapHistory.update", build):
        try:
            assert planner.submit_map(frame(at=9.8), epoch=SCOPE)
            now[0] = 10.1
            planner.start()
            assert ready.wait(2.)
            assert traces["building"]["queue_wait_ms"] == pytest.approx(100.)
            published = traces["available"]
            assert published["age_ms"] == pytest.approx(450.)
            assert published["build_wall_ms"] > 0
            assert published["build_thread_cpu_ms"] > 0
            for measure in ("wall_ms", "thread_cpu_ms"):
                reprojection = published["reproject_" + measure]
                cell_update = published["cell_update_" + measure]
                assert reprojection > 0 and cell_update > 0
                assert reprojection + cell_update <= published["build_" + measure]
            assert published["publish_wait_ms"] >= 0
            assert published["map_revision"] == traces["building"]["map_revision"] == 1
        finally:
            planner.close()
