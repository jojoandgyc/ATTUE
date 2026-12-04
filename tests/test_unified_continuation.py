"""Check the near-depth handoff with an in-flight global solve."""
from dataclasses import replace
import threading
from unittest.mock import patch

import pytest

from attue.planner import Pose, Segment
from attue.unified_continuation import (
    NEAR_DEPTH_MAX_AGE_S, NearContact, RouteProgress, check_continuation, check_local_leg,
    near_braking_contact,
)
from attue.unified_execution import GlobalRoute, RouteFollower
from attue.unified_routes import UnifiedRoutePlanner, _solve
from test_unified_execution import Axle
from test_unified_routes import SCOPE, START, frame, goal, wait_for


@pytest.fixture
def blocked_replan():
    clock = [10.]
    start = threading.Event()
    release = threading.Event()
    traces = []
    planner = UnifiedRoutePlanner(trace=lambda event, **fields: traces.append((event, fields)),
                                  clock=lambda: clock[0])

    def solve(data, pose, geometry, visited, **options):
        if data.cap == 101:
            start.set()
            assert release.wait(4.)
        return _solve(data, pose, geometry, visited, **options)

    with patch("attue.unified_routes._solve", side_effect=solve):
        planner.start()
        try:
            scope = dict(session_id="run", epoch=SCOPE, pose=START)
            planner.submit(goal(), frame(at=9.5), **scope)
            wait_for(lambda: planner.latest() is not None)
            original = planner.latest()
            assert original.valid_until == 11.

            clock[0] = 10.6
            planner.submit(replace(goal(at=10.6), cap=101), None, **scope)
            assert start.wait(2.)
            clock[0] = 10.8
            pose = Pose(.40, 0., 0.)
            progress = RouteProgress(original, pose, 0, .4/3., 10.79, .08, 0., 8., 60.)
            planner.set_motion(progress)
            yield planner, clock, progress, release, traces
        finally:
            release.set()
            planner.close()


def test_fresh_depth_bridges_an_unfinished_global_route(blocked_replan):
    planner, clock, progress, release, traces = blocked_replan
    now = clock[0]
    old = progress.route
    follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60)
    wheel_input = dict(session_id=old.session_id, epoch=old.epoch, pose=progress.pose,
                       measured_pair=(8., 8.))
    first = follower.tick(old, now=now, **wheel_input)
    assert first.left_rpm > 0 and first.right_rpm > 0

    depth = frame(at=10.75)
    planner.submit_near_map(depth, epoch=SCOPE)
    wait_for(lambda: planner.execution_deadline(old) > old.valid_until)
    assert planner.latest() is old and not release.is_set()
    wait_for(lambda: any(row.get("candidate_reason") == "verified_active_prefix" for _, row in traces))
    deadline = planner.execution_deadline(old)
    assert deadline == pytest.approx(depth.stamp + NEAR_DEPTH_MAX_AGE_S)
    again = follower.tick(old, now=11.01, execution_deadline=planner.execution_deadline, **wheel_input)
    assert min(again.left_rpm, again.right_rpm) > 0
    # A second delivery of the same exposure cannot renew either route or timestamp.
    planner.submit_near_map(replace(depth, cap=999), epoch=SCOPE)
    assert planner._near_map is depth and planner.execution_deadline(old) == deadline
    assert follower.tick(old, now=deadline, execution_deadline=planner.execution_deadline,
                         **wheel_input).reason == "route_expired"


def test_global_route_with_less_than_one_drive_window_is_not_offered():
    traces = []
    planner = UnifiedRoutePlanner(clock=lambda: 10.,
                                  trace=lambda event, **values: traces.append((event, values)))
    planner.start()
    try:
        planner.submit(goal(), frame(at=8.52), session_id="run", epoch=SCOPE, pose=START)
        wait_for(lambda: any(values.get("reason") == "insufficient_route_lifetime" for _, values in traces))
        assert planner.latest() is None
    finally:
        planner.close()


def test_missing_depth_returns_do_not_renew_the_route(blocked_replan):
    planner, _, progress, _, _ = blocked_replan
    near_before, raw_before = planner._near_map, planner._raw_frame
    missing = frame(at=10.75, fill=-1)
    planner.submit_near_map(missing, epoch=SCOPE)
    assert not planner.submit_map(missing, epoch=SCOPE)
    assert planner._near_map is near_before and planner._raw_frame is raw_before
    assert planner.latest() is progress.route
    assert planner.execution_deadline(progress.route) == progress.route.valid_until


def test_sparse_first_leg_only_builds_a_hull_at_the_obstruction(monkeypatch):
    from attue import swept_geometry

    original = swept_geometry._convex_hull
    calls = []
    def counted(vertices):
        calls.append(len(vertices))
        return original(vertices)
    monkeypatch.setattr(swept_geometry, "_convex_hull", counted)
    source = frame()
    cells = source.cells
    cells[50, 33] = 1  # x = 1.30 m, reached by the nose on the fourth 5 cm step.
    hit = swept_geometry.first_contact(
        lambda r0, r1, c0, c1: cells[r0:r1, c0:c1], cells.shape, source.origin,
        source.resolution, (0., 0., 0.), .30, 0., 1.)
    assert hit[:4] == (50, 33, 4, 6)
    assert calls == [8]


@pytest.mark.parametrize("middle_cell,expected", [(-1, "retained_route_obstructed"), (0, "verified")])
def test_sparse_fresh_view_preserves_prior_contact_until_measured_free(middle_cell, expected):
    old = frame(at=9.6, fill=-1)
    old.cells[50, 33] = 1
    middle = frame(at=9.8, fill=-1)
    middle.cells[50, 33] = middle_cell
    newest = replace(frame(at=9.95, fill=-1), source_depth_valid=True)
    progress = RouteProgress(None, START, 0, 0., 9.98, 0., 0., 0., 120.)
    _, reason, witness = check_local_leg(progress, START, Segment(.30, 0.), newest, None, 10.,
                                         clearance=0., sources=(old, middle))
    assert reason == expected
    if middle_cell < 0:
        assert (witness.frame.cap, witness.row, witness.column) == (old.cap, 50, 33)


def test_valid_far_depth_with_an_unknown_local_grid_renews_only_the_existing_route(blocked_replan):
    planner, _, progress, release, _ = blocked_replan
    depth = replace(frame(at=10.75, fill=-1), source_depth_valid=True)
    planner.submit_near_map(depth, epoch=SCOPE)
    wait_for(lambda: planner.execution_deadline(progress.route) > progress.route.valid_until)
    assert planner.latest() is progress.route and not release.is_set()
    assert planner.execution_deadline(progress.route) == pytest.approx(depth.stamp + NEAR_DEPTH_MAX_AGE_S)
    assert (depth.cells == -1).all()


def test_measured_near_obstacle_fences_an_older_global_answer(blocked_replan):
    planner, clock, progress, release, traces = blocked_replan
    depth = frame(at=10.75)
    depth.cells[50, 37] = 1  # The nose sweeps through axle-relative x=1.7 m.
    planner.submit_near_map(depth, epoch=SCOPE)
    wait_for(lambda: planner.latest().reason == "near_route_obstructed")
    stop = planner.latest()
    assert stop.restriction_revision == stop.revision > progress.route.revision
    assert not stop.segments
    obstacle = NearContact.measured(depth, 50, 37)
    assert obstacle.blocks(progress.pose, (Segment(2.6, 0.),), stop.clearance_m)

    release.set()
    wait_for(lambda: any(event == "attue_route_plan" and details.get("phase") == "discarded"
                         and details.get("cap") == 101 for event, details in traces))
    clock[0] = 10.85
    far_returns = replace(frame(at=10.84, fill=-1), source_depth_valid=True)
    assert planner.submit_map(far_returns, epoch=SCOPE)
    wait_for(lambda: planner.latest().map_revision == 2 and planner.latest().segments)
    # A depth hole cannot erase the contact. A new route may bypass it or
    # stop short of it while the detour is still being solved.
    for route in planner._offered:
        if route.revision > stop.revision:
            assert route.restriction_revision >= stop.revision
            assert not obstacle.blocks(route.start, route.segments, route.clearance_m)

    # Still within the contact lifespan, allow an explicitly observed free cell.
    clock[0] = 10.9
    assert planner.submit_map(frame(at=10.89), epoch=SCOPE)
    wait_for(lambda: planner.latest().map_revision == 3 and planner.latest().reason == "follow_station")
    resumed = planner.latest()
    assert resumed.reason == "follow_station" and resumed.segments
    assert resumed.restriction_revision == stop.revision
    assert obstacle.blocks(resumed.start, resumed.segments, resumed.clearance_m)


def test_continuation_accounts_for_acknowledged_motion_higher_than_feedback(blocked_replan):
    planner, clock, progress, _, _ = blocked_replan
    new_depth = frame(at=10.75)
    station = (.52, 0.)
    args = progress.route, 0, progress.fraction, new_depth, planner._geometry, clock[0]
    accepted, reason, _ = check_continuation(progress, *args, station=station)
    assert accepted is not None and reason == "verified"

    higher_command = replace(progress, acknowledged_motion=(.33, 0., 24.))
    rejected, reason, _ = check_continuation(higher_command, *args, station=station)
    assert rejected is None and reason == "insufficient_braking_distance"


@pytest.mark.parametrize(("leg", "speed", "yaw"), [
    (Segment(-.7, 0.), -.12, 0.),
    (Segment(0., -.7), 0., -.3),
])
def test_signed_motion_can_keep_the_acknowledged_leg(leg, speed, yaw):
    route = GlobalRoute("run", SCOPE, 1, 1, START, (leg,), 10.2)
    progress = RouteProgress(route, START, 0, 0., 9.99, speed, yaw, 8., 60.)
    depth = frame(at=9.95)
    result, reason, _ = check_continuation(progress, route, 0, 0., depth, None, 10.)
    assert reason == "verified"
    assert result.segment.distance == pytest.approx(max(-.30, leg.distance))
    assert result.segment.angle == pytest.approx(max(-.25, leg.angle))

    held, reason, _ = check_local_leg(progress, START, Segment(-leg.distance, -leg.angle),
                                      depth, None, 10., clearance=route.clearance_m)
    assert held is None and reason == "wheel_direction_changed"


def test_first_near_curve_waits_for_global_route_before_starting_motion():
    planner = UnifiedRoutePlanner(clock=lambda: 10.)
    planner.start()
    try:
        planner.submit(goal(), None, session_id="run", epoch=SCOPE, pose=START)
        planner.set_motion(RouteProgress(None, START, 0, 0., 9.99, 0., 0., 0., 60.,
                                         scope=("run", SCOPE)))
        planner.submit_near_map(frame(at=9.95), epoch=SCOPE)
        wait_for(lambda: planner._local_candidate is not None)
        assert planner.latest() is None and planner._geometry is None
        assert planner._local_candidate.deadline == pytest.approx(9.95 + NEAR_DEPTH_MAX_AGE_S)
        assert planner.submit_map(frame(at=9.96), epoch=SCOPE)
        wait_for(lambda: planner.latest() is not None)
        route = planner.latest()
        assert route.reason == "follow_station" and route.segments == (Segment(3., 0.),)
        follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60)
        first = follower.tick(route, session_id="run", epoch=SCOPE, pose=START,
                              measured_pair=(0., 0.), now=10.)
        assert first.left_rpm == first.right_rpm > 0
    finally:
        planner.close()


def test_actual_near_braking_contact_fences_route_before_renewal_window(blocked_replan):
    planner, clock, progress, _, _ = blocked_replan
    clock[0] = 10.25
    planner.set_motion(replace(progress, feedback_at=10.24))
    depth = frame(at=10.23)
    depth.cells[50, 35] = 1
    planner.submit_near_map(depth, epoch=SCOPE)
    wait_for(lambda: planner.latest().reason == "near_route_obstructed")
    assert not planner.latest().segments
    assert planner.latest().restriction_revision == planner.latest().revision


def test_actual_braking_contact_survives_concurrent_route_offer(blocked_replan):
    planner, clock, progress, _, _ = blocked_replan
    clock[0] = 10.25
    planner.set_motion(replace(progress, feedback_at=10.24))
    depth = frame(at=10.23)
    depth.cells[50, 35] = 1
    checked = threading.Event()
    offered = threading.Event()

    def wait_for_other_route(*args, **kwargs):
        witness = near_braking_contact(*args, **kwargs)
        checked.set()
        assert offered.wait(2.)
        return witness

    with patch("attue.unified_routes.near_braking_contact", side_effect=wait_for_other_route):
        try:
            planner.submit_near_map(depth, epoch=SCOPE)
            assert checked.wait(2.)
            with planner._cv:
                prior = planner.latest()
                planner._publish(planner._input, prior.segments, prior.start, "follow_station",
                                 prior.valid_until, prior.map_revision)
                replacement = planner.latest()
        finally:
            offered.set()
        wait_for(lambda: planner.latest().restriction_revision > replacement.revision)


def test_a_depth_hole_does_not_cancel_retained_braking_contact(blocked_replan):
    planner, clock, progress, _, _ = blocked_replan
    first = frame(at=10.50)
    first.cells[50,35] = 1
    witness = NearContact(first, 50, 35, 11.30)
    depth = frame(at=10.77, fill=-1)
    assert near_braking_contact(progress, depth, clock[0], .1) is None
    hit = near_braking_contact(progress, depth, clock[0], .1, retained_contact=witness)
    assert hit is witness and hit.frame.stamp == 10.50
    assert planner.latest() is progress.route


def test_repeated_valid_local_curves_cannot_publish_while_first_map_is_building():
    clock = [10.]
    arrived, release = threading.Event(), threading.Event()
    planner = UnifiedRoutePlanner(clock=lambda: clock[0])
    scope = dict(session_id="run", epoch=SCOPE)
    from attue.unified_routes import _MapHistory
    real_update = _MapHistory.update

    def delayed(*args, **kwargs):
        arrived.set()
        assert release.wait(4.)
        return real_update(*args, **kwargs)

    with patch("attue.unified_routes._MapHistory.update", delayed):
        planner.start()
        try:
            planner.submit(goal(), frame(at=9.92), pose=START, **scope)
            assert arrived.wait(2.)
            for update in range(6):
                now = clock[0]
                planner.set_motion(RouteProgress(None, START, 0, 0., now-.01, 0., 0., 0., 60.,
                                                  scope=("run", SCOPE)))
                planner.submit(replace(goal(at=now-.09), cap=100+update), None, pose=START, **scope)
                depth = frame(at=now-.17, fill=-1)
                # Positive depth to the side. An obstacle on the later global
                # straight would correctly reject that full route too.
                for row in (64, 66, 69, 71):
                    depth.cells[row, 46:70] = 1
                planner.submit_near_map(depth, epoch=SCOPE)
                wait_for(lambda: planner._local_candidate is not None and planner._local_candidate.frame is depth)
                assert planner.latest() is None and planner._geometry is None
                clock[0] += .08
            release.set()
            wait_for(lambda: planner.latest() is not None)
            assert planner.latest().reason == "follow_station"
            assert planner.latest().source_cap == 105
        finally:
            release.set()
            planner.close()
