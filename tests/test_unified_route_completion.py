from dataclasses import replace
import math
import threading
from types import SimpleNamespace
from unittest.mock import patch

from attue.planner import Pose, Segment
from attue.unified_continuation import RouteProgress
from attue.unified_execution import GlobalRoute, RouteFollower, route_remainder
from attue.unified_motor import UnifiedExecutor
from attue.unified_routes import UnifiedRoutePlanner
from test_unified_execution import Axle
from test_unified_pipeline import Intent
from test_unified_routes import SCOPE, START, frame, goal, wait_for


def test_cap423_completed_short_arc_hands_off_the_current_goal_before_expiry():
    # Revision 50 and the first route_complete axle sample from the 20:52 run.
    start = Pose(.755133395, -.061764913, -.046671079)
    arc = Segment(.0122150354, -.0003294351)
    end = Pose(.760361325, -.063225403, -.093531919)
    now, axle = [10.], [start]
    release, started = threading.Event(), threading.Event()
    traces, calls = [], []
    planner = UnifiedRoutePlanner(clock=lambda: now[0], trace=lambda event, **row: traces.append(row))
    target = replace(goal(xy=(1.65, -.11)), cap=423)
    newer = replace(target, cap=428, evidence_at=10.05, valid_until=11.25)
    state = SimpleNamespace(routes=planner, world=SimpleNamespace(
        epoch=SCOPE, pose_at=lambda t: (axle[0].x, axle[0].y, axle[0].yaw)),
        motion_scope=lambda t: ("run", SCOPE, None))
    wire = SimpleNamespace(write=lambda intent: dict(acknowledged=True, dispatched=True))
    motor = UnifiedExecutor(wire, Axle(), SimpleNamespace(max_rpm=24, acceleration_rpm_s=100, deceleration_rpm_s=60),
                            state, SimpleNamespace(emit=lambda *args, **kwargs: None),
                            threading.Event(), Intent, None, clock=lambda: now[0])

    def solve(g, pose, geometry, visited, *, publish_prefix, **options):
        calls.append((g.cap, pose))
        if g is target:
            return (arc,), "measured_route_limit", None
        if pose == end:
            started.set()
            assert release.wait(3.)
        answer = (Segment(.18, 0.),), "measured_route_limit", None
        publish_prefix(answer)
        return answer

    def tick(wheels):
        motor.history.append((now[0], *wheels, True))
        motor.tick()

    with patch("attue.unified_routes._solve", solve):
        planner.start()
        try:
            planner.submit(target, frame(), session_id="run", epoch=SCOPE, pose=start)
            wait_for(lambda: planner.latest() is not None)
            first = planner.latest()
            tick((0., 0.))
            assert any(motor.last_pair)
            now[0] = 10.05
            planner.submit(newer, None, session_id="run", epoch=SCOPE, pose=start)
            wait_for(lambda: any(row.get("reason") == "kept_current_route" and row.get("cap") == 428
                                 for row in traces))
            now[0], axle[0] = 10.10, end
            assert 0. < route_remainder(first, end)[1][0].distance < .008
            assert not planner._joinable(start, (arc,), end, first.clearance_m)
            assert planner.execution_deadline(first) > now[0]
            tick((1., 0.))  # The acknowledged STOP and the measured coast are distinct.
            assert motor.last_pair == (0, 0) and motor.last_hazard == "route_complete"
            assert planner.execution_deadline(first) == -math.inf
            assert started.wait(2.)
            tick((0., 0.))
            tick((0., 0.))
            release.set()
            wait_for(lambda: planner.latest() is not first)
            following = planner.latest()
            assert following.start == end and following.source_cap == 428 and following.segments
            assert calls.count((428, end)) == 1
            assert following.valid_until > now[0] and first.valid_until > now[0]
            now[0] += .051
            tick((0., 0.))
            assert any(motor.last_pair) and motor._acknowledged_route is following
        finally:
            release.set()
            planner.close()


def test_completion_reports_the_moving_revision_when_an_arrival_hold_takes_over():
    follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60)
    moving = GlobalRoute("run", SCOPE, 4, 1, START, (Segment(.10, 0.),), 12.)
    hold = replace(moving, revision=5, segments=(), reason="following_distance")
    inputs = dict(session_id="run", epoch=SCOPE, measured_pair=(0., 0.))
    assert follower.tick(moving, pose=START, now=10., **inputs).reason == "tracking"
    command = follower.tick(hold, pose=Pose(.096, 0., 0.), now=10.05, **inputs)
    assert command.reason == "route_complete" and (command.left_rpm, command.right_rpm) == (0, 0)
    assert follower.route is hold and follower.completed_route is moving
    assert follower.tick(hold, pose=START, now=10.1, **inputs).reason == "following_distance"


def test_completion_cannot_authorize_an_unchecked_replacement_through_a_wall():
    traces = []
    planner = UnifiedRoutePlanner(clock=lambda: 10., trace=lambda _, **row: traces.append(row))
    end = Pose(.006, 0., 0.)

    def solve(g, pose, geometry, visited, **options):
        length = .012 if pose == START else 3.
        return (Segment(length, 0.),), "measured_route_limit", None

    with patch("attue.unified_routes._solve", solve):
        planner.start()
        try:
            planner.submit(goal(), frame(wall=True), session_id="run", epoch=SCOPE, pose=START)
            wait_for(lambda: planner.latest() is not None)
            first = planner.latest()
            stopped = RouteProgress(None, end, 0, 0., 10., 0., 0., 0., 60., (0., 0., 0.), ("run", SCOPE))
            planner.set_motion(stopped, completed=first)
            wait_for(lambda: any(row.get("phase") == "discarded" and row.get("reason") == "new_depth_blocks_candidate"
                                 for row in traces))
            assert planner.latest() is first and planner.execution_deadline(first) == -math.inf
        finally:
            planner.close()


def test_completion_is_scoped_and_cannot_retire_a_new_obstacle_fence_or_review_the_spent_arc():
    planner = UnifiedRoutePlanner(clock=lambda: 10.)
    planner.submit(goal(), None, session_id="run", epoch=SCOPE, pose=START)
    with planner._cv:
        planner._publish(planner._input, (Segment(.10, 0.),), START, "global_first_leg", 11., 0)
    first = planner.latest()
    sample = RouteProgress(None, START, 0, 0., 10., 0., 0., 0., 60.,
                           (0., 0., 0.), ("run", SCOPE))
    for invalid in (replace(sample, scope=("other", SCOPE)), replace(sample, feedback_at=9.),
                    replace(sample, acknowledged_motion=(.1, 0., 3.))):
        planner.set_motion(invalid, completed=first)
        assert planner.execution_deadline(first) == 11.
    planner.set_motion(sample, completed=first)
    planner.set_motion(sample, completed=first)
    assert planner._global_replan == 1
    assert not planner._can_review_stopped(first, planner._input, 10.)
    with planner._cv:
        assert not planner._publish(planner._input, first.segments, START, "measured_route_limit",
                                    11., 0, restrict=True, basis=first)
        planner._publish(planner._input, (), START, "near_route_obstructed", 10., 0, restrict=True)
    fence = planner.latest()
    planner.set_motion(sample, completed=first)
    assert planner.latest() is fence and fence.restriction_revision == fence.revision
    assert planner._global_replan == 1
    planner.submit(goal(), None, session_id="next", epoch=SCOPE, pose=START)
    with planner._cv:
        planner._publish(planner._input, (Segment(.20, 0.),), START, "follow_station", 11., 0)
    replacement = planner.latest()
    planner.set_motion(sample, completed=first)
    assert planner.execution_deadline(replacement) == 11. and planner._global_replan == 1
    with planner._cv:
        planner._publish(planner._input, (Segment(.30, 0.),), START, "follow_station", 11.2, 0)
    current = planner.latest()
    planner.set_motion(replace(sample, scope=("next", SCOPE)), completed=replacement)
    assert planner.execution_deadline(replacement) == -math.inf and planner.execution_deadline(current) == 11.2
    assert planner._global_replan == 1
