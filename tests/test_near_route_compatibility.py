"""Near candidates and global publication while observations and wheels change."""
from contextlib import contextmanager
from dataclasses import replace
import threading

import numpy as np
import pytest

from attue.planner import Pose
from attue.unified_continuation import NEAR_DEPTH_MAX_AGE_S, RouteProgress, near_braking_contact
from attue.unified_execution import RouteFollower
from attue.unified_local import check_current_leg
from attue.unified_routes import RouteMap, UnifiedRoutePlanner, _solve
from test_unified_execution import Axle
from test_unified_routes import SCOPE, START, frame, goal, wait_for


@pytest.fixture
def near_planner():
    now = [10.]
    published = []
    planner = UnifiedRoutePlanner(clock=lambda: now[0], on_route=published.append)
    planner.start()
    try:
        planner.submit(goal(at=9.9), None, session_id="run", epoch=SCOPE, pose=START)
        progress = RouteProgress(None, START, 0, 0., 9.99, 0., 0., 0., 60., scope=("run", SCOPE))
        planner.set_motion(progress)
        yield planner, progress, now, published
        assert planner.error is None
    finally:
        planner.close()


def global_route(planner, now, *, after=0):
    """Exercise map fusion, the real solver and the global publication mailbox."""
    assert planner.submit_map(frame(at=now), epoch=SCOPE)
    wait_for(lambda: planner.latest() is not None and planner.latest().revision > after)
    route = planner.latest()
    assert route.map_revision > 0 and route.reason not in ("near_local_route", "near_route_continuation")
    return route


def test_first_motion_sample_wakes_already_waiting_target_and_depth(monkeypatch):
    planner = UnifiedRoutePlanner(clock=lambda: 10.)
    planner.submit(goal(at=9.9), None, session_id="run", epoch=SCOPE, pose=START)
    planner.submit_near_map(frame(at=9.8), epoch=SCOPE)
    waiting = threading.Event()
    wait_calls = []
    wait_for_update = planner._near_ready.wait

    def worker_wait(*args, **kwargs):
        wait_calls.append(1)
        if len(wait_calls) == 2:
            waiting.set()  # Both inputs consumed before the first odometry sample.
        return wait_for_update(*args, **kwargs)

    monkeypatch.setattr(planner._near_ready, "wait", worker_wait)
    planner.start()
    try:
        assert waiting.wait(2.)
        assert planner.latest() is None
        planner.set_motion(RouteProgress(None, START, 0, 0., 9.99, 0., 0., 0., 60., scope=("run", SCOPE)))
        wait_for(lambda: planner._local_candidate is not None)
        assert planner.latest() is None
        route = global_route(planner, 10.)
        assert route.reason == "follow_station" and route.segments[0].distance > .30
        assert planner.error is None
    finally:
        planner.close()


def test_reversed_wheels_reject_candidate_and_global_route_waits_for_settled_motion(near_planner):
    planner, progress, now, published = near_planner
    rejected = threading.Event()

    def trace(event, **fields):
        if event == "attue_route_map" and fields.get("reason") == "wheel_direction_changed":
            rejected.set()

    planner.trace = trace
    reverse = (-.08, 0., 8.)
    planner.set_motion(replace(progress, velocity=reverse[0], peak_rpm=8., acknowledged_motion=reverse))
    depth = frame(at=9.8)
    planner.submit_near_map(depth, epoch=SCOPE)
    assert rejected.wait(2.)
    assert not published and planner._local_candidate is None
    route = global_route(planner, now[0])
    follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60)
    def tick(wheels):
        return follower.tick(route, pose=START, session_id="run", epoch=SCOPE,
                             measured_pair=wheels, now=now[0])
    stopped = tick((-8., -8.))
    assert (stopped.left_rpm, stopped.right_rpm) == (0, 0)
    now[0] += .05
    assert tick((0., 0.)).left_rpm > 0


def test_expired_cached_candidate_is_excluded_from_the_actual_global_solve(near_planner, monkeypatch):
    planner, _, now, published = near_planner
    planner.submit_near_map(frame(at=9.8), epoch=SCOPE)
    wait_for(lambda: planner._local_candidate is not None)
    candidate = planner._local_candidate
    assert not published
    now[0] = candidate.deadline + .001
    admitted = []

    def solve(*args, **kwargs):
        admitted.append(kwargs.get("local_candidate"))
        return _solve(*args, **kwargs)

    monkeypatch.setattr("attue.unified_routes._solve", solve)
    route = global_route(planner, now[0])
    assert admitted and all(leg is None for leg in admitted)
    assert route.segments[0].distance > .30 and route.valid_until > now[0]


@pytest.mark.parametrize("update", ["encoder", "target", "both", "curve"])
def test_continuing_small_updates_do_not_starve_a_checked_leg(near_planner, monkeypatch, update):
    planner, progress, now, published = near_planner
    checked = []
    lateral = .4 if update == "curve" else 0.
    if lateral:
        planner.submit(replace(goal(at=9.905, xy=(3., lateral)), target_xy=(4.4, lateral)), None,
                       session_id="run", epoch=SCOPE, pose=START)
        progress = replace(progress, velocity=.04, yaw_rate=.0035, peak_rpm=4.)
        planner.set_motion(progress)

    def validate(*args, **kwargs):
        result = check_current_leg(*args, **kwargs)
        checked.append(result[1])
        count = len(checked)
        if not published and count <= 8:
            pose = Pose(count * .0001, 0., 0.) if update != "target" else START
            if lateral:
                # Advance along the turning leg while the CPU validates its sweep.
                pose = result[0].advance(args[1], .005)
            if update != "encoder":
                follow = replace(goal(at=9.91 + count * .001, xy=(3. + count * .001, lateral)),
                                 target_xy=(4.4 + count * .001, lateral), cap=100 + count)
                planner.submit(follow, None, session_id="run", epoch=SCOPE, pose=pose)
            planner.set_motion(replace(progress, pose=pose))
        return result

    monkeypatch.setattr("attue.unified_routes.check_current_leg", validate)
    depth = frame(at=9.8)
    planner.submit_near_map(depth, epoch=SCOPE)
    wait_for(lambda: planner._local_candidate is not None)
    assert not published and checked
    assert planner._local_candidate.deadline == pytest.approx(depth.stamp + NEAR_DEPTH_MAX_AGE_S)
    route = global_route(planner, now[0])
    assert route.reason == "follow_station" and route.segments[0].distance > .30
    if lateral:
        assert route.segments[0].angle > 0
    follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60)
    wheel_rpm = progress.peak_rpm
    command = follower.tick(route, pose=planner._motion.pose, session_id="run", epoch=SCOPE,
                            measured_pair=(wheel_rpm, wheel_rpm), now=now[0])
    assert min(command.left_rpm, command.right_rpm) > 0


@contextmanager
def before_publish(planner, monkeypatch, depth):
    """Inject an update after a real near sweep and before the worker caches its result."""
    checked = threading.Event()
    resume = threading.Event()
    finished = threading.Event()
    wait_for_frame = planner._near_ready.wait

    def pause_first_result(*args, **kwargs):
        result = check_current_leg(*args, **kwargs)
        if not checked.is_set():
            assert result[0] is not None
            checked.set()
            assert resume.wait(3.)
        return result

    def next_frame(*args, **kwargs):
        if resume.is_set():
            finished.set()
        return wait_for_frame(*args, **kwargs)

    monkeypatch.setattr("attue.unified_routes.check_current_leg", pause_first_result)
    planner.submit_near_map(depth, epoch=SCOPE)
    try:
        assert checked.wait(2.)
        monkeypatch.setattr(planner._near_ready, "wait", next_frame)
        yield
    finally:
        resume.set()
    # A recovery sample must not obscure which input invalidated this candidate.
    assert finished.wait(2.)


@pytest.mark.parametrize("change", ["new_owner", "large_pose_jump", "arrival"])
def test_old_approach_cannot_move_after_arrival(near_planner, monkeypatch, change):
    planner, progress, now, published = near_planner
    if change == "arrival":
        planner.submit(replace(goal(at=9.905, xy=(.115, 0.)), target_xy=(2.515, 0.)), None,
                       session_id="run", epoch=SCOPE, pose=START)

    with before_publish(planner, monkeypatch, frame(at=9.8)):
        if change == "large_pose_jump":
            planner.set_motion(replace(progress, pose=Pose(3., 0., 0.)), replan=True)
        elif change == "new_owner":
            hold = replace(goal(at=9.95, xy=(0., 0.)), identity=(2, 2, 3), cap=101)
            planner.submit(hold, None, session_id="run", epoch=SCOPE, pose=START)
        else:
            # A 6 cm target shift crosses the 8 cm arrival boundary.
            hold = replace(goal(at=9.95, xy=(.055, 0.)), target_xy=(2.455, 0.), cap=101)
            planner.submit(hold, None, session_id="run", epoch=SCOPE, pose=START)
    assert not published
    global_route(planner, now[0])
    assert all(not route.segments for route in published)
    assert published[-1].reason == "following_distance"


def test_encoder_updates_during_arrival_allow_orderly_braking(near_planner, monkeypatch):
    planner, progress, now, published = near_planner
    old = global_route(planner, now[0])
    assert old.segments
    planner.set_motion(replace(progress, route=old, velocity=.04, peak_rpm=4.))

    def updating_wheel(current, *args, **kwargs):
        hit = near_braking_contact(current, *args, **kwargs)
        position = Pose(current.pose.x + .0001, 0., 0.)
        planner.set_motion(replace(current, pose=position))
        return hit

    monkeypatch.setattr("attue.unified_routes.near_braking_contact", updating_wheel)
    planner.submit(goal(at=9.96, xy=(.01, 0.)), None, session_id="run", epoch=SCOPE, pose=START)
    planner.submit_near_map(frame(at=9.95), epoch=SCOPE)
    wait_for(lambda: planner.latest() is not old)
    hold = planner.latest()
    assert hold.orderly_hold and hold.reason == "following_distance"
    assert hold.restriction_revision == old.restriction_revision


def test_fresh_opposite_alignment_cannot_reuse_checked_pivot(near_planner, monkeypatch):
    planner, _, now, published = near_planner
    align = replace(goal(at=9.905, xy=(0., 0.)), heading=.11)
    planner.submit(align, None, session_id="run", epoch=SCOPE, pose=START)
    with before_publish(planner, monkeypatch, frame(at=9.8)):
        other_side = replace(align, heading=-.11, cap=101, evidence_at=9.95)
        planner.submit(other_side, None, session_id="run", epoch=SCOPE, pose=START)
    assert not published
    global_route(planner, now[0])
    for route in published:
        assert route.source_cap == 101
        assert route.segments[0].distance == 0. and route.segments[0].angle < 0.


def test_similar_goal_for_another_person_gets_its_own_check(near_planner, monkeypatch):
    planner, _, now, published = near_planner
    checked_for = []

    def change_owner(*args, **kwargs):
        checked_for.append(planner._input.goal.identity)
        result = check_current_leg(*args, **kwargs)
        if len(checked_for) == 1:
            other = replace(goal(at=9.95, xy=(3.001, 0.)), identity=(2, 2, 3), cap=101)
            planner.submit(other, None, session_id="run", epoch=SCOPE, pose=START)
        return result

    at_publication = []

    def record(route):
        at_publication.append(tuple(checked_for))
        published.append(route)

    planner.on_route = record
    monkeypatch.setattr("attue.unified_routes.check_current_leg", change_owner)
    planner.submit_near_map(frame(at=9.8), epoch=SCOPE)
    wait_for(lambda: planner._local_candidate is not None and planner._local_candidate.data.goal.identity == (2, 2, 3))
    assert not published
    global_route(planner, now[0])
    assert published[0].target_session == 2 and published[0].source_cap == 101
    assert at_publication[0][0] == (1, 2, 3) and (2, 2, 3) in at_publication[0]


@pytest.mark.parametrize("change", ["new_depth", "longer_ack_braking", "side_braking"])
def test_measured_obstacle_fences_checked_leg(near_planner, monkeypatch, change):
    planner, progress, now, published = near_planner
    # The clear map precedes the 9.8/9.95 near measurements below. A map
    # exposed at 10.0 would explicitly see the older contact clear instead.
    old = global_route(planner, 9.70)
    assert old.segments
    progress = replace(progress, route=old)
    planner.set_motion(progress)
    depth = frame(at=9.8)
    if change == "longer_ack_braking":
        depth.cells[50, 36] = 1  # Outside the 30 cm travel leg, inside the longer braking envelope.
    if change == "side_braking":
        cells = np.zeros((80, 90), dtype=np.int8)
        depth = RouteMap(cells, (-1., -2.), .05, (0., 0., 0.), 9.8, 98)
        # The original forward sweep clears this measured cell at y=.45 m.
        # A small lateral shift and turning feedback put the front corner into it.
        cells[49, 39] = 1
    with before_publish(planner, monkeypatch, depth):
        if change == "new_depth":
            new = frame(at=9.95)
            new.cells[50, 30] = 1
            planner.set_motion(replace(progress, velocity=.03, peak_rpm=3.))
            planner.submit_near_map(new, epoch=SCOPE)
        elif change == "longer_ack_braking":
            planner.set_motion(replace(progress, acknowledged_motion=(.8, 0., 65.)), replan=True)
        else:
            planner.set_motion(replace(progress, pose=Pose(0., .075, .007),
                                       velocity=.04, yaw_rate=.4, peak_rpm=6.), replan=True)
    wait_for(lambda: any(route.restriction_revision > old.revision for route in published))
    restricted = [route for route in published if route.restriction_revision > old.revision]
    # The solver can immediately confirm the near stop as a chassis contact.
    assert restricted[0].reason == "near_route_obstructed"
    assert all(not route.segments for route in restricted)


@pytest.mark.parametrize("change", ["withdraw", "expired_depth", "reverse_feedback"])
def test_invalidated_leg_recovers_only_on_usable_input(near_planner, monkeypatch, change):
    planner, progress, now, published = near_planner
    with before_publish(planner, monkeypatch, frame(at=9.8)):
        if change == "withdraw":
            planner.withdraw("run", SCOPE, START, "operator_pause")
        elif change == "reverse_feedback":
            planner.set_motion(replace(progress, velocity=-.12, peak_rpm=9.))
        else:
            now[0] = 10.6  # Fresh odometry cannot renew the old 9.8 s exposure.
            planner.set_motion(replace(progress, feedback_at=10.59))
    assert not any(route.segments for route in published)

    now[0] += .04
    fresh_goal = replace(goal(at=now[0] - .005), cap=102)
    planner.submit(fresh_goal, None, session_id="run", epoch=SCOPE, pose=START)
    planner.submit_near_map(frame(at=now[0] - .001), epoch=SCOPE)
    planner.set_motion(replace(progress, feedback_at=now[0] - .001), replan=True)
    wait_for(lambda: planner._local_candidate is not None and planner._local_candidate.data.goal.cap == 102)
    assert not any(route.segments for route in published)
    before = planner.latest().revision if planner.latest() is not None else 0
    assert global_route(planner, now[0], after=before).segments
    assert all(route.source_cap == 102 for route in published if route.segments)
    assert published[-1].valid_until > now[0]
