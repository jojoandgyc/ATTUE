"""Follow a checked overlap through the planner and the paired wheel writer."""
from contextlib import contextmanager
from dataclasses import replace
import threading
from unittest.mock import patch

import pytest

from attue.planner import Pose, Segment
from attue.unified_continuation import check_local_leg, continuation_deadline
from attue.unified_local import pending_route_contact, raw_supports_rolling_sweeps
from attue.swept_geometry import braking_horizon
from attue.unified_routes import _LocalCandidate, _MapHistory, _near_goal_legs, _solve
from test_feedback_path_resume import ResumeBench
from test_unified_routes import SCOPE, START, frame, wait_for


@pytest.mark.parametrize('while_waiting', ['expiry', 'feedback_stale', 'completed', 'braking_window'])
def test_renewal_cannot_reopen_a_leg_while_waiting_for_the_final_wheel_exchange(while_waiting):
    bench = ResumeBench()
    planner = bench.planner
    with planner._cv:
        planner._publish(planner._input, (Segment(.30, 0.),), Pose(*bench.pose), 'global_first_leg', 10.35, 0)
    route = planner.latest()
    bench.tick(10.06, (6., 6.))
    motion, original, lock = planner._motion, planner._route_evidence[route.revision], planner._motion_exchange
    acquired = []

    @contextmanager
    def late_acquire():
        with lock:
            acquired.append(True)
            if while_waiting == 'completed':
                planner._completed_revision = route.revision
            elif while_waiting in ('expiry', 'braking_window'):
                bench.now = 10.35 if while_waiting == 'expiry' else 10.26
                planner._motion = replace(motion, feedback_at=bench.now-.01)
            else:
                bench.now = motion.feedback_at+.16
            yield

    with planner._cv, patch.object(planner, '_motion_exchange', late_acquire()):
        planner._refresh_evidence(route, environment_until=10.50 if while_waiting == 'braking_window' else 10.8,
                                  checked_motion=motion)
    assert acquired and planner._route_evidence[route.revision] == original


@pytest.mark.parametrize(('reason', 'distance'), [('global_first_leg', .30), ('follow_station', 1.17)])
def test_depth_arrival_renews_edge_while_candidate_worker_is_busy(reason, distance):
    bench = ResumeBench()
    planner, release = bench.planner, threading.Event()
    with planner._cv:
        planner._publish(planner._input, (Segment(distance, 0.),), Pose(*bench.pose), reason, 10.35, 0)
    route = planner.latest()
    bench.tick(10.08, (6., 6.))
    reached, attempts = threading.Event(), []
    renew = planner._renew_checked_edge

    def record(at_route, observation):
        result = renew(at_route, observation)
        attempts.append((at_route.revision, observation.cap, result))
        reached.set()
        return result

    with patch.object(planner, '_near_loop', lambda: release.wait(4.)), patch.object(planner, '_renew_checked_edge', record):
        planner.start()
        try:
            observation = frame(at=10.075)
            planner.submit_near_map(observation, epoch=SCOPE)
            assert reached.wait(2.)
            assert planner.execution_deadline(route) == pytest.approx(10.825)
            planner.submit_near_map(observation, epoch=SCOPE)
            bench.pose = (bench.pose[0]+.012, 0., 0.)
            sent = len(bench.requests)
            bench.tick(10.351, (6., 6.))
            assert planner.latest() is route and planner._local_candidate is None
            assert bench.requests[sent:] and all(not intent.stop for intent in bench.requests[sent:])
        finally:
            release.set()
            planner.close()
    assert attempts == [(route.revision, observation.cap, True)]


@pytest.mark.parametrize('failure', ['wall_in_tail', 'outside_raster', 'missing_depth', 'stale_feedback'])
def test_direct_follow_arc_renewal_requires_the_whole_remainder_and_current_motion(failure):
    bench = ResumeBench()
    planner = bench.planner
    with planner._cv:
        planner._publish(planner._input, (Segment(1.17, 0.),), Pose(*bench.pose), 'follow_station', 10.51, 0)
    route = planner.latest()
    bench.tick(10.08, (10., 10.))
    bench.now = 10.25 if failure == 'stale_feedback' else 10.12
    observation = frame(at=bench.now-.01)
    if failure == 'wall_in_tail':
        observation.cells[50, 41] = 1  # x=2.1 m: beyond a 30 cm edge, on the longer front sweep.
    elif failure == 'outside_raster':
        observation = replace(observation, cells=observation.cells[:, :39])
    elif failure == 'missing_depth':
        observation = replace(observation, source_depth_valid=False)
    planner.submit_near_map(observation, epoch=SCOPE)
    assert not planner._renew_checked_edge(route, observation)
    assert planner.execution_deadline(route) == 10.51


@pytest.mark.parametrize(('seconds_left', 'renews'), [(.52, False), (.55, True)])
def test_running_follow_arc_keeps_physical_brake_time_without_charging_another_pair(seconds_left, renews):
    bench = ResumeBench()
    planner = bench.planner
    with planner._cv:
        planner._publish(planner._input, (Segment(1.17, 0.),), Pose(*bench.pose), 'follow_station', 10.35, 0)
    route = planner.latest()
    bench.tick(10.08, (24., 25.))
    assert planner._motion.route is route and planner._motion.acknowledged_motion[2] > 0.
    bench.now = 10.12
    # At 25 RPM, physical stop time is 110 ms + 25 / 60 s (527 ms).
    # Acquiring a new pair would require another 100 ms.
    observation = frame(at=bench.now + seconds_left - .75)
    planner.submit_near_map(observation, epoch=SCOPE)
    requests = len(bench.requests)
    assert planner._renew_checked_edge(route, observation) is renews
    assert len(bench.requests) == requests
    expected = observation.stamp + .75 if renews else route.valid_until
    assert planner.execution_deadline(route) == pytest.approx(expected)


@pytest.mark.parametrize('change', ['held', 'boundary', 'obstacle', 'brake_due', 'opposing', 'withdrawn'])
def test_encoder_hold_can_only_renew_the_checked_moving_edge(change):
    bench = ResumeBench()
    planner = bench.planner
    with planner._cv:
        planner._publish(planner._input, (Segment(.30, 0.),), Pose(*bench.pose), 'global_first_leg', 10.51, 0)
    route = planner.latest()
    bench.tick(10.06, (10., 10.))
    sample = planner._motion
    bench.now = sample.feedback_at + (.25 if change == 'boundary' else .225)
    observation = frame(at=bench.now-.03)
    if change == 'obstacle':
        observation.cells[50, 31] = 1
    if change == 'brake_due':
        planner.set_motion(replace(sample, execution_budget=replace(sample.execution_budget, seconds_to_brake=.10)))
    if change == 'opposing':
        planner.set_motion(replace(sample, velocity=-sample.velocity))
    if change == 'withdrawn':
        bench.publish(legs=(), restrict=True)
    planner.submit_near_map(observation, epoch=SCOPE)
    with patch('attue.unified_routes.raw_supports_rolling_sweeps', wraps=raw_supports_rolling_sweeps) as checked:
        assert planner._renew_checked_edge(route, observation) == (change == 'held')
    assert planner._motion.feedback_at == sample.feedback_at
    if change == 'held':
        assert planner.execution_deadline(route) == pytest.approx(observation.stamp+.75)
        assert planner._publication_motion(planner._input, bench.now) is None
        assert planner._motion is sample
        brakes = checked.call_args.args[1][:-1]
        for (_, arc), (speed, yaw, peak) in zip(brakes, ((sample.velocity, sample.yaw_rate, sample.peak_rpm),
                                                         sample.acknowledged_motion), strict=True):
            horizon = .25 + braking_horizon(peak, sample.braking_rpm_s) + .10
            assert arc.distance == pytest.approx(speed*horizon)
            assert arc.angle == pytest.approx(yaw*horizon)
        _, event = next(item for item in bench.events if item[1].get('phase') == 'rolling_edge_renewed')
        assert event['wheel_age_ms'] == pytest.approx(225.) and event['held_wheel_review']
    else:
        assert planner.execution_deadline(route) <= 10.51


def test_same_depth_retries_on_first_real_encoder_sample_after_the_hold_window():
    bench = ResumeBench()
    planner = bench.planner
    with planner._cv:
        planner._publish(planner._input, (Segment(.30, 0.),), Pose(*bench.pose), 'global_first_leg', 10.55, 0)
    route = planner.latest()
    bench.tick(10.06, (10., 10.))
    original = planner._motion
    bench.now = original.feedback_at + .27
    release, attempts = threading.Event(), []
    reached = threading.Event()
    renew = planner._renew_checked_edge

    def record(active, observation):
        result = renew(active, observation)
        attempts.append((observation, planner._motion.feedback_at, result))
        reached.set()
        return result

    with patch.object(planner, '_near_loop', lambda: release.wait(4.)), patch.object(planner, '_renew_checked_edge', record):
        planner.start()
        try:
            observation = frame(at=bench.now-.03)
            planner.submit_near_map(observation, epoch=SCOPE)
            assert reached.wait(2.) and len(attempts) == 1 and not attempts[0][2]
            planner.set_motion(original)
            assert planner._edge_waiting_wheels is not None
            fresh = replace(original, feedback_at=bench.now-.002)
            planner.set_motion(fresh)
            wait_for(lambda: planner.execution_deadline(route) > 10.55)
        finally:
            release.set()
            planner.close()
    assert attempts == [(observation, original.feedback_at, False), (observation, fresh.feedback_at, True)]


@pytest.mark.parametrize('change', ['normal_updates', 'new_wall', 'stop_ack', 'expired', 'changed_goal'])
def test_near_review_preserves_running_cursor_across_wheel_and_depth_updates(change):
    bench = ResumeBench()
    planner = bench.planner
    start = Pose(*bench.pose)
    with planner._cv:
        planner._publish(planner._input, (Segment(.30, 0.),), start, 'global_first_leg', 10.35, 0)
    route = planner.latest()
    bench.tick(10.06, (6., 6.))
    frame_a = frame(at=10.05)
    planner.submit_near_map(frame_a, epoch=SCOPE)
    bench.pose = (start.x+.009, 0., 0.)
    bench.tick(10.12, (7., 7.))
    planner.submit_near_map(frame(at=10.09), epoch=SCOPE)
    injected = []

    def arrive(*args, **kwargs):
        hit = pending_route_contact(*args, **kwargs)
        if injected:
            return hit
        injected.append(True)
        depth = frame(at=10.11)
        if change == 'new_wall':
            depth.cells[50, 31] = 1
        planner.submit_near_map(depth, epoch=SCOPE)
        if change == 'expired':
            bench.now = 10.36
        else:
            bench.now = 10.13
        motion = replace(planner._motion, feedback_at=bench.now-.001,
                         pose=Pose(start.x+.010, 0., 0.))
        if change == 'stop_ack':
            motion = replace(motion, route=None, acknowledged_motion=(0.,0.,0.))
        if change == 'changed_goal':
            planner.submit(replace(planner._input.goal, heading=-1., station_xy=(0.,-1.), evidence_at=bench.now),
                           None, session_id='run', epoch=SCOPE, pose=motion.pose)
        planner.set_motion(motion)
        return hit

    with patch("attue.unified_routes.pending_route_contact", arrive):
        renewed = planner._renew_checked_edge(route, frame_a)
    assert injected and planner.latest() is route
    if change != 'normal_updates':
        assert not renewed and planner.execution_deadline(route) == 10.35
        return
    assert renewed and planner.execution_deadline(route) == pytest.approx(10.80)
    progress = bench.executor.follower._fraction
    bench.pose = (start.x+.015, 0., 0.)
    sent = len(bench.requests)
    bench.tick(10.35, (7., 7.))
    assert bench.executor._acknowledged_route is route
    assert bench.executor.follower._fraction >= progress
    assert bench.requests[sent:] and all(not intent.stop for intent in bench.requests[sent:])


@pytest.mark.parametrize('change', ['clear', 'target_refreshed', 'obstacle', 'turn_away', 'shorter', 'same_depth'])
def test_slow_advance_renews_time_before_old_arc_brakes(change):
    """A new view can cover the entire remaining edge before the axle advances 3 cm."""
    bench = ResumeBench()
    planner = bench.planner
    start = Pose(*bench.pose)
    leg = Segment(.30, 0.)
    if change == 'target_refreshed':
        planner.submit(replace(bench.goal, valid_until=10.35), None, session_id='run', epoch=SCOPE, pose=start)
    with planner._cv:
        planner._publish(planner._input, (leg,), start, 'global_first_leg', 10.35, 0)
    old = planner.latest()
    bench.tick(10.06, (6., 6.))
    bench.pose = (start.x+.008, start.y, start.yaw)
    bench.tick(10.12, (6., 6.))
    motion = planner._motion
    assert motion.route is old and 0 < motion.fraction < .03
    source = frame(at=9.6 if change == 'same_depth' else 10.10)
    planner.submit_near_map(source, epoch=SCOPE)
    goal = planner._input.goal
    edge, _, _ = check_local_leg(motion, motion.pose, _near_goal_legs(goal, motion.pose)[0],
                                 source, None, bench.now, clearance=.1)
    assert edge == leg
    until, _ = continuation_deadline(source, motion, goal)
    candidate = _LocalCandidate(planner._input, source, motion.pose,
                                Segment(.21, 0.) if change == 'shorter' else edge, until,
                                planner._fence, motion, None, .1, None, bench.now)
    if change == 'target_refreshed':
        assert candidate.deadline == old.valid_until
        planner.submit(replace(bench.goal, evidence_at=10.11), None, session_id='run', epoch=SCOPE, pose=motion.pose)
    if change == 'obstacle':
        obstacle = frame(at=10.11)
        obstacle.cells[50, 33] = 1
        planner.submit_near_map(obstacle, epoch=SCOPE)
    if change == 'turn_away':
        planner.submit(replace(goal, heading=-1., station_xy=(0., -1.), evidence_at=10.11),
                       None, session_id='run', epoch=SCOPE, pose=motion.pose)
    if change not in ('clear', 'target_refreshed'):
        assert not planner._offer_first_leg(candidate)
        assert planner.latest() is old
        return
    assert planner._offer_first_leg(candidate)
    renewed = planner.latest()
    assert renewed.start == motion.pose and renewed.valid_until == pytest.approx(10.85)
    sent = len(bench.requests)
    bench.tick(10.28, (6., 6.))
    assert bench.requests[sent:] and all(not intent.stop for intent in bench.requests[sent:])
    assert bench.executor._acknowledged_route is renewed


@pytest.mark.parametrize("case", [
    "expiring_long_route", "short_route", "expired_history", "expired_raster", "new_near_obstacle",
    "new_history_obstacle",
])
def test_rolling_overlap_uses_only_the_proved_distance_and_time(case):
    bench = ResumeBench()
    planner = bench.planner
    long_route = case == "expiring_long_route"
    with planner._cv:
        planner._publish(planner._input, (Segment(1.2 if long_route else .3, 0.),), START,
                         "follow_station" if long_route else "global_first_leg", 10.43 if long_route else 10.74, 0)
    old = planner.latest()
    bench.tick(10.06, (8., 8.))
    bench.pose = (.13 if long_route else .22, 0., 0.)
    bench.tick(10.25, (8., 8.))
    assert bench.executor._acknowledged_route is old
    progress = planner._motion
    if not long_route:
        history = frame(at=8. if case == "expired_history" else 10.05)
        planner._geometry = _MapHistory(.1).update(history, SCOPE, 1)
        planner._map_revision = 1
        # The full raster is published to the planner independently of history fusion.
        full_frame = frame(at=8. if case == "expired_raster" else 10.05)
        assert planner.submit_map(full_frame, epoch=SCOPE) == (case != "expired_raster")

    # The next 30 cm overlap the current route but extend past the short route's endpoint.
    planner.submit_near_map(frame(at=10.03 if long_route else 9.70), epoch=SCOPE)
    near = planner._near_map
    data = planner._input
    desired, *_ = _near_goal_legs(data.goal, progress.pose)
    leg, reason, contact = check_local_leg(progress, progress.pose, desired, near, planner._geometry,
                                            bench.now, clearance=.1)
    assert reason == "verified" and leg.distance == pytest.approx(.3)
    deadline, _ = continuation_deadline(near, progress, data.goal)
    candidate = _LocalCandidate(data, near, progress.pose, leg, deadline, planner._fence,
                                progress, planner._geometry, .1, contact, bench.now)
    if case in ("new_near_obstacle", "new_history_obstacle"):
        obstacle = frame(at=10.24)
        obstacle.cells[50, 34] = 1
        if case == "new_near_obstacle":
            planner.submit_near_map(obstacle, epoch=SCOPE)
        else:
            planner._geometry = _MapHistory(.1).update(obstacle, SCOPE, 2)
            planner._map_revision = 2

    if case in ("expired_history", "expired_raster", "new_near_obstacle", "new_history_obstacle"):
        assert not planner._offer_first_leg(candidate)
        assert planner.latest() is old
        return

    assert planner._offer_first_leg(candidate)
    new = planner.latest()
    assert new.revision > old.revision and new.segments == (leg,)
    assert new.valid_until == pytest.approx(deadline if long_route else data.goal.valid_until)
    sent = len(bench.requests)
    bench.pose = (bench.pose[0] + .015, 0., 0.)
    bench.tick(10.31, (8., 8.))
    pair, = bench.requests[sent:]
    assert min(pair.left_rpm, pair.right_rpm) > 0
    assert bench.executor._acknowledged_route is new


def test_long_route_early_exchange_requires_overlap_and_later_execution_deadline():
    bench = ResumeBench()
    planner = bench.planner
    with planner._cv:
        planner._publish(planner._input, (Segment(1.2, 0.),), START, "follow_station", 10.43, 0)
    bench.tick(10.06, (8., 8.))
    bench.pose = (.13, 0., 0.)
    bench.tick(10.25, (8., 8.))
    current, motion = planner.latest(), planner._motion
    near = frame(at=10.03)
    candidate = _LocalCandidate(planner._input, near, motion.pose, Segment(.30, 0.), 10.78,
                                planner._fence, motion, None, .1, None, bench.now)
    assert planner._needs_first_leg(current, planner._input, motion, candidate, bench.now)
    for other in (replace(candidate, segment=Segment(-.30, 0.)),
                  replace(candidate, segment=Segment(.30, .25)),
                  replace(candidate, deadline=current.valid_until)):
        assert not planner._needs_first_leg(current, planner._input, motion, other, bench.now)


def test_full_route_with_184ms_left_does_not_stop_a_rolling_pair():
    """CAP1568 timing on a clear straight corridor, through the planner and paired writer."""
    bench = ResumeBench()
    planner = bench.planner
    solving, deliver = threading.Event(), threading.Event()
    destination = replace(bench.goal, target_xy=(3.49, 0.), station_xy=(1.09, 0.))
    planner.submit(destination, None, session_id='run', epoch=SCOPE, pose=START)

    def delayed_solve(*args, **kwargs):
        solving.set()
        assert deliver.wait(4.)
        return _solve(*args, **kwargs)

    # The older full map can still produce an answer while the moving car
    # has a longer-lived route supported by newer evidence.
    with patch('attue.unified_routes._solve', delayed_solve):
        planner.start()
        try:
            planner.submit_map(frame(at=8.934), epoch=SCOPE)
            assert solving.wait(2.)
            with planner._cv:
                planner._publish(planner._input, (Segment(.95, 0.),), START, 'follow_station',
                                 10.735, planner._map_revision, environment_until=10.735)
            active = planner.latest()
            bench.tick(10.06, (12., 12.))
            bench.tick(10.24, (16., 16.))
            assert bench.executor._acknowledged_route is active
            bench.now = 10.25
            deliver.set()
            wait_for(lambda: any(row.get('reason') == 'kept_rolling_prefix' for _, row in bench.events))
            assert planner.latest() is active
            before = len(bench.requests)
            # The later control beat is inside the discarded offer's braking window.
            bench.tick(10.31, (16., 16.))
            bench.tick(10.415, (16., 16.))
            assert bench.requests[before:]
            assert all(not r.stop and min(r.left_rpm, r.right_rpm) > 0 for r in bench.requests[before:])
            assert min(bench.last_command()[wheel] for wheel in ('left_rpm', 'right_rpm')) > 0
        finally:
            deliver.set()
            planner.close()


def test_direct_offer_with_older_depth_does_not_shorten_a_moving_corridor():
    bench = ResumeBench()
    planner = bench.planner
    planner._geometry = _MapHistory(.1).update(frame(at=8.8), SCOPE, 1)
    planner._map_revision = 1
    planner._delivery_horizon = .9
    assert planner.submit_map(frame(at=9.4), epoch=SCOPE)
    with planner._cv:
        planner._publish(planner._input, (Segment(.85, 0.),), START, 'follow_station',
                         11., 1, environment_until=11.)
    active = planner.latest()
    bench.tick(10.24, (8., 8.))
    bench.now = 10.25
    budget = planner._motion.execution_budget
    assert planner._motion.route is active and budget.seconds_to_brake > 1.
    assert planner._renewal_due(budget, planner.execution_deadline(active), bench.now)
    with patch.object(planner, '_checked_publication', wraps=planner._checked_publication) as check:
        planner._offer_direct_from_raw(planner._input, planner._geometry, planner._raw_frame, planner._fence)
    check.assert_not_called()
    assert planner.latest() is active
