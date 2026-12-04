"""Direct full-raster routes and arbitration during delayed map fusion."""
from dataclasses import replace
import threading
from unittest.mock import patch

import pytest

from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute
from attue.unified_local import raw_supports_rolling_sweeps
from attue.unified_routes import UnifiedRoutePlanner, _MapHistory, _keeps_rolling_prefix, _solve
from test_unified_first_leg import CONTEXT, stopped
from test_unified_routes import SCOPE, START, frame, goal, wait_for


def test_global_solver_can_finish_while_raw_route_is_still_being_checked():
    clock = [9.]
    sweeping, solved, fusing = threading.Event(), threading.Event(), threading.Event()
    release_sweep, release_fusion = threading.Event(), threading.Event()
    planner = UnifiedRoutePlanner(clock=lambda: clock[0])
    original_update = _MapHistory.update

    def build(history, observation, *args):
        if observation.stamp == 9.95:
            fusing.set()
            assert release_fusion.wait(4.)
        return original_update(history, observation, *args)

    def check(*args):
        sweeping.set()
        assert release_sweep.wait(4.)
        return raw_supports_rolling_sweeps(*args)

    def solve(*args, **kwargs):
        answer = _solve(*args, **kwargs)
        solved.set()
        return answer

    with patch.object(_MapHistory, 'update', build), patch('attue.unified_routes._solve', solve), \
            patch('attue.unified_routes.raw_supports_rolling_sweeps', check):
        planner.start()
        try:
            planner.submit(None, frame(at=8.65), **CONTEXT)
            wait_for(lambda: planner._geometry is not None)
            clock[0] = 10.
            planner.set_motion(stopped(9.99))
            planner.submit_map(frame(at=9.95), epoch=SCOPE)
            assert fusing.wait(2.)
            planner.submit(goal(), None, **CONTEXT)
            assert sweeping.wait(2.)
            assert solved.wait(1.)
            assert planner.latest() is None
            release_sweep.set()
            wait_for(lambda: planner.latest() is not None and planner.latest().segments)
        finally:
            release_sweep.set()
            release_fusion.set()
            planner.close()


@pytest.mark.parametrize('change,keep', [
    ('same_arc', True), ('new_direction', False), ('obstacle', False),
    ('lower_speed', False), ('shorter_goal', False),
])
def test_two_full_follow_routes_compete_on_travel_and_braking_time(change, keep):
    target = goal()
    current = GlobalRoute('run', SCOPE, 188, 4, START, (Segment(1., .02),), 10.485,
                          reason='follow_station', source_goal=target)
    path = replace(current, revision=189, segments=(Segment(1.1, .02),), valid_until=10.184)
    if change == 'new_direction':
        path = replace(path, segments=(Segment(1.1, -.45),))
    elif change == 'obstacle':
        path = replace(path, reason='measured_route_limit')
    elif change == 'lower_speed':
        path = replace(path, speed_limit_rpm=6.)
    elif change == 'shorter_goal':
        path = replace(path, segments=(Segment(.10, .002),))
    wheels = stopped(9.99, route=current, velocity=.15, peak_rpm=17.,
                     acknowledged_motion=(.15, 0., 17.))
    assert _keeps_rolling_prefix(current, current.segments[0], current.valid_until,
                                 path, target, wheels, 10.) is keep


@pytest.mark.parametrize('incoming,duration,new_map,keep', [
    (Segment(1.12739, .06412), .299, False, True),  # CAP542: 0.15 mm less projected travel
    (Segment(1.155, .048), .163, False, True),      # CAP546: small curvature change far down the arc
    (Segment(1.155, .048), .163, True, False),      # changed geometry needs the stricter full comparison
    (Segment(1.10, .05), .163, False, False),       # the nearer endpoint is a real change
    (Segment(1.155, -.35), .163, False, False),     # the next usable stretch turns the other way
])
def test_moving_full_arc_comparison_at_the_wheel_pose(incoming, duration, new_map, keep):
    target = goal()
    remaining = Segment(1.12754, .07360)
    current = GlobalRoute('run', SCOPE, 112, 48, START, (remaining,), 10.432,
                          reason='follow_station', source_goal=target)
    candidate = replace(current, revision=113, map_revision=49 if new_map else 48,
                        segments=(incoming,), valid_until=10. + duration)
    wheels = stopped(9.99, route=current, velocity=.313, peak_rpm=24.,
                     acknowledged_motion=(.327, 0., 24.))
    assert _keeps_rolling_prefix(current, remaining, current.valid_until,
                                 candidate, target, wheels, 10.) is keep


@pytest.mark.parametrize('kind,wall', [('follow', False), ('search', False), ('follow', True)])
def test_unfused_full_depth_supplies_the_coarse_route_with_no_local_candidate(kind, wall):
    clock, commits = [10.], []
    merging, release = threading.Event(), threading.Event()
    checked = threading.Event()
    planner = UnifiedRoutePlanner(commits.append, clock=lambda: clock[0])
    base = frame(at=9.8)
    original = _MapHistory.update
    offer = planner._offer_direct_from_raw

    def build(history, observation, *args):
        if observation.cap == 200:
            merging.set()
            assert release.wait(4.)
        return original(history, observation, *args)

    def observe_offer(data, history, raw, fence, offer_first_leg):
        offer(data, history, raw, fence, offer_first_leg)
        if raw is not None and raw.cap == 200:
            checked.set()

    with patch.object(_MapHistory, 'update', build), patch.object(planner, '_offer_direct_from_raw', observe_offer):
        planner.start()
        try:
            planner.submit(None, base, **CONTEXT)
            wait_for(lambda: planner._geometry is not None)
            clock[0] = 11.5
            axle = Pose(.03, 0., .3 if kind == 'search' else 0.)
            observation = replace(frame(at=11.46, wall=wall), cap=200)
            target = replace(goal(at=11.45, kind=kind), heading=-.6 if kind == 'search' else 0.)
            planner.set_motion(stopped(11.49, pose=axle))
            planner.submit(target, observation, **CONTEXT)
            assert merging.wait(2.) and checked.wait(2.)
            assert planner.error is None and planner._local_candidate is None
            if wall:
                assert not commits
            else:
                route, = commits
                assert route.start == axle and route.revision > 0
                assert route.valid_until == target.valid_until
                if kind == 'search':
                    assert route.reason == 'search_heading'
                    assert route.segments[0].angle == pytest.approx(-.9)
                else:
                    assert route.reason == 'follow_station'
                    assert route.segments == (Segment(2.97, 0.),)
        finally:
            release.set()
            planner.close()


def test_search_keeps_world_heading_after_residual_rotation_moves_the_axle():
    entered, release = threading.Event(), threading.Event()
    commits = []
    planner = UnifiedRoutePlanner(commits.append, clock=lambda: 10.)
    goal_left = replace(goal(kind='search'), heading=-.65)
    axle = Pose(.13, .02, .32)

    def solve(goal, pose, *args, **opts):
        assert pose == START
        answer = _solve(goal, pose, *args, **opts)
        entered.set()
        assert release.wait(3.)
        return answer

    with patch('attue.unified_routes._solve', solve):
        planner.start()
        try:
            planner.submit(goal_left, frame(), **CONTEXT)
            assert entered.wait(2.)
            planner.set_motion(stopped(9.99, pose=axle, yaw_rate=.25, peak_rpm=8.,
                                       acknowledged_motion=(0., 0., 0.)))
            release.set()
            wait_for(lambda: commits)
            route = commits[0]
            assert route.reason == 'search_heading' and route.start == axle
            assert route.segments[0].angle == pytest.approx(-.97)
            assert route.segments[0].advance(axle).yaw == pytest.approx(goal_left.heading)
            assert planner.error is None
        finally:
            release.set()
            planner.close()


@pytest.mark.parametrize('change', ['obstacle', 'expired'])
def test_coarse_route_commit_rechecks_depth_arriving_during_sweep_and_uses_original_deadline(change):
    clock, rows = [9.], []
    sweeping, release_sweep, release_history = (threading.Event() for _ in range(3))
    planner = UnifiedRoutePlanner(clock=lambda: clock[0], trace=lambda _, **fields: rows.append(fields))
    original_update = _MapHistory.update

    def build(history, observation, *args):
        if observation.stamp == 9.95:
            assert release_history.wait(4.)
        return original_update(history, observation, *args)

    def sweep(*args):
        verified = raw_supports_rolling_sweeps(*args)
        sweeping.set()
        assert release_sweep.wait(4.)
        return verified

    with patch.object(_MapHistory, 'update', build), patch('attue.unified_routes.raw_supports_rolling_sweeps', sweep):
        planner.start()
        try:
            planner.submit(None, frame(at=8.65), **CONTEXT)
            wait_for(lambda: planner._geometry is not None)
            clock[0] = 10.
            target = replace(goal(), valid_until=13.)
            planner.set_motion(stopped(9.99))
            planner.submit(target, frame(at=9.95), **CONTEXT)
            assert sweeping.wait(2.)
            if change == 'obstacle':
                planner.submit_near_map(frame(at=10., wall=True), epoch=SCOPE)
            else:
                clock[0] = 11.5
                planner.set_motion(stopped(11.49))
            release_sweep.set()
            wait_for(lambda: any(row.get('phase') == 'direct_route_deferred' for row in rows))
            assert all(row.get('phase') != 'direct_route_from_raw' for row in rows)
            assert planner.error is None
        finally:
            release_sweep.set()
            release_history.set()
            planner.close()


def test_new_obstacle_in_tail_lets_global_publisher_deliver_ready_first_leg_on_retry():
    clock, log = [9.], []
    swept, resume, allow_fusion = (threading.Event() for _ in range(3))
    planner = UnifiedRoutePlanner(lambda r: log.append(('published', r.reason)), clock=lambda: clock[0],
                                  trace=lambda _, **r: log.append((r.get('phase'), r.get('reason'))))
    update = _MapHistory.update

    def fuse(history, raw, *args):
        if raw.stamp == 9.95:
            assert allow_fusion.wait(4.)
        return update(history, raw, *args)

    def check(*args):
        result = raw_supports_rolling_sweeps(*args)
        swept.set()
        assert resume.wait(4.)
        return result

    with patch.object(_MapHistory, 'update', fuse), patch('attue.unified_routes.raw_supports_rolling_sweeps', check):
        planner.start()
        try:
            planner.submit(None, frame(at=8.65), **CONTEXT)
            wait_for(lambda: planner._geometry is not None)
            clock[0] = 10.
            planner.set_motion(stopped(9.99))
            planner.submit(goal(), frame(at=9.95), **CONTEXT)
            assert swept.wait(2.)
            # This newer wall is 2 m ahead. It crosses the long route but
            # clears the footprint swept by the first 30 cm of travel.
            planner.submit_near_map(frame(at=10., wall=True), epoch=SCOPE)
            wait_for(lambda: planner._local_candidate is not None)
            resume.set()
            wait_for(lambda: any(phase == 'direct_route_deferred' for phase, _ in log))
            assert log.index(('published', 'global_first_leg')) < log.index(
                ('direct_route_deferred', 'first_leg_published_first'))
            assert not any(reason == 'follow_station' for phase, reason in log if phase == 'published')
            assert planner.error is None
        finally:
            resume.set()
            allow_fusion.set()
            planner.close()
