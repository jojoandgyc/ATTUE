"""Follow a checked overlap through the planner and the paired wheel writer."""
from dataclasses import replace
import threading
from unittest.mock import patch

import pytest

from attue.planner import Segment
from attue.unified_continuation import check_local_leg, continuation_deadline
from attue.unified_routes import _LocalCandidate, _MapHistory, _near_goal_legs, _solve
from test_feedback_path_resume import ResumeBench
from test_unified_routes import SCOPE, START, frame, wait_for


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
