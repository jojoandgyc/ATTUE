"""A near hint uses the live frame's time; older measured obstacles can still block it."""
from dataclasses import replace
import threading

import pytest

from attue.planner import Segment
from attue.unified_continuation import NEAR_DEPTH_MAX_AGE_S, RouteProgress
from attue.unified_local import check_current_leg, recheck_join_braking
from attue.unified_routes import UnifiedRoutePlanner
from test_unified_local import NOW, START, paint, view
from test_unified_routes import SCOPE, goal


def stopped():
    return RouteProgress(None, START, 0, 0., 9.98, 0., 0., 0., 60., scope=("run", SCOPE))


def side_view():
    latest = view(stamp=9.80)
    paint(latest, 3., 3.3, 2., 2.5, 0)
    return latest


@pytest.mark.parametrize("stamp", [9.26, 9.62])
def test_pivot_hint_uses_current_frame_deadline_without_granting_motion(stamp):
    trace = []
    finished = threading.Event()

    def observe(event, **row):
        if event == "attue_route_map" and row["phase"] == "near_check_timing":
            trace.append(row)
            finished.set()

    planner = UnifiedRoutePlanner(clock=lambda: NOW, trace=observe)
    try:
        planner.submit(replace(goal(kind="align"), heading=.20), None,
                       session_id="run", epoch=SCOPE, pose=START)
        planner.set_motion(stopped())
        planner.submit_near_map(view(fill=0, stamp=stamp), epoch=SCOPE)
        current = side_view()
        planner.submit_near_map(current, epoch=SCOPE)
        planner.start()
        assert finished.wait(2.)
        assert planner.latest() is None and trace[0]["published_revision"] is None
        candidate = planner._local_candidate
        assert candidate is not None and candidate.segment == Segment(0., .20)
        assert candidate.deadline == pytest.approx(current.stamp + NEAR_DEPTH_MAX_AGE_S)
    finally:
        planner.close()


def test_only_newer_conclusive_measurement_clears_a_recent_obstacle():
    previous = view(stamp=9.46)
    paint(previous, 1.28, 1.40, -.10, .10, 1)
    current = side_view()
    leg = Segment(.30, 0.)
    oldest = view(fill=0, stamp=9.26)
    newer = view(fill=0, stamp=9.62)
    checked, reason, _ = check_current_leg(stopped(), START, leg, current, None, NOW,
                                           clearance=.10, sources=(oldest, previous))
    assert checked is None and reason == "retained_route_obstructed"
    assert check_current_leg(stopped(), START, leg, current, None, NOW, clearance=.10,
                             sources=(newer, previous))[0] == leg


def test_latest_braking_motion_is_checked_against_measured_obstacles_in_unknown_space():
    progress = replace(stopped(), acknowledged_motion=(.4, 0., 20.))
    frame = side_view()
    leg = Segment(.30, 0.)
    assert recheck_join_braking(progress, START, leg, frame, None, NOW, clearance=.10)[0]
    paint(frame, 1.32, 1.36, -.03, .03, 1)
    allowed, reason, contact = recheck_join_braking(progress, START, leg, frame, None, NOW, clearance=.10)
    assert not allowed and reason == "near_braking_obstructed" and contact.frame is frame
