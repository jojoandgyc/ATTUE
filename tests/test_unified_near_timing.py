"""Separate depth ingress, near validation and publication even on reused evidence."""
from dataclasses import replace
import threading

import pytest

from attue.unified_continuation import RouteProgress
from attue.unified_routes import UnifiedRoutePlanner
from test_unified_routes import SCOPE, START, frame, goal


def test_near_timing_uses_source_clock_and_records_candidate_only(monkeypatch):
    import attue.unified_routes as routes

    now = [10.]
    ready = threading.Event()
    recorded = []
    original_check = routes.check_current_leg

    def check(*args, **kwargs):
        result = original_check(*args, **kwargs)
        now[0] = 10.08
        return result

    def trace(event, **row):
        if event == "attue_route_map" and row["phase"] == "near_check_timing":
            recorded.append(row)
            ready.set()

    monkeypatch.setattr(routes, "check_current_leg", check)
    planner = UnifiedRoutePlanner(clock=lambda: now[0], trace=trace)
    source = replace(frame(at=9.80), hub_ready_at=9.90, grid_started_at=9.92,
                     grid_finished_at=9.98, projection_cpu_ms=6.5)
    try:
        planner.submit_near_map(source, epoch=SCOPE)
        planner.submit(goal(), None, session_id="run", epoch=SCOPE, pose=START)
        planner.set_motion(RouteProgress(None, START, 0, 0., 9.99, 0., 0., 0., 60.,
                                         scope=("run", SCOPE)))
        now[0] = 10.03
        planner.start()
        assert ready.wait(2.)
        row = recorded[0]
        assert row["cap"] == source.cap and row["target_cap"] == goal().cap
        assert row["capture_to_delivery_ms"] == pytest.approx(200.)
        assert (row["hub_ready_at"], row["grid_started_at"], row["grid_finished_at"],
                row["near_delivery_at"], row["projection_cpu_ms"]) == (9.90, 9.92, 9.98, 10., 6.5)
        assert row["delivery_to_snapshot_ms"] == pytest.approx(30.)
        assert row["age_ms"] == pytest.approx(280.)
        assert row["snapshot_at"] < row["commit_at"] and row["check_wall_ms"] > 0.
        assert row["check_thread_cpu_ms"] > 0. and row["commit_lock_wait_ms"] >= 0.
        assert row["commit_result"] == "candidate_ready"
        assert row["published_revision"] is None and planner.latest() is None
    finally:
        planner.close()


@pytest.mark.parametrize("during_check", [False, True])
def test_fresh_wheel_sample_retries_waiting_leg_without_another_image(monkeypatch, during_check):
    import attue.unified_routes as routes

    old = RouteProgress(None, START, 0, 0., 9.80, .05, 0., 4., 60.,
                        acknowledged_motion=(.05, 0., 4.), scope=("run", SCOPE))
    fresh = replace(old, feedback_at=9.99)
    waiting, ready = threading.Event(), threading.Event()
    original = routes.check_current_leg

    def check(progress, *args, **kwargs):
        outcome = original(progress, *args, **kwargs)
        if during_check and progress is old:
            planner.set_motion(fresh)
        return outcome

    def trace(event, **row):
        if event == "attue_route_map" and row["phase"] == "near_check_timing":
            if row["commit_result"] == "wheel_feedback_unavailable":
                waiting.set()
            elif row["commit_result"] == "candidate_ready":
                ready.set()

    monkeypatch.setattr(routes, "check_current_leg", check)
    planner = UnifiedRoutePlanner(clock=lambda: 10., trace=trace)
    try:
        planner.submit_near_map(frame(at=9.85), epoch=SCOPE)
        planner.submit(goal(), None, session_id="run", epoch=SCOPE, pose=START)
        planner.set_motion(old)
        planner.start()
        assert waiting.wait(2.)
        if not during_check:
            planner.set_motion(old)
            assert not planner._near_ready.is_set()
            planner.set_motion(fresh)
        assert ready.wait(2.)
        assert planner._local_candidate.motion is fresh
        assert planner._local_candidate.deadline == pytest.approx(9.85 + routes.NEAR_DEPTH_MAX_AGE_S)
        planner.set_motion(replace(fresh, feedback_at=10.))
        assert not planner._near_ready.is_set()
    finally:
        planner.close()


@pytest.mark.parametrize("expired", [False, True])
def test_direction_retry_waits_for_both_measured_and_acknowledged_motion(expired):
    now = [10.]
    waiting, ready = threading.Event(), threading.Event()
    backward = RouteProgress(None, START, 0, 0., 9.99, -.05, 0., 4., 60.,
                             acknowledged_motion=(-.05, 0., 4.), scope=("run", SCOPE))

    def trace(event, **row):
        if event == "attue_route_map" and row["phase"] == "near_check_timing":
            if row["commit_result"] == "wheel_direction_changed":
                waiting.set()
            elif row["commit_result"] == "candidate_ready":
                ready.set()

    planner = UnifiedRoutePlanner(clock=lambda: now[0], trace=trace)
    try:
        planner.submit_near_map(frame(at=9.85), epoch=SCOPE)
        planner.submit(goal(), None, session_id="run", epoch=SCOPE, pose=START)
        planner.set_motion(backward)
        planner.start()
        assert waiting.wait(2.)
        now[0] = 10.61 if expired else 10.05
        measured_forward = replace(backward, feedback_at=now[0], velocity=.05)
        planner.set_motion(measured_forward)
        assert not planner._near_ready.is_set()
        paired = replace(measured_forward, acknowledged_motion=(.05, 0., 4.))
        planner.set_motion(paired)
        if expired:
            assert planner._near_waiting_wheels is None
            assert not planner._near_ready.is_set()
            assert planner._local_candidate is None
        else:
            assert ready.wait(2.)
            assert planner._local_candidate.motion is paired
    finally:
        planner.close()
