"""Exercise a normal distance hold delivered between the two wheel writes."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import threading
from types import SimpleNamespace

import pytest

from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute
from attue.unified_motor import UnifiedExecutor
from attue.unified_routes import UnifiedRoutePlanner
from test_feedback_path_resume import ResumeBench
from test_unified_execution import Axle
from test_unified_pipeline import Intent
from test_unified_routes import SCOPE, frame, goal, wait_for


@pytest.mark.parametrize("boundary", ["expired", "endpoint", "obstacle"])
def test_route_published_during_pose_lookup_controls_this_wheel_write(boundary):
    bench = ResumeBench()
    if boundary == "expired":
        with bench.planner._cv:
            bench.planner._publish(bench.planner._input, bench.route.segments, bench.route.start,
                                   "follow_station", 10.45, 0)
        bench.tick(10.10, bench.executor.last_pair)
        at = 10.46
    else:
        bench.pose = (.8, 0., 0.)  # End of the acknowledged route.
        at = 10.10

    def lookup(at):
        bench.world.pose_at = lambda _: bench.pose
        if boundary == "obstacle":
            bench.publish(legs=(), restrict=True)
        else:
            bench.publish(start=Pose(*bench.pose), legs=(Segment(.3, 0.),))
        return bench.pose

    bench.world.pose_at = lookup
    sent = len(bench.requests)
    bench.tick(at, bench.executor.last_pair)
    new_requests = bench.requests[sent:]
    assert len(new_requests) == 1
    if boundary == "obstacle":
        assert new_requests[0].stop and new_requests[0].reason == "measured_route_limit"
    else:
        assert min(new_requests[0].left_rpm, new_requests[0].right_rpm) > 0
        assert bench.executor._acknowledged_route is bench.planner.latest()


def test_equal_wheel_pair_keeps_the_acknowledged_route_until_replacement_reaches_wire():
    now = [10.]
    a = GlobalRoute("run", SCOPE, 1, 1, Pose(0., 0., 0.), (Segment(1., 0.),), 15.)
    latest = [a]
    executed, progress, sent = [], [], []
    routes = SimpleNamespace(latest=lambda: latest[0], executing=executed.append, set_motion=progress.append)
    state = SimpleNamespace(routes=routes, world=SimpleNamespace(epoch=SCOPE, pose_at=lambda t: (0., 0., 0.)),
                            motion_scope=lambda t: ("run", SCOPE, None))
    wire = SimpleNamespace(write=lambda intent: sent.append(intent) or dict(acknowledged=True, dispatched=True))
    config = SimpleNamespace(max_rpm=5, acceleration_rpm_s=100, deceleration_rpm_s=60)
    writer = UnifiedExecutor(wire, Axle(), config, state, SimpleNamespace(emit=lambda *args, **kwargs: None),
                             threading.Event(), Intent, None, clock=lambda: now[0])

    def tick(at):
        now[0] = at
        writer.history.append((at, *(writer.last_pair or (0, 0)), True))
        writer.tick()

    tick(10.)
    assert len(sent) == 1 and writer.last_pair == (5, 5)
    latest[0] = replace(a, revision=2)
    tick(10.01)
    assert len(sent) == 1 and executed == [1]
    assert progress[-1].route is a
    tick(10.051)
    assert len(sent) == 2 and executed == [1, 2]
    assert progress[-1].route is latest[0] and progress[-1].execution_budget is not None


def test_wire_stop_after_cancelled_write_resets_the_next_route_ramp():
    now = [10.]
    a = GlobalRoute("run", SCOPE, 1, 1, Pose(0., 0., 0.), (Segment(1., 0.),), 15.)
    latest, deadline, sent = [a], [15.], []
    routes = SimpleNamespace(latest=lambda: latest[0], execution_deadline=lambda route: deadline[0],
                             executing=lambda revision: None, set_motion=lambda progress: None)
    state = SimpleNamespace(routes=routes, world=SimpleNamespace(epoch=SCOPE, pose_at=lambda t: (0., 0., 0.)),
                            motion_scope=lambda t: ("run", SCOPE, None))
    def write(intent):
        if intent.capture_id == 2:
            deadline[0] = now[0]  # Revocation after planning, before SPEED.
        writer.guard(intent)
        sent.append(intent)
        return dict(dispatched=True, acknowledged=True)

    cfg = SimpleNamespace(max_rpm=24, acceleration_rpm_s=100, deceleration_rpm_s=60)
    writer = UnifiedExecutor(SimpleNamespace(write=write), Axle(), cfg, state,
                             SimpleNamespace(emit=lambda *args, **kwargs: None),
                             threading.Event(), Intent, None, clock=lambda: now[0])
    def tick():
        now[0] += .051
        writer.history.append((now[0], *(writer.last_pair or (0, 0)), True))
        writer.tick()

    for _ in range(6):
        tick()
    assert writer.last_pair == (24, 24)
    latest[0] = replace(a, revision=2, source_cap=2)
    with pytest.raises(RuntimeError, match="new_action_revoked_pair") as revoked:
        tick()
    assert revoked.value.decision_detail == "route_execution_deadline"
    # The board loop writes and confirms STOP in its cancellation handler.
    writer.last_pair, writer.last_write = (0, 0), now[0]
    latest[0] = replace(a, revision=3, source_cap=3)
    deadline[0] = 15.
    tick()
    assert (sent[-1].left_rpm, sent[-1].right_rpm) == (5, 5)


@pytest.mark.parametrize("hard_fence", [False, True])
def test_arrival_mid_pair_finishes_ordinary_write_but_measured_fence_cancels(hard_fence):
    clock = [10.]
    epoch = (1, 2)
    path = GlobalRoute("run", epoch, 1, 1, Pose(0., 0., 0.), (Segment(1., 0.),), 15.)
    latest = [path]
    published = []
    switched = []
    state = SimpleNamespace(
        routes=SimpleNamespace(latest=lambda: latest[0], executing=lambda revision: None,
                               set_motion=lambda progress: None),
        world=SimpleNamespace(epoch=epoch, pose_at=lambda now: (0., 0., 0.)),
        motion_scope=lambda now: ("run", epoch, None),
    )

    def write_pair(intent):
        if not intent.stop:
            writer.guard(intent, pair_start=True)
            if writer.sequence == 3:
                latest[0] = replace(path, segments=(), revision=2,
                                    restriction_revision=2 if hard_fence else 0,
                                    reason="near_route_obstructed" if hard_fence else "following_distance")
                switched.append(writer.urgent_stop_reason(clock[0]))
            writer.guard(intent)
        published.append(intent)
        return dict(dispatched=True, acknowledged=True, kind="stop" if intent.stop else "speed")

    config = SimpleNamespace(max_rpm=24, acceleration_rpm_s=100, deceleration_rpm_s=60)
    log = SimpleNamespace(emit=lambda event, **fields: json.dumps(fields, allow_nan=False))
    writer = UnifiedExecutor(SimpleNamespace(write=write_pair), Axle(), config, state, log,
                             threading.Event(), Intent, None, clock=lambda: clock[0])

    def tick():
        writer.history.append((clock[0], *(writer.last_pair or (0., 0.)), True))
        writer.tick()
        clock[0] += .051

    tick()
    tick()
    if hard_fence:
        with pytest.raises(RuntimeError, match="new_action_revoked_pair") as revoked:
            tick()
        assert revoked.value.decision_detail == "command_route_permission"
        assert switched == ["near_route_obstructed"]
        assert len(published) == 2
        return
    tick()
    assert switched == [None]
    assert len(published) == 3 and not published[-1].stop
    tick()
    assert published[-1].reason == "following_distance_braking"
    assert 0 < published[-1].left_rpm < published[-2].left_rpm
    for _ in range(10):
        tick()
        if published[-1].stop:
            break
    assert published[-1].stop and published[-1].reason == "following_distance"


@pytest.mark.parametrize("fresh_view", [True, False])
def test_feedback_refresh_waits_for_a_new_global_route(fresh_view):
    now = [10.]
    events = []
    requests = []

    def clock():
        return now[0]

    trace = lambda event, **fields: events.append((event, fields))
    routes = UnifiedRoutePlanner(clock=clock, trace=trace)
    state = SimpleNamespace(
        routes=routes,
        world=SimpleNamespace(epoch=SCOPE, pose_at=lambda now: (0., 0., 0.)),
        motion_scope=lambda now: ("run", SCOPE, None),
    )
    wire = SimpleNamespace(write=lambda intent: requests.append(intent) or dict(
        acknowledged=True, kind="stop" if intent.stop else "speed"))
    config = SimpleNamespace(max_rpm=24, acceleration_rpm_s=100, deceleration_rpm_s=60)
    writer = UnifiedExecutor(wire, Axle(), config, state,
                             SimpleNamespace(emit=lambda event, **fields: events.append((event, fields))),
                             threading.Event(), Intent, None, clock=clock)
    start = Pose(0., 0., 0.)
    routes.start()
    try:
        routes.submit(goal(), None, session_id="run", epoch=SCOPE, pose=start)
        with routes._cv:
            routes._publish(routes._input, (Segment(1., 0.),), start, "follow_station", 10.3, 0)
        writer.history.append((10., 0., 0., True))
        writer.tick()
        assert not requests[-1].stop

        # The original route was already used. This real feedback gap
        # retracts it, and the near worker first sees the depth while stopped.
        now[0] = 10.155
        writer.tick(force_hold_reason="wheel_history_gap")
        assert requests[-1].stop and requests[-1].reason == "wheel_history_gap"
        routes.submit_near_map(frame(at=10.12 if fresh_view else 9.), epoch=SCOPE)
        prior_requests = routes._global_replan

        now[0] = 10.25
        writer.history.append((10.249, 0., 0., True))
        with ThreadPoolExecutor(max_workers=1) as pool:
            with routes._cv:
                # Feedback recovery wakes the planner without waiting on it.
                pool.submit(writer.tick).result(timeout=2.)
        diagnostics = [fields for event, fields in events if event == "attue_route_tracking"]
        assert diagnostics[-1]["reason"] == "awaiting_route"
        assert not any(not request.stop for request in requests[1:])
        assert routes._global_replan == prior_requests + 1
        observed = "local_evidence" if fresh_view else "near_local_waiting"
        wait_for(lambda: any(fields.get("phase") == observed for _, fields in events))
        now[0] = 10.31
        writer.tick()
        if writer.follower.route is None:
            assert requests[-1].stop
        else:
            # A fresh near capture may win the race once the old route expires.
            first = writer.follower.route
            assert fresh_view and first.revision > 1 and first.reason == "global_first_leg"
            assert first.segments == (Segment(.3, 0.),) and not requests[-1].stop
        routes.submit_map(frame(at=now[0]), epoch=SCOPE)
        wait_for(lambda: routes.latest().revision > 1 and routes.latest().reason == "follow_station")
        now[0] += .051
        writer.history.append((now[0], *writer.last_pair, True))
        writer.tick()
        assert not requests[-1].stop and min(writer.last_pair) > 0
        assert writer.follower.route is routes.latest() and routes._executing == routes.latest().revision
        assert sum(event == "attue_wheel_feedback_restored" for event, _ in events) == 1
        assert not routes.error
    finally:
        routes.close()
