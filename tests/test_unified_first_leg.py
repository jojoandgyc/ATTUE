"""A global route may start on checked current depth while its history/tail is busy."""
from dataclasses import replace
import threading
from unittest.mock import patch

import pytest

from attue.planner import Pose, Segment
from attue.unified_continuation import RouteProgress
from attue.unified_execution import RouteFollower
from attue.unified_routes import UnifiedRoutePlanner, _same_destination, _solve, check_current_leg
from test_unified_execution import Axle
from test_unified_routes import SCOPE, START, frame, goal, wait_for


CONTEXT = dict(session_id="run", epoch=SCOPE, pose=START)


def stopped(at, **fields):
    return replace(RouteProgress(None, START, 0, 0., at, 0., 0., 0., 60.,
                                 (0., 0., 0.), ("run", SCOPE)), **fields)


@pytest.mark.parametrize("kind,position,heading,expected", [
    ("follow", (3., 0.), 0., Segment(.30, 0.)),
    ("follow", (-1., 0.), 0., Segment(-.30, 0.)),
    ("search", (0., 0.), -.60, Segment(0., -.25)),
    ("align", (0., 0.), .50, Segment(0., .25)),
])
def test_first_leg_while_full_solver_is_blocked_hands_off_to_tail(kind, position, heading, expected):
    started, release = threading.Event(), threading.Event()
    clock, commits = [10.], []
    p = UnifiedRoutePlanner(lambda r: commits.append((threading.current_thread().name, r)), clock=lambda: clock[0])
    def solve(*args, **kwargs):
        started.set()
        assert release.wait(4.)
        return _solve(*args, **kwargs)
    with patch("attue.unified_routes._solve", solve):
        p.start()
        try:
            g = replace(goal(kind=kind, xy=position), heading=heading)
            p.submit(g, frame(at=9.95), **CONTEXT)
            assert started.wait(2.)
            p.set_motion(stopped(9.99))
            p.submit_near_map(frame(at=9.98), epoch=SCOPE)
            wait_for(lambda: p.latest() is not None)
            first = p.latest()
            assert first.reason == "global_first_leg" and first.segments == (expected,)
            follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60)
            tick = dict(session_id="run", epoch=SCOPE, pose=START, measured_pair=(0., 0.))
            one = follower.tick(first, now=clock[0], **tick)
            assert one.left_rpm or one.right_rpm
            p.set_motion(stopped(9.99, route=first))
            for i in range(3):
                clock[0] += .01
                f = frame(at=clock[0])
                p.submit_near_map(f, epoch=SCOPE)
                wait_for(lambda: p._local_candidate and p._local_candidate.frame is f)
            release.set()
            wait_for(lambda: p.latest().revision > first.revision)
            full = p.latest()
            assert full.segments and abs(full.segments[0].distance or full.segments[0].angle) > abs(expected.distance or expected.angle)
            two = follower.tick(full, now=10.05, **tick)
            assert (two.left_rpm or two.right_rpm) and two.revision == full.revision
            assert [thread for thread, _ in commits] == ["attue-route-publication"] * 2
        finally:
            release.set()
            p.close()


@pytest.mark.parametrize("change", ["new_clear", "new_obstacle", "new_goal", "lost_goal", "epoch", "withdraw"])
def test_current_goal_and_all_intervening_images_are_checked_before_commit(change):
    selected, release, finished = threading.Event(), threading.Event(), threading.Event()
    next_check = threading.Event()
    clock, commits = [10.], []
    p = UnifiedRoutePlanner(commits.append, clock=lambda: clock[0])
    origin = frame(at=9.90)
    def swept(*args, **kwargs):
        answer = check_current_leg(*args, **kwargs)
        if args[3] is origin and not selected.is_set():
            selected.set()
            assert release.wait(4.)
        elif (args[3] is not origin and change in ("new_clear", "new_goal")
              and threading.current_thread().name == 'attue-near-candidate'):
            # The older checked segment must reach publication even while the
            # next optional candidate is still computing.
            assert next_check.wait(4.)
        return answer
    with patch("attue.unified_routes.check_current_leg", swept):
        def trace(_, **row):
            if row.get("phase") == "near_check_timing" and row.get("cap") != origin.cap:
                finished.set()
        p.trace = trace
        p.start()
        try:
            p.submit(goal(), None, **CONTEXT)
            p.set_motion(stopped(9.99))
            p.submit_near_map(origin, epoch=SCOPE)
            assert selected.wait(2.)
            next_frame = frame(at=9.98)
            if change == "new_obstacle":
                next_frame.cells[50, 32] = 1
            elif change == "new_goal":
                p.submit(replace(goal(at=10.01, xy=(3.,.008)), cap=101), None, **CONTEXT)
                clock[0] = 10.01
            elif change == "lost_goal":
                p.submit(None, None, **CONTEXT)
            elif change == "epoch":
                p.submit_near_map(next_frame, epoch=(2, 1))
            elif change == "withdraw":
                p.withdraw("run", SCOPE, START, "operator_pause")
            if change != "epoch":
                p.submit_near_map(next_frame, epoch=SCOPE)
            release.set()
            if change in ("new_clear", "new_goal"):
                wait_for(lambda: any(r.segments for r in commits))
                assert all(r.reason == "global_first_leg" for r in commits)
                assert p.latest().source_cap == (101 if change == "new_goal" else 100)
            else:
                if change != "epoch":
                    assert finished.wait(2.)
                assert not any(r.segments for r in commits)
            assert p.error is None
        finally:
            release.set()
            next_check.set()
            p.close()


def test_label_change_preserves_same_turn_and_rejects_reversal_and_exploration():
    a = replace(goal(kind="align", xy=(0., 0.)), heading=.4)
    b = replace(a, mode="search", evidence_at=10.1)
    assert _same_destination(a, b, START)
    assert not _same_destination(a, replace(b, heading=-.4), START)
    assert not _same_destination(a, replace(b, mode="explore"), START)
    assert not _same_destination(a, replace(b, identity=(2, 2, 3)), START)


def test_advancing_checked_first_leg_is_extended_before_it_runs_out():
    clock, commits = [10.], []
    p = UnifiedRoutePlanner(commits.append, clock=lambda: clock[0])
    p.start()
    try:
        p.submit(goal(), None, **CONTEXT)
        p.set_motion(stopped(9.99))
        p.submit_near_map(frame(at=9.98), epoch=SCOPE)
        wait_for(lambda: p.latest() is not None)
        first = p.latest()
        now, pose = 10.08, Pose(.13, 0., 0.)
        clock[0] = now
        p.set_motion(stopped(now-.01, route=first, fraction=.13/.30, pose=pose, velocity=.1,
                              peak_rpm=8., acknowledged_motion=(.1, 0., 8.)))
        p.submit_near_map(frame(at=10.06), epoch=SCOPE)
        wait_for(lambda: len(commits) == 2)
        following = p.latest()
        assert following.start == pose and following.segments == (Segment(.30, 0.),)
        assert first.segments[0].advance(first.start).x < following.segments[0].advance(following.start).x
        assert all(r.segments for r in commits) and p.error is None
    finally:
        p.close()


@pytest.mark.parametrize("case", ["no_ack", "expired_wheels", "holes", "reserved_for_brake", "explore"])
def test_first_edge_requires_evidence_for_goal_and_braking(case):
    done = threading.Event()
    def trace(_, **row):
        if row.get("phase") in ("near_check_timing", "near_local_waiting"):
            done.set()
    p = UnifiedRoutePlanner(clock=lambda: 10., trace=trace)
    p.start()
    try:
        g = goal(kind="explore") if case == "explore" else goal()
        p.submit(g, None, **CONTEXT)
        motion = stopped(9.80 if case == "expired_wheels" else 9.99)
        if case == "no_ack":
            motion = replace(motion, acknowledged_motion=None)
        p.set_motion(motion)
        p.submit_near_map(frame(at=9.40 if case == "reserved_for_brake" else 9.98,
                                fill=-1 if case == "holes" else 0), epoch=SCOPE)
        assert done.wait(2.)
        # Directly drain an available optional hint as well, avoiding an assertion
        # that relies on whether the publication thread happened to wake first.
        if p._local_candidate is not None:
            p._offer_first_leg(p._local_candidate)
        assert p.latest() is None and p.error is None
    finally:
        p.close()


def test_full_answer_cannot_overwrite_a_newer_real_obstacle():
    started, release, discarded = threading.Event(), threading.Event(), threading.Event()
    p = UnifiedRoutePlanner(clock=lambda: 10.,
                            trace=lambda _, **row: discarded.set() if row.get("reason") == "new_depth_blocks_candidate" else None)
    def solve(*args, **kwargs):
        started.set()
        assert release.wait(4.)
        return _solve(*args, **kwargs)
    with patch("attue.unified_routes._solve", solve):
        p.start()
        try:
            p.submit(goal(), frame(at=9.90), **CONTEXT)
            assert started.wait(2.)
            view = frame(at=9.98)
            view.cells[50, 32] = 1
            p.submit_near_map(view, epoch=SCOPE)
            release.set()
            assert discarded.wait(2.)
            assert p.latest() is None and p.error is None
        finally:
            release.set()
            p.close()


@pytest.mark.parametrize('kind,station,angle,expected', [
    ('search', (0., 0.), -.8, Segment(0., -.25)),
    ('follow', (-1., 0.), 0., Segment(-.30, 0.)),
])
def test_changed_goal_gets_new_path_after_old_full_map_expires(kind, station, angle, expected):
    clock = [10.]
    p = UnifiedRoutePlanner(clock=lambda: clock[0])
    p.start()
    try:
        p.submit(goal(), frame(at=9.85), **CONTEXT)
        wait_for(lambda: p.latest() is not None)
        old = p.latest()
        clock[0] = 11.55
        update = replace(goal(at=11.50, xy=station, kind=kind), heading=angle, cap=150)
        p.submit(update, None, **CONTEXT)
        p.set_motion(stopped(11.54))
        p.submit_near_map(frame(at=11.52), epoch=SCOPE)
        wait_for(lambda: p.latest().revision > old.revision)
        assert p.execution_deadline(old) < clock[0]
        assert p.latest().reason == 'global_first_leg'
        assert p.latest().source_cap == 150 and p.latest().segments == (expected,)
        assert p.latest().map_revision == old.map_revision
    finally:
        p.close()


@pytest.mark.parametrize("direction", (1., -1.))
def test_expired_last_centimetres_cannot_hide_a_new_checked_departure(direction):
    # Rev30 had 2.65 cm left at CAP477. The same person's new station was
    # farther away, while the expired remainder was too short to revalidate.
    clock = [10.]
    considered = threading.Event()
    def trace(_, **entry):
        if entry["phase"] == "near_check_timing" and entry.get("commit_result") == "candidate_ready":
            considered.set()
    p = UnifiedRoutePlanner(clock=lambda: clock[0], trace=trace)
    p.start()
    try:
        original = goal(xy=(direction*.16, 0.))
        p.submit(original, frame(at=9.9), **CONTEXT)
        wait_for(lambda: p.latest() is not None)
        old = p.latest()
        assert old.reason == "follow_station"
        clock[0] = 11.6
        axle = Pose(direction*.1335, 0., 0.)
        moved = replace(goal(at=11.55, xy=(direction*.27, 0.)), cap=477)
        p.submit(moved, None, **{**CONTEXT, "pose": axle})
        p.set_motion(stopped(11.59, pose=axle))
        p.submit_near_map(frame(at=11.57), epoch=SCOPE)
        assert considered.wait(2.)
        wait_for(lambda: p.latest().revision > old.revision)
        fresh = p.latest()
        assert fresh.reason == "global_first_leg" and fresh.source_cap == 477
        assert fresh.start == axle and len(fresh.segments) == 1
        assert fresh.segments[0].distance == pytest.approx(direction*.1365)
        assert p.execution_deadline(old) < clock[0]
    finally:
        p.close()


@pytest.mark.parametrize("case", [
    "forward", "reverse", "opposing", "turning", "different_person",
    "unconfirmed_stop", "obstruction", "too_late",
])
def test_expired_follow_uses_checked_first_leg_during_measured_coast(case):
    clock, records = [10.], []
    p = UnifiedRoutePlanner(clock=lambda: clock[0], trace=lambda _, **row: records.append(row))
    direction = -1. if case == "reverse" else 1.
    p.start()
    try:
        original = goal(xy=(direction*1.45, 0.))
        p.submit(original, frame(at=9.), **CONTEXT)
        wait_for(lambda: p.latest() is not None)
        old = p.latest()
        clock[0] = 10.7
        assert p.execution_deadline(old) < clock[0]
        newer = replace(goal(at=10.60, xy=(direction*1.7, -.014)), cap=1802)
        if case == "different_person":
            newer = replace(newer, identity=(1,2,4))
        if case == "too_late":
            newer = replace(newer, valid_until=10.89)
        feedback = (7.*direction, 6.*direction)
        if case == "opposing":
            feedback = (-7., -6.)
        if case == "turning":
            feedback = (-6., 7.)
        v, w = Axle().motion(*feedback)
        rolling = stopped(10.67, pose=Pose(direction*.23, 0., 0.),
                          velocity=v, yaw_rate=w, peak_rpm=max(map(abs, feedback)))
        if case == "unconfirmed_stop":
            rolling = replace(rolling, acknowledged_motion=(v, w, rolling.peak_rpm))
        p.submit(newer, None, **{**CONTEXT, "pose": rolling.pose})
        p.set_motion(rolling)
        depth = replace(frame(at=10.57), cap=1812)
        if case == "obstruction":
            depth.cells[50,34] = 1
        p.submit_near_map(depth, epoch=SCOPE)
        wait_for(lambda: any(r.get("phase") == "near_check_timing" for r in records))
        if case in ("forward", "reverse"):
            wait_for(lambda: p.latest() is not old)
            new = p.latest()
            assert new.source_cap == 1802 and new.reason == "global_first_leg"
            follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60)
            follower.sync_acknowledged_pair((0., 0.))
            cmd = follower.tick(new, now=clock[0], session_id="run", epoch=SCOPE,
                                pose=rolling.pose, measured_pair=feedback)
            assert direction*cmd.left_rpm > 0. and direction*cmd.right_rpm > 0.
        else:
            if p._local_candidate is not None:
                p._offer_first_leg(p._local_candidate)
            assert p.latest() is old or not p.latest().segments
        assert p.error is None
    finally:
        p.close()


@pytest.mark.parametrize("new_wall", (False, True), ids=("fresh-target", "wall-before-wheel-ack"))
def test_expired_long_route_review_cannot_hold_or_overwrite_a_checked_first_edge(new_wall):
    from attue.unified_local import review_committed_view
    from attue.unified_routes import _MapHistory

    clock, commits, traces = [10.], [], []
    reviewing, release = threading.Event(), threading.Event()
    planner = UnifiedRoutePlanner(commits.append, clock=lambda: clock[0], trace=lambda _, **row: traces.append(row))
    raw = replace(frame(at=10.65), cap=410)
    first_depth = replace(frame(at=10.68), cap=417)
    original_update = _MapHistory.update

    def blocked_fusion(history, view, *args):
        if view is raw:
            assert release.wait(4.)
        return original_update(history, view, *args)

    def review(route, pose, motion, view, now, **options):
        if view is raw and threading.current_thread().name == 'attue-remainder-review':
            reviewing.set()
            assert release.wait(4.)
        return review_committed_view(route, pose, motion, view, now, **options)

    with patch('attue.unified_routes.review_committed_view', review), patch.object(_MapHistory, 'update', blocked_fusion):
        planner.start()
        try:
            planner.submit(goal(), frame(at=8.9), **CONTEXT)
            wait_for(lambda: commits)
            old = planner.latest()
            assert old.segments[0].distance > 1.5
            clock[0] = 10.7
            assert planner.execution_deadline(old) < clock[0]
            planner.submit(replace(goal(at=10.64), cap=412), None, **CONTEXT)
            planner.set_motion(stopped(10.69, route=old))
            planner.submit_map(raw, epoch=SCOPE)
            assert reviewing.wait(2.)
            # The same person has moved slightly while the old survey is busy.
            planner.submit(replace(goal(at=10.69, xy=(3.05, .01)), cap=416), None, **CONTEXT)
            planner.submit_near_map(first_depth, epoch=SCOPE)
            wait_for(lambda: planner.latest() is not old)
            edge = planner.latest()
            assert edge.reason == "global_first_leg" and edge.source_cap == 416
            assert .29 < edge.segments[0].distance <= .30
            assert not release.is_set() and planner.execution_deadline(old) < clock[0]

            if new_wall:
                # The motor still reports the OLD path. A wall then a depth hole
                # inside the offered edge must invalidate it before its first ACK.
                wall = replace(frame(at=10.693), cap=418)
                wall.cells[50, 32] = 1
                hole = replace(frame(at=10.697, fill=-1), source_depth_valid=True, cap=419)
                with planner._cv:
                    planner.submit_near_map(wall, epoch=SCOPE)
                    planner.submit_near_map(hole, epoch=SCOPE)
                wait_for(lambda: planner.latest().reason == 'near_route_obstructed')
                assert planner.execution_deadline(edge) < clock[0]

            release.set()
            wait_for(lambda: any(row.get('phase') == 'global_remainder_review' and
                                 row.get('route_revision') == old.revision for row in traces))
            assert all(r.reason != 'revalidated_global_remainder' for r in commits[1:])
            assert planner.error is None
        finally:
            release.set()
            planner.close()


def test_planning_after_slow_route_check_reads_latest_target_and_map():
    from attue.unified_routes import _clear_prefix

    clock, entries = [10.], []
    inside, release = threading.Event(), threading.Event()
    planner = UnifiedRoutePlanner(clock=lambda: clock[0], trace=lambda _, **row: entries.append(row))

    def slow_check(geometry, *args):
        if threading.current_thread().name == 'attue-route-publication' and geometry.revision == 2:
            inside.set()
            assert release.wait(4.)
        return _clear_prefix(geometry, *args)

    with patch('attue.unified_routes._clear_prefix', slow_check):
        planner.start()
        try:
            planner.submit(goal(), frame(at=10.), **CONTEXT)
            wait_for(lambda: planner.latest() is not None)
            clock[0] = 10.3
            planner.submit_map(frame(at=10.28), epoch=SCOPE)
            assert inside.wait(2.)
            clock[0] = 11.25  # Original cap100 has now expired.
            target = replace(goal(at=11.24), cap=438)
            planner.submit(target, None, **CONTEXT)
            planner.submit_map(frame(at=11.22), epoch=SCOPE)
            wait_for(lambda: planner._geometry.revision == 3)
            after = len(entries)
            release.set()
            wait_for(lambda: any(row.get('phase') == 'queued' and row.get('cap') == 438 and
                                 row.get('map_revision') == 3 for row in entries[after:]))
            # An older solver answer can finish after CAP438 was queued and
            # be discarded. New planning decisions must use the current CAP.
            assert not any(row.get('phase') in ('queued', 'waiting') and row.get('cap') == 100
                           for row in entries[after:])
            assert planner.error is None
        finally:
            release.set()
            planner.close()


@pytest.mark.parametrize('update', ['same_person', 'moving_away', 'arrived', 'new_wall',
                                    'different_person', 'turned', 'old_depth'])
def test_new_metric_during_full_solve_can_release_only_a_current_checked_prefix(update):
    entered, release, release_tail = threading.Event(), threading.Event(), threading.Event()
    clock, commits, events = [10.], [], []
    planner = UnifiedRoutePlanner(commits.append, clock=lambda: clock[0],
                                  trace=lambda _, **row: events.append(row))
    initial = goal()
    newest = replace(goal(at=11.19), cap=201)
    if update == 'different_person':
        newest = replace(newest, identity=(1, 2, 4))
    if update == 'turned':
        newest = replace(newest, station_xy=(-1., 0.))
    if update == 'moving_away':
        newest = replace(newest, target_xy=(5.1, 0.), station_xy=(3.7, 0.))
    if update == 'arrived':
        newest = replace(newest, target_xy=(1.5, 0.), station_xy=(.10, 0.))

    def solve(target, *args, **kwargs):
        if target.cap == initial.cap:
            entered.set()
            assert release.wait(4.)
        else:
            assert release_tail.wait(4.)
        return _solve(target, *args, **kwargs)

    # Isolate this handoff: the near worker and the replacement full solution
    # cannot independently publish a route while the test checks the first one.
    with patch.object(planner, '_near_loop', return_value=None), patch('attue.unified_routes._solve', solve):
        planner.start()
        try:
            planner.submit(initial, frame(at=9.98), **CONTEXT)
            assert entered.wait(3.)
            clock[0] = 11.22
            measured = stopped(11.21, pose=Pose(.06, 0., 0.))
            planner.set_motion(measured)
            near = frame(at=10.40 if update == 'old_depth' else 11.20)
            if update == 'new_wall':
                near.cells[49:52, 32:33] = 1
            planner.submit_near_map(near, epoch=SCOPE)
            planner.submit(newest, None, **CONTEXT)
            release.set()
            wait_for(lambda: any(row.get('phase') in ('discarded', 'reobserved_solved_prefix')
                                 and (row.get('solved_cap') == initial.cap or row.get('cap') == initial.cap)
                                 for row in events))
            if update not in ('same_person', 'moving_away'):
                assert not any(route.segments for route in commits)
                return
            first, = [route for route in commits if route.segments]
            assert first.source_cap == newest.cap and first.start == measured.pose
            assert first.segments == (Segment(.30, 0.),)
            assert first.valid_until == pytest.approx(near.stamp + .75)
            assert first.valid_until > initial.valid_until
            assert planner.error is None
        finally:
            release.set()
            release_tail.set()
            planner.close()
