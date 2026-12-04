"""An acknowledged checked path and an offer waiting to be accepted have different lifetimes."""
from dataclasses import replace
import threading

import pytest

from attue.planner import Pose, Segment
from attue import unified_routes
from attue.unified_routes import _MapHistory
from test_feedback_path_resume import ResumeBench
from test_unified_routes import SCOPE, START, frame, wait_for


def test_live_near_checks_keep_a_moving_arc_while_publication_is_late():
    bench = ResumeBench()
    planner = bench.planner
    origin = Pose(*bench.pose)
    with planner._cv:
        planner._publish(planner._input, (Segment(.30, 0.),), origin, 'global_first_leg', 10.4, 1)
    route = planner.latest()
    bench.tick(10.10, (8., 8.))
    assert bench.executor._acknowledged_route is route
    # Run the ordinary near worker with the global publisher deliberately idle.
    worker = threading.Thread(target=planner._near_loop, daemon=True)
    worker.start()
    try:
        planner.submit_near_map(frame(at=10.09), epoch=SCOPE)
        wait_for(lambda: planner.moving_deadline(route) > 10.8)
        assert planner.execution_deadline(route) == 10.4
        # The new station is over 25 cm farther away; the same checked arc
        # still covers the first part of the person's desired approach.
        planner.submit(replace(bench.goal, station_xy=(1.25, 0.), evidence_at=10.12),
                       None, session_id='run', epoch=SCOPE, pose=bench.pose)
        for at in (10.28, 10.35, 10.405, 10.48):
            bench.pose = (bench.pose[0]+.009, 0., 0.)
            bench.tick(at, (8., 8.))
            assert min(bench.executor.last_pair) >= 8
            assert bench.executor.follower.route is route
        wall = frame(at=10.49)
        wall.cells[50, 31] = 1
        bench.now = 10.5
        planner.submit_near_map(wall, epoch=SCOPE)
        wait_for(lambda: planner._obstruction is not None)
        bench.tick(10.51, (8., 8.))
        assert bench.executor.last_pair == (0, 0)
    finally:
        planner.close()
        worker.join(2)
        assert not worker.is_alive()


@pytest.mark.parametrize('case', ('unchecked_tail', 'stopped', 'other_owner', 'closer_station',
                                  'reversal', 'no_more_depth', 'endpoint'))
def test_near_review_only_covers_live_motion_on_the_checked_geometry(case):
    bench = ResumeBench()
    planner = bench.planner
    with planner._cv:
        distance = .70 if case == 'unchecked_tail' else .30
        planner._publish(planner._input, (Segment(distance, 0.),), Pose(*bench.pose),
                         'global_first_leg', 10.35, 1)
    route = planner.latest()
    bench.tick(10.06, (6., 6.))
    worker = threading.Thread(target=planner._near_loop, daemon=True)
    worker.start()
    try:
        planner.submit_near_map(frame(at=10.055), epoch=SCOPE)
        wait_for(lambda: any(e=='attue_route_map' and q.get('phase')=='near_check_timing'
                             for e,q in bench.events))
        if case == 'unchecked_tail':
            assert planner.moving_deadline(route) == route.valid_until
            return
        assert planner.moving_deadline(route) > route.valid_until
        if case == 'stopped':
            bench.pause()
            assert planner.moving_deadline(route) == route.valid_until
            return
        if case == 'other_owner':
            planner.submit(replace(bench.goal, identity=(7,8,9), evidence_at=10.18),
                           None, session_id='run', epoch=SCOPE, pose=bench.pose)
            assert planner.moving_deadline(route) == route.valid_until
            return
        if case in ('closer_station', 'reversal'):
            station = (.19, 0.) if case == 'closer_station' else (-.50, 0.)
            planner.submit(replace(bench.goal, station_xy=station, evidence_at=10.18),
                           None, session_id='run', epoch=SCOPE, pose=bench.pose)
            assert planner.moving_deadline(route) == route.valid_until
            return
        if case == 'endpoint':
            bench.pose = (bench.pose[0]+distance, 0., 0.)
        bench.tick(10.82 if case == 'no_more_depth' else 10.37, (6., 6.))
        assert bench.executor.last_pair == (0, 0)
    finally:
        planner.close()
        worker.join(2)
        assert not worker.is_alive()


@pytest.mark.parametrize("change", ("clear", "occupied", "off_arc", "expired"))
def test_cap873_active_review_checks_new_raster_and_wheels_before_commit(monkeypatch, change):
    bench = ResumeBench()
    planner = bench.planner
    arc = Segment(.30, .08297528901945615)
    destination = replace(bench.goal, cap=873)
    planner.submit(destination, None, session_id="run", epoch=SCOPE, pose=START)
    planner._geometry = _MapHistory(.1).update(frame(at=9.9), SCOPE, 1)
    with planner._cv:
        planner._publish(planner._input, (arc,), START, "global_first_leg", 10.4, 1)
    route = planner.latest()
    at = arc.advance(START, .25)
    bench.pose = (at.x, at.y, at.yaw)
    bench.tick(10.10, (8., 8.))
    assert bench.executor._acknowledged_route is route
    original_check = unified_routes.check_continuation
    checked = threading.Event()
    release = threading.Event()

    def pause_after_check(*args, **kwargs):
        result = original_check(*args, **kwargs)
        if args[4].cap == 873:
            checked.set()
            release.wait(2.)
        return result

    monkeypatch.setattr(unified_routes, "check_continuation", pause_after_check)
    worker = threading.Thread(target=planner._near_loop, daemon=True)
    worker.start()
    try:
        first = replace(frame(at=10.09), cap=873)
        planner.submit_near_map(first, epoch=SCOPE)
        assert checked.wait(2.)
        bench.now = 10.41 if change == "expired" else 10.13
        motion = planner._motion
        pose = arc.advance(START, .30)
        if change == "off_arc":
            pose = replace(pose, y=pose.y+.3)
        planner.set_motion(replace(motion, pose=pose, fraction=.30, feedback_at=bench.now-.005))
        newer = replace(frame(at=10.12), cap=898)
        if change == "occupied":
            newer.cells[50, 31] = 1
        planner.submit_near_map(newer, epoch=SCOPE)
        release.set()
        wait_for(lambda: any(row.get("phase") == "near_check_timing" and row.get("cap") == 873
                             for _, row in bench.events))
        accepted = [row for _, row in bench.events
                    if row.get("phase") == "moving_route_review" and row.get("cap") == 873]
        if change == "clear":
            review, = accepted
            assert review["deadline"] == pytest.approx(first.stamp+.75)
            assert review["newer_views"] == 1
            assert review["wheel_sample_at"] == 10.125
            # The fake RTU continues on the same geometry after its base deadline.
            at = arc.advance(START, .34)
            bench.pose = (at.x, at.y, at.yaw)
            bench.tick(10.405, (8., 8.))
            assert not bench.requests[-1].stop
            assert bench.executor._acknowledged_route is route
        else:
            assert not accepted
            if change == "expired":
                assert planner.moving_deadline(route) == route.valid_until
    finally:
        release.set()
        planner.close()
        worker.join(2.)
        assert not worker.is_alive()


@pytest.mark.parametrize("tail_cells", (0, -1))
def test_cap2081_metric_arc_beyond_short_prefix_can_use_unknown_tail(tail_cells):
    bench = ResumeBench()
    planner = bench.planner
    arc = Segment(1.0057043667853274, -.12725684021023298)
    end = arc.advance(START)
    destination = replace(bench.goal, station_xy=(end.x, end.y), heading=end.yaw, cap=2081)
    planner.submit(destination, None, session_id="run", epoch=SCOPE, pose=START)
    planner._geometry = _MapHistory(.1).update(frame(at=9.9), SCOPE, 1)
    with planner._cv:
        planner._publish(planner._input, (arc,), START, "follow_station", 10.4, 1)
    route = planner.latest()
    at = arc.advance(START, .08)
    bench.pose = (at.x, at.y, at.yaw)
    bench.tick(10.10, (8., 8.))
    assert bench.executor._acknowledged_route is route
    worker = threading.Thread(target=planner._near_loop, daemon=True)
    worker.start()
    try:
        fresh = replace(frame(at=10.09, fill=tail_cells),
                        cap=2102, source_depth_valid=True)
        planner.submit_near_map(fresh, epoch=SCOPE)
        wait_for(lambda: any(row.get("phase") == "near_check_timing" for _, row in bench.events))
        assert planner.moving_deadline(route) == pytest.approx(fresh.stamp+.75)
        assert planner.execution_deadline(route) == 10.4
        at = arc.advance(START, .09)
        bench.pose = (at.x, at.y, at.yaw)
        bench.tick(10.405, (9., 8.))
        assert not bench.requests[-1].stop
        assert bench.executor._acknowledged_route is route
    finally:
        planner.close()
        worker.join(2.)
        assert not worker.is_alive()


@pytest.mark.parametrize("source", ("near", "raw"))
def test_obstacle_between_wheel_writes_revokes_extended_motion(source):
    bench = ResumeBench()
    planner = bench.planner
    with planner._cv:
        planner._publish(planner._input, (Segment(.30, 0.),), START, "global_first_leg", 10.4, 1)
    route = planner.latest()
    bench.tick(10.10, (8., 8.))
    worker = threading.Thread(target=planner._near_loop, daemon=True)
    worker.start()
    try:
        planner.submit_near_map(frame(at=10.09), epoch=SCOPE)
        wait_for(lambda: planner.moving_deadline(route) > 10.8)
        wall = frame(at=10.405)
        wall.cells[50, 31] = 1
        submit = planner.submit_near_map if source == "near" else planner.submit_map
        bench.before_companion = lambda: submit(wall, epoch=SCOPE)
        with pytest.raises(RuntimeError, match="new_action_revoked_pair"):
            bench.tick(10.41, (8., 8.))
        assert planner.moving_deadline(route) <= route.valid_until
    finally:
        planner.close()
        worker.join(2.)
        assert not worker.is_alive()


@pytest.mark.parametrize("successor", ["ready", "restriction", "expired_depth", "pose_departed"])
def test_cap303_unwritten_offer_cannot_insert_stop_over_fresh_acknowledged_route(successor):
    b = ResumeBench()
    p, drive = b.planner, b.executor
    path = Segment(.30, 0.)
    with p._cv:
        p._publish(p._input, (path,), START, "global_first_leg", 10.50, 1)
    first = p.latest()
    p._geometry = _MapHistory(.1).update(frame(at=9.9), SCOPE, 1)
    b.tick(10.10, (10., 10.))
    pair = drive.last_pair
    assert drive._acknowledged_route is first and min(pair) > 0
    with p._cv:
        p._publish(p._input, (Segment(.32, .018),), START, "global_first_leg", 10.39, 1)
    unwritten = p.latest()
    drive.speed_pair_not_before = 10.29
    b.tick(10.23, pair)
    assert drive._acknowledged_route is first and drive.follower.route is unwritten
    worker = threading.Thread(target=p._near_loop, daemon=True)
    worker.start()
    try:
        p.submit_near_map(frame(at=10.22), epoch=SCOPE)
        wait_for(lambda: p.moving_deadline(first) > first.valid_until)
        before = len(b.requests)
        for at, x in [(10.31, .11), (10.42, .14), (10.54, .18)]:
            b.pose = (x, 0., 0.)
            b.tick(at, pair)
            assert b.last_command()["reason"] == "retaining_acknowledged_pair"
            assert b.last_command()["pending_revision"] == unwritten.revision
            assert drive.last_pair == pair and drive._acknowledged_route is first
        assert len(b.requests) == before
        if successor == "ready":
            with p._cv:
                p._publish(p._input, (Segment(.82, .01),), Pose(*b.pose), "follow_station", 11.1, 1)
            new_route = p.latest()
            b.tick(10.59, pair)
            assert not b.requests[-1].stop and drive._acknowledged_route is new_route
        else:
            if successor == "restriction":
                p.withdraw("run", SCOPE, Pose(*b.pose), "near_route_obstructed")
            if successor == "pose_departed":
                b.pose = (.22, .2, 0.)
            b.tick(10.99 if successor == "expired_depth" else 10.58, pair)
            assert b.requests[-1].stop
    finally:
        p.close()
        worker.join(2.)
