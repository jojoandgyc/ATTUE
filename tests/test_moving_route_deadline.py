"""An acknowledged checked path and an offer waiting to be accepted have different lifetimes."""
from dataclasses import replace
import threading

import pytest

from attue.planner import Pose, Segment
from test_feedback_path_resume import ResumeBench
from test_unified_routes import SCOPE, frame, wait_for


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
