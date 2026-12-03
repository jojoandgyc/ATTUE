"""A delayed global solve must not interrupt a usable same-direction prefix."""
import threading
from unittest.mock import patch

import pytest

from attue.planner import Pose
from attue.unified_routes import UnifiedRoutePlanner, _solve, check_current_leg
from test_unified_first_leg import CONTEXT, stopped
from test_unified_routes import SCOPE, frame, goal, wait_for


@pytest.mark.parametrize('map_at,progress_x,keep_prefix', [
    (8.95, .05, True),   # 200 ms left on the full route, 25 cm still available on the prefix
    (9.85, .05, False),  # full route has enough time to carry the current wheel speed
    (8.95, .28, False),  # current prefix runs out before the full route's deadline
])
def test_full_solve_arrives_after_the_first_edge(map_at, progress_x, keep_prefix):
    started, release, kept = threading.Event(), threading.Event(), threading.Event()
    allow_next_prefix = threading.Event()
    clock, routes = [10.], []

    def trace(_, **row):
        if row.get('reason') == 'kept_rolling_prefix':
            kept.set()

    planner = UnifiedRoutePlanner(routes.append, clock=lambda: clock[0], trace=trace)

    def blocked_solver(*args, **kwargs):
        started.set()
        assert release.wait(4.)
        return _solve(*args, **kwargs)

    def check_after_solver(progress, *args, **kwargs):
        # The first ACK wakes the near worker on the same exposure. Keep that
        # next offer pending so the full solve faces exactly the measured prefix.
        if progress.route is not None:
            assert allow_next_prefix.wait(4.)
        return check_current_leg(progress, *args, **kwargs)

    with patch('attue.unified_routes._solve', blocked_solver), \
            patch('attue.unified_routes.check_current_leg', check_after_solver):
        planner.start()
        try:
            planner.submit(goal(), frame(at=map_at), **CONTEXT)
            assert started.wait(2.)
            planner.set_motion(stopped(9.99))
            planner.submit_near_map(frame(at=9.98), epoch=SCOPE)
            wait_for(lambda: planner.latest() is not None)
            first = planner.latest()
            assert first.reason == 'global_first_leg'
            clock[0] = 10.25
            planner.set_motion(stopped(10.24, route=first, pose=Pose(progress_x, 0., 0.),
                                       fraction=progress_x/.30, velocity=.16, peak_rpm=16.,
                                       acknowledged_motion=(.16, 0., 16.)))
            release.set()
            if keep_prefix:
                assert kept.wait(2.)
                assert all(route.reason == 'global_first_leg' for route in routes)
            else:
                wait_for(lambda: any(route.reason == 'follow_station' for route in routes))
            assert planner.error is None
        finally:
            release.set()
            allow_next_prefix.set()
            planner.close()
