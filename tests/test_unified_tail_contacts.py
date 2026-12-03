"""A wall beyond the first edge can arrive while the global tail is solving."""
from dataclasses import replace
import threading
from unittest.mock import patch

import pytest

from attue.unified_routes import UnifiedRoutePlanner, _solve, review_committed_view
from test_unified_first_leg import CONTEXT, stopped
from test_unified_routes import SCOPE, START, frame, goal, wait_for


@pytest.mark.parametrize('later_observation', ['depth_hole', 'partial_clear', 'explicit_free'])
def test_full_tail_accounts_for_an_intervening_measured_wall(later_observation):
    started, release, discarded = (threading.Event() for _ in range(3))
    commits = []

    def solve(*args, **kwargs):
        started.set()
        assert release.wait(4.)
        return _solve(*args, **kwargs)

    def trace(_, **fields):
        if fields.get('reason') in ('new_depth_blocks_candidate', 'near_obstacle_retained'):
            discarded.set()

    planner = UnifiedRoutePlanner(commits.append, clock=lambda:10., trace=trace)
    motion = stopped(9.99)
    wall = frame(at=9.90, wall=True)
    later = frame(at=9.98)
    if later_observation == 'depth_hole':
        later.cells[48:53, 40:42] = -1
    if later_observation == 'partial_clear':
        wall.cells[48:53, 48:50] = 1
        later.cells[48:53, 48:50] = -1

    with patch('attue.unified_routes._solve', solve):
        planner.start()
        try:
            planner.submit(goal(), frame(at=9.80), **CONTEXT)
            assert started.wait(2.)
            planner.set_motion(motion)
            planner.submit_near_map(wall, epoch=SCOPE)
            # At camera rate the original wall remains fresh even after the
            # former four-slot near buffer would have evicted its exposure.
            for index in range(7):
                newer = replace(later, cap=later.cap+index, stamp=later.stamp - (6-index)*.01)
                planner.submit_near_map(newer, epoch=SCOPE)
            release.set()
            wait_for(lambda: discarded.is_set() or any(r.reason == 'follow_station' for r in commits))
            conflicts = [r for r in commits if r.segments and
                         review_committed_view(r, START, motion, wall, 10., max_map_age=.75)[1] is not None]
            if later_observation != 'explicit_free':
                assert not conflicts, 'The later hole did not observe the wall to be clear'
            else:
                assert any(r.reason == 'follow_station' for r in conflicts)
        finally:
            release.set()
            planner.close()
