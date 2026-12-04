from unittest.mock import patch

import pytest

from attue.unified_routes import (
    UnifiedRoutePlanner, _LocalCandidate, _MapHistory, continuation_deadline, pending_route_contact,
)
from test_adaptive_metric_first_leg import edge, measured, progress
from test_unified_routes import SCOPE, START, goal


@pytest.mark.parametrize("slow,blocked", [(False, False), (True, False), (True, True)])
def test_first_leg_trace_times_each_pass_without_changing_the_route(slow, blocked):
    events = []
    planner = UnifiedRoutePlanner(clock=lambda: 10., trace=lambda _, **row: events.append(row))
    person, wheels, depth = goal(xy=(1.4, 0.)), progress(), measured()
    planner.submit(person, None, session_id='run', epoch=SCOPE, pose=START)
    planner.set_motion(wheels)
    planner.submit_near_map(depth, epoch=SCOPE)
    fused = _MapHistory(.1)
    planner._geometry = fused.update(depth, SCOPE, 1)
    leg, _, _ = edge(person, depth, planner._geometry)
    candidate = _LocalCandidate(planner._input, depth, START, leg, continuation_deadline(depth, wheels, person)[0],
                                planner._fence, wheels, planner._geometry, .1, None)
    wall_time = [0.]
    changed = []

    def sweep(*args, **kwargs):
        result = pending_route_contact(*args, **kwargs)
        if not changed:
            changed.append(True)
            # A new map revision forces a second pass at the same physical pose.
            later = measured(9.99)
            if blocked:
                later.cells[50, 33] = 1
            planner._geometry = fused.update(later, SCOPE, 2)
            wall_time[0] += .125 if slow else .001
        return result

    with patch('attue.unified_routes.pending_route_contact', sweep), \
         patch('attue.unified_routes.time.perf_counter', side_effect=lambda: wall_time[0]):
        assert planner._offer_first_leg(candidate) is (not blocked)
    event, = [e for e in events if e.get('phase') in ('first_leg_published', 'first_leg_deferred')]
    if blocked:
        assert event['reason'] == 'history_obstructs_remainder'
    if slow:
        timing = event['attempt_timing']
        assert timing['review_passes'] == 2 and timing['max_views'] == 1
        assert timing['near_views_ms'] == pytest.approx(125)
        assert timing['wall_ms'] == pytest.approx(125)
        assert 'exchange_lock_wait_ms' in timing and 'thread_cpu_ms' in timing
    else:
        assert 'attempt_timing' not in event
