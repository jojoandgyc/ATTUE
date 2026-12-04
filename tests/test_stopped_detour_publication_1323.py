"""A complete bypass must reach the global publisher while the camera keeps updating."""
import math
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from attue.planner import Pose, Segment
from attue.unified_routes import (
    RouteMap, UnifiedRoutePlanner, _Answer, _Job, _MapHistory, pending_route_contact,
)
from test_unified_first_leg import CONTEXT, stopped
from test_unified_routes import SCOPE, START, goal


def view(at, cap, obstructed=False):
    cells = np.zeros((160, 128), dtype=np.int8)
    cells[72, 37] = 1  # x=1.375, y=-0.375: on the right of the bypass.
    if obstructed:
        cells[99, 54] = 1  # x=2.225, y=0.975: in the translating exit.
    return RouteMap(cells, (-.5, -4.), .05, (0., 0., 0.), at, cap)


@pytest.mark.parametrize('change', ['clear', 'hit', 'physical_turn', 'pose_off_route', 'new_goal', 'new_session'])
def test_stopped_bypass_with_updates_during_publication(change):
    clock = [10.]
    commits, trace, passes = [], [], []
    p = UnifiedRoutePlanner(commits.append, clock=lambda: clock[0],
                            trace=lambda _, **row: trace.append(row))
    g = goal()
    p.submit(g, None, **CONTEXT)
    geom = _MapHistory(.05).update(view(9.91, 2215), SCOPE, 1)
    p._geometry, p._map_revision = geom, 1
    p.submit_near_map(view(9.94, 2236), epoch=SCOPE)
    p.set_motion(stopped(9.99))
    legs = (Segment(0., math.radians(40.19)), Segment(1.302, 0.), Segment(0., math.radians(-58.54)))
    job = _Job(p._input, geom, p._fence, (), clock[0])
    assert p._offer_answer(_Answer(job, legs, 'follow_station', None))

    def feedback_during_sweep(*args, **kwargs):
        # Fresh near frames and sub-millimetre/sub-degree pose updates can
        # arrive on every pass even with zero acknowledged and measured RPM.
        passes.append(clock[0])
        hit = pending_route_contact(*args, **kwargs)
        if len(passes) == 1 or change in ('clear', 'physical_turn') and len(passes) <= 4:
            for i in range(3):
                clock[0] += .007
                image = view(clock[0], 2248+3*len(passes)+i, obstructed=change == 'hit')
                p.submit_near_map(image, epoch=SCOPE)
            pose = Pose(.0001*len(passes), -.0002, .0003*len(passes))
            w = stopped(clock[0], pose=pose)
            if change == 'physical_turn':
                w = replace(w, yaw_rate=.3, peak_rpm=12.)
            elif change == 'pose_off_route':
                w = replace(w, pose=Pose(0., .30, 0.))
            elif change == 'new_goal':
                p.submit(replace(g, station_xy=(-1.8, 0.)), None, **CONTEXT)
            elif change == 'new_session':
                p.submit(g, None, session_id='other', epoch=SCOPE, pose=START)
            p.set_motion(w)
        return hit

    # Drive the real, sole map publication loop for one result. No solver,
    # other publisher or motor is needed to model this interleaving.
    def until_decision(_, **row):
        trace.append(row)
        if row.get('phase') == 'discarded':
            p._stopped = True

    def published(route):
        commits.append(route)
        p._stopped = True

    p.trace, p.on_route = until_decision, published
    with patch('attue.unified_routes.pending_route_contact', side_effect=feedback_during_sweep):
        p._map_loop()
    assert any(x.get('phase') == 'detour_dequeued' for x in trace)
    if change == 'clear':
        assert [r.segments for r in commits] == [legs]
        assert len(passes) == 1
    else:
        assert all(r.segments != legs for r in commits)
        if change == 'hit':
            assert any(r.get('reason') == 'new_depth_blocks_candidate' for r in trace)
