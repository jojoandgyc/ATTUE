"""A wheel sample can arrive during every full direct-route sweep."""
from dataclasses import replace
import threading
from unittest.mock import patch

import numpy as np
import pytest

from attue.planner import Pose
from attue.unified_local import raw_supports_rolling_sweeps
from attue.unified_routes import UnifiedRoutePlanner, _MapHistory
from test_unified_first_leg import CONTEXT, stopped
from test_unified_routes import SCOPE, frame, goal, wait_for


@pytest.mark.parametrize('change', ('clear', 'obstacle_on_new_brake', 'new_cell_inside_window',
                                    'out_of_raw', 'withdrawn_goal'))
def test_full_direct_route_concurrent_rolling_commit(change):
    clock, traces, commits = [10.], [], []
    release_history = threading.Event()
    direct_finished = threading.Event()
    swept = []
    planner = UnifiedRoutePlanner(commits.append, clock=lambda: clock[0],
                                  trace=lambda _, **fields: traces.append(fields))
    update = _MapHistory.update
    direct = planner._offer_direct_from_raw
    raw = replace(frame(at=11.46), cap=200)
    if change == 'out_of_raw':
        # The old straight route fits. A leftward braking sweep from the
        # updated wheels crosses the top of this narrower raw raster.
        raw = replace(raw, cells=raw.cells[:55])

    def build(history, exposure, *args):
        if exposure is raw:
            assert release_history.wait(4.)
        return update(history, exposure, *args)

    def run_direct(data, history, observation, fence, offer_first_leg=None):
        direct(data, history, observation, fence, offer_first_leg)
        if observation is raw:
            direct_finished.set()

    def review(*args):
        clear = raw_supports_rolling_sweeps(*args)
        swept.append(clear)
        if len(swept) <= 4:
            clock[0] += .015
            # Never let two full sweeps see an identical moving sample.
            sample = stopped(clock[0], pose=Pose(.012*len(swept), 0., 0.),
                             velocity=.12, peak_rpm=12., acknowledged_motion=(.12, 0., 12.))
            if change in ('obstacle_on_new_brake', 'out_of_raw'):
                # The paired command is still straight; measured braking turns left.
                sample = replace(sample, yaw_rate=1.6, peak_rpm=30.)
            elif change == 'new_cell_inside_window':
                sample = replace(sample, yaw_rate=.15)
            planner.set_motion(sample)
        if len(swept) == 1 and change == 'obstacle_on_new_brake':
            obstacle = frame(at=clock[0])
            obstacle.cells[56, 29] = 1  # y=.6, beyond the original straight sweep
            planner.submit_near_map(obstacle, epoch=SCOPE)
        if len(swept) == 1 and change == 'new_cell_inside_window':
            # It misses the original arc, but enters the changed brake and
            # lands inside the previously empty box just before publication.
            obstacle = replace(frame(at=clock[0]), resolution=.02, origin=(-2., -2.),
                               cells=np.zeros((200, 340), dtype=np.int8))
            obstacle.cells[121, 151] = 1  # x=1.02..1.04, y=.42...44
            planner.submit_near_map(obstacle, epoch=SCOPE)
        if len(swept) == 1 and change == 'withdrawn_goal':
            planner.submit(replace(goal(at=clock[0]), station_xy=(-2., 1.)), None, **CONTEXT)
        return clear

    with patch.object(_MapHistory, 'update', build), patch.object(planner, '_offer_direct_from_raw', run_direct), \
            patch('attue.unified_routes.raw_supports_rolling_sweeps', review):
        planner.start()
        try:
            planner.submit(None, frame(at=9.8), **CONTEXT)
            wait_for(lambda: planner._geometry is not None)
            clock[0] = 11.5
            planner.set_motion(stopped(11.49, velocity=.12, peak_rpm=12.,
                                       acknowledged_motion=(.12, 0., 12.)))
            target = goal(at=11.45)
            planner.submit(target, raw, **CONTEXT)
            assert direct_finished.wait(2.)
            assert planner.error is None and swept[0]
            published = [r for r in commits if r.source_goal == target]
            if change == 'clear':
                assert len(swept) == len(published) == 1
                assert published[0].valid_until == target.valid_until
                assert any(r['phase'] == 'direct_rolling_join_checked' for r in traces)
            else:
                assert not published
        finally:
            release_history.set()
            planner.close()
