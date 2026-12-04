from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from attue.live_sensor import LiveSensorHub, SensorBatch
from attue.unified_routes import UnifiedRoutePlanner, _route_has_newer_goal
from attue.unified_session import UnifiedNavigation
from test_perception import MOUNT
from test_unified_execution import Axle
from test_unified_routes import SCOPE, START, frame, goal, wait_for


@pytest.mark.parametrize(('cap', 'skew_us', 'initial_mode', 'initial_kind', 'range_kind', 'station'), [
    (1404, 1285, 'search', 'candidate_pending', 'provisional_range', .28),
    (1434, 1176, 'align', 'visible_bearing', 'metric', 1.15),
])
def test_registered_range_replaces_same_capture_steering_route(
        tmp_path, cap, skew_us, initial_mode, initial_kind, range_kind, station):
    time = [9.9]
    clock = lambda: time[0]
    hub = LiveSensorHub(MOUNT, clock, ir_stop_enabled=False)
    hub.operator(None)
    time[0] = 10.20
    rgb_at = 10.
    depth_at = rgb_at-skew_us*1.e-6
    hub.image(cap, depth_at, 1, np.ones((8, 8), np.uint8), color_exposure_s=rgb_at)
    hub.depth(depth_at, 1, np.full((8, 8), 3000, np.uint16), dict(
        capture_generation=1, source_monotonic=depth_at, color_capture_monotonic=rgb_at,
        depth_capture_monotonic=depth_at, color_device_us=10000000, depth_device_us=10000000-skew_us,
        timestamp_source='color:global,depth:global'))
    assert hub.metric_capture_anchor(cap, depth_at, rgb_exposure=True) == rgb_at
    events = []
    log = SimpleNamespace(emit=lambda name, **row: events.append((name, row)))
    nav = UnifiedNavigation(hub, MOUNT, log, tmp_path, wheel_model=Axle(), scene_archive=False, clock=clock)
    steering = replace(goal(), cap=cap, mode=initial_mode, evidence_kind=initial_kind, heading=.2)
    ranged = replace(goal(), cap=cap, station_xy=(station, 0.), evidence_kind=range_kind,
                     evidence_at=depth_at, valid_until=depth_at+1.2)

    def select(current):
        with patch.object(nav.frontend, 'poll', return_value=SensorBatch((), (), (), [(clock(), 0., 0., True)])), \
             patch.object(nav.world, 'goal', side_effect=lambda *a, **kw: replace(current, epoch=nav.world.epoch)):
            nav.step()

    nav.routes.start()
    try:
        select(steering)
        nav.routes.submit_map(frame(at=10.05), epoch=nav.world.epoch)
        wait_for(lambda: nav.routes.latest() is not None)
        old = nav.routes.latest()
        assert old.mode == initial_mode and old.source_stamp == rgb_at and not old.segments[0].distance
        time[0] += .05
        select(ranged)
        wait_for(lambda: nav.routes.latest().revision > old.revision)
        new = nav.routes.latest()
        assert new.mode == 'follow' and new.source_cap == cap and new.segments[0].distance > 0.
        assert new.source_stamp == depth_at and new.valid_until <= ranged.valid_until
        assert _route_has_newer_goal(old, replace(nav.routes._input, paired_rgb_at=None))
        selected, = (r for _, r in events if r.get('phase') == 'same_capture_range_selected')
        assert (selected['cap'], selected['target_exposure'], selected['paired_rgb_at']) == (cap, depth_at, rgb_at)
    finally:
        nav.routes.close()


@pytest.mark.parametrize('case', [
    'no_order', 'missing_pair', 'wrong_pair', 'older_capture', 'wrong_epoch', 'outside_skew', 'expired',
])
def test_older_range_needs_fresh_exact_capture_provenance(case):
    planner = UnifiedRoutePlanner(clock=lambda: 10.2)
    where = dict(session_id='run', epoch=SCOPE, pose=START)
    steering = replace(goal(), mode='align', evidence_kind='visible_bearing', cap=1434)
    ranged = replace(goal(), cap=steering.cap, evidence_at=9.998824)
    proof = dict(world_serial=2, paired_rgb_at=steering.evidence_at)
    if case == 'no_order':
        proof['world_serial'] = None
    elif case == 'missing_pair':
        proof['paired_rgb_at'] = None
    elif case == 'wrong_pair':
        proof['paired_rgb_at'] = 10.001
    elif case == 'older_capture':
        ranged = replace(ranged, cap=1433)
    elif case == 'wrong_epoch':
        ranged = replace(ranged, epoch=(2, 0))
    elif case == 'outside_skew':
        ranged = replace(ranged, evidence_at=9.98)
    elif case == 'expired':
        ranged = replace(ranged, valid_until=10.2)
    planner.submit(steering, None, **where, world_serial=1)
    old = planner._input
    planner.submit(ranged, None, **where, **proof)
    assert planner._input is old


@pytest.mark.parametrize('rejection_kind', ['candidate_pending', 'detector_miss'])
def test_rejection_or_pause_blocks_reordered_same_capture_range(rejection_kind):
    planner = UnifiedRoutePlanner(clock=lambda: 10.2)
    where = dict(session_id='run', epoch=SCOPE, pose=START)
    pending = replace(goal(), cap=1404, mode='search', evidence_kind='candidate_pending', heading=.2)
    ranged = replace(goal(), cap=1404, evidence_kind='provisional_range', evidence_at=9.998715)
    planner.submit(pending, None, **where, world_serial=1)
    planner.submit(ranged, None, **where, world_serial=2, paired_rgb_at=pending.evidence_at)
    assert planner._input.goal is ranged

    rejected = replace(pending, evidence_kind=rejection_kind)
    planner.submit(rejected, None, **where, world_serial=3)
    assert planner._input.goal is rejected
    planner.submit(ranged, None, **where, world_serial=2, paired_rgb_at=pending.evidence_at)
    assert planner._input.goal is rejected

    planner.submit(None, None, **where, world_serial=4)
    planner.submit(ranged, None, **where, world_serial=5, paired_rgb_at=pending.evidence_at)
    assert planner._input.goal is None

    planner.withdraw('run', SCOPE, START, 'gesture_paused')
    planner.submit(ranged, None, **where, world_serial=6, paired_rgb_at=pending.evidence_at)
    assert planner._input.goal is None


def test_reordered_or_retired_owner_selections_cannot_restore_saved_range():
    planner = UnifiedRoutePlanner(clock=lambda: 10.2)
    where = dict(session_id='run', epoch=SCOPE, pose=START)
    steering = replace(goal(), cap=1434, mode='align', evidence_kind='visible_bearing', heading=.2)
    ranged = replace(goal(), cap=1434, evidence_at=9.998824)
    planner.submit(steering, None, **where, world_serial=1)
    new_owner = replace(steering, identity=(1, 3, 4))
    planner.submit(new_owner, None, **where, world_serial=3)
    planner.submit(ranged, None, **where, world_serial=2, paired_rgb_at=steering.evidence_at)
    assert planner._input.goal is new_owner

    next_scope = (2, 0)
    planner.submit(None, None, session_id='next', epoch=next_scope, pose=START, world_serial=4)
    planner.submit(ranged, None, **where, world_serial=5, paired_rgb_at=steering.evidence_at)
    assert planner._input.scope == ('next', next_scope) and planner._input.goal is None
