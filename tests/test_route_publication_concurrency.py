"""The bounded publication check may only certify cells outside the continuous chassis."""
from dataclasses import replace
import math

import numpy as np
import pytest

from attue.planner import Pose, Segment
from attue.spatial_frames import compose_planar, inverse_planar
from attue.swept_geometry import first_contact
from attue.unified_local import SweptCellProof, clear_outside_sweeps, sweep_world_bounds
from attue.unified_routes import RouteMap


@pytest.mark.parametrize('distance, angle', [(1.1, .7), (-.6, -.45), (0., 1.25), (.6, 0.)])
def test_new_frame_proof_never_discharges_a_closed_cell_contact(distance, angle):
    rng = np.random.default_rng(3120)
    start = Pose(.8, -.35, .93)
    arc = Segment(distance, angle)
    brakes = (start, Segment(-.35, -.2))
    sweeps = [(start, arc), brakes]
    bounds = sweep_world_bounds(sweeps, .1)
    proof = SweptCellProof(sweeps, .1)
    exposure = (.84, -.41, .71)
    local = compose_planar(inverse_planar(exposure), (start.x, start.y, start.yaw))
    mask = np.zeros((50, 65), dtype=bool)
    cells = np.full(mask.shape, -1, dtype=np.int8)
    source = RouteMap(cells, (-1.5, -1.25), .05, exposure, 10., 501, dynamic=mask)
    touches = clear = 0
    for _ in range(60):
        r, c = rng.integers((2, 8), (49, 62))
        mask[r, c] = True
        result = clear_outside_sweeps(source, bounds, cells.size, proof)
        snapshot = replace(source)
        snapshot.prepare_contact_bounds()
        assert clear_outside_sweeps(snapshot, bounds, cells.size, proof) == result
        hit = any(isinstance(first_contact(lambda a,b,d,e: mask[a:b,d:e], mask.shape,
                                           source.origin, source.resolution, local,
                                           seg.distance, seg.angle, 1., clearance=.1,
                                           inspect_visible_portion=True), tuple)
                  for _, seg in sweeps)
        assert not (hit and result)
        clear += result
        touches += hit
        mask[r, c] = False
    assert clear and touches


def test_dense_diagonal_sidewall_is_disjoint_but_one_braking_cell_still_blocks():
    yaw = math.pi/4
    start = Pose(.3, -.1, yaw)
    sweeps = [(start, Segment(3., 0.)), (start, Segment(-.4, 0.))]
    bounds = sweep_world_bounds(sweeps, .1)
    proof = SweptCellProof(sweeps, .1)
    cells = np.zeros((90, 140), dtype=np.int8)
    dynamic = np.zeros_like(cells, dtype=np.uint8)
    dynamic[40:70, 25:115] = 1
    source = RouteMap(cells, (-1., -1.2), .05, (start.x,start.y,yaw), 10., 502, dynamic=dynamic)
    assert clear_outside_sweeps(source, bounds, cells.size, proof)
    dynamic[24, 9] = 1
    assert not clear_outside_sweeps(source, bounds, cells.size, proof)
    assert not clear_outside_sweeps(replace(source, dynamic=None, static=dynamic), bounds, cells.size, proof)


def test_wheel_change_at_final_revision_exchange_preserves_the_previous_fence():
    from attue.unified_routes import UnifiedRoutePlanner
    from test_unified_first_leg import CONTEXT, stopped
    from test_unified_routes import START, goal

    planner = UnifiedRoutePlanner(clock=lambda: 10.)
    planner.submit(goal(), None, **CONTEXT)
    still = stopped(9.96)
    planner.set_motion(replace(still, feedback_at=9.99, acknowledged_motion=(-.4, 0., 24.)))
    with planner._cv:
        assert not planner._publish(planner._input, (Segment(.3, 0.),), START, 'global_first_leg',
                                    10.6, 0, restrict=True, checked_motion=still)
        assert planner.latest() is None and planner._fence == planner._revision == 0


@pytest.mark.parametrize('layer', ('cells', 'static', 'dynamic'))
def test_prepared_occupied_bounds_only_skip_disjoint_sweeps(layer):
    # At 90 degrees, local (0.4, 0.1) lands inside this world sweep.
    source = RouteMap(np.full((60, 80), -1, np.int8), (-1., -1.5), .05,
                      (1., 2., math.pi/2.), 10., 417,
                      static=np.zeros((60, 80), np.int8), dynamic=np.zeros((60, 80), bool))
    local_layer = getattr(source, layer)
    local_layer[32, 28] = 1
    source.prepare_contact_bounds()
    assert source.occupied_bounds == (28, 32, 29, 33)
    assert not clear_outside_sweeps(source, (.85, 2.39, .91, 2.46), 0)
    assert clear_outside_sweeps(source, (2., 3., 2.2, 3.2), 0)
    # An otherwise identical new capture has its own positives and bounds.
    separate = replace(source, cells=np.zeros_like(source.cells), static=None, dynamic=None)
    assert separate.occupied_bounds is None
    separate.prepare_contact_bounds()
    assert separate.occupied_bounds == () and clear_outside_sweeps(separate, (.85, 2.39, .91, 2.46), 0)
