from dataclasses import replace
import math

import numpy as np
import pytest

from attue.planner import Pose, Segment
from attue.unified_local import raw_supports_rolling_sweeps
from attue.unified_routes import RouteMap


def raster(fill=-1, **kwargs):
    cells = np.full((120, 100), fill, dtype=np.int8)
    return RouteMap(cells, (-1., -3.), .05, (4., 9., math.pi/2), 20., 958, **kwargs)


def test_rolling_raw_uses_measured_source_even_with_near_ground_blind_spot():
    source = raster()
    sweeps = [(Pose(*source.pose), Segment(.30, -.01))]
    assert not raw_supports_rolling_sweeps(source, sweeps, .1)
    assert not raw_supports_rolling_sweeps(replace(raster(0), source_depth_valid=False), sweeps, .1)
    assert raw_supports_rolling_sweeps(replace(source, source_depth_valid=True), sweeps, .1)
    # An actual distant return leaves the whole short sweep unobserved.
    source.cells[1, 1] = 1
    assert raw_supports_rolling_sweeps(source, sweeps, .1)
    assert not raw_supports_rolling_sweeps(source, [], .1)
    assert not raw_supports_rolling_sweeps(source, [(Pose(8.,9.,0.), Segment(.30, 0.))], .1)


def test_superseded_cruise_review_yields_between_sweeps(monkeypatch):
    from attue import unified_local
    current = raster(source_depth_valid=True)
    sweeps = [(Pose(*current.pose), Segment(.30, 0.)), (Pose(*current.pose), Segment(.40, .01))]
    visited = []
    original = unified_local.first_contact

    def visit(*args, **kwargs):
        visited.append(args[5])
        return original(*args, **kwargs)

    monkeypatch.setattr(unified_local, 'first_contact', visit)
    assert not raw_supports_rolling_sweeps(current, sweeps, .1, cancelled=lambda: bool(visited))
    assert visited == [.30]
    visited.clear()
    assert raw_supports_rolling_sweeps(current, sweeps, .1)
    assert visited == [.30, .40]


@pytest.mark.parametrize("layer", ["cells", "static", "dynamic"])
def test_rolling_raw_checks_obstacle_in_acknowledged_braking_arc(layer):
    source = raster()
    source = replace(source, static=source.cells.copy(), dynamic=np.zeros_like(source.cells, dtype=bool))
    # Cell centre (1.025, .675) in the depth exposure's local frame.
    getattr(source, layer)[73, 40] = 1
    start = Pose(*source.pose)
    forward = (start, Segment(.30, 0.))
    measured_stop = (start, Segment(.12, 0.))
    ack_stop = (start, Segment(.02, .62))
    assert raw_supports_rolling_sweeps(source, (forward, measured_stop), .10)
    assert not raw_supports_rolling_sweeps(source, (forward, measured_stop, ack_stop), .10)
