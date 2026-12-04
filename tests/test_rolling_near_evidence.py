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


def test_superseded_cruise_review_yields_between_floor_exposures(monkeypatch):
    from attue import raster_native

    current = raster(source_depth_valid=True)
    latest_unknown = raster()
    earlier_clear = raster(0)
    floor = (earlier_clear, latest_unknown)
    sweeps = [(Pose(*current.pose), Segment(.30, 0.))]
    visited = []
    original = raster_native.conservative_floor

    def project(codes, u, v, yaw):
        visited.append(int(codes[0, 0]))
        return original(codes, u, v, yaw)

    monkeypatch.setattr(raster_native, 'conservative_floor', project)
    assert not raw_supports_rolling_sweeps(current, sweeps, .1, require_measured_free=True,
                                          floor_frames=floor, cancelled=lambda: bool(visited))
    assert visited == [-1]
    visited.clear()
    assert raw_supports_rolling_sweeps(current, sweeps, .1, require_measured_free=True, floor_frames=floor)
    assert visited == [-1, 0]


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
