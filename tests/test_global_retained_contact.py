import math
from dataclasses import replace

import numpy as np
import pytest

from attue.planner import Segment
from attue.unified_continuation import NearContact
from attue.unified_routes import RouteMap, UnifiedRoutePlanner, _MapHistory, _guide_grid, _solve
from test_unified_first_leg import CONTEXT, stopped
from test_unified_routes import SCOPE, START, frame, goal, wait_for


@pytest.mark.parametrize("release", ["measured_free", "expiry"])
def test_same_goal_gets_a_checked_bypass_and_recovers_the_direct_arc_without_new_history(release):
    clock, published = [10.11], []
    planner = UnifiedRoutePlanner(published.append, clock=lambda: clock[0])
    person = replace(goal(xy=(1., -.65)), target_xy=(3.4, -.65))
    near = frame(at=10.10, fill=-1)
    near.cells[44, 31] = 1
    obstacle = NearContact.measured(near, 44, 31)
    planner.start()
    try:
        planner.submit(person, frame(at=10.), **CONTEXT)
        wait_for(lambda: planner.latest() is not None)
        initial = planner.latest()
        assert obstacle.blocks(START, initial.segments, initial.clearance_m)
        planner.set_motion(stopped(clock[0], route=initial))
        planner.submit_near_map(near, epoch=SCOPE)
        wait_for(lambda: planner.latest().reason == 'follow_station'
                 and planner.latest().segments != initial.segments)
        bypass = planner.latest()
        assert bypass.map_revision == initial.map_revision and bypass.source_cap == initial.source_cap
        assert not obstacle.blocks(bypass.start, bypass.segments, bypass.clearance_m)
        assert bypass.segments[0].angle > 0. > initial.segments[0].angle
        if release == "measured_free":
            clock[0] = 10.15
            cleared = frame(at=10.14, fill=-1)
            cleared.cells[44, 31] = 0
            planner.submit_near_map(cleared, epoch=SCOPE)
        else:
            clock[0] = obstacle.expires_at + .01
        wait_for(lambda: planner.latest().revision > bypass.revision
                 and planner.latest().segments == initial.segments)
        assert not planner.error
    finally:
        planner.close()


def test_detour_guide_projects_a_rotated_source_cell_at_its_world_position():
    history = _MapHistory(.05).update(frame(), SCOPE, 1)
    free, _, step = _guide_grid(history)
    x, y = history.origin[0]+15*step, history.origin[1]+20*step
    # The source cell is centred 0.30 m ahead of its own rotated axle frame.
    yaw = math.pi/4
    pose = (x-.3*math.cos(yaw), y-.3*math.sin(yaw), yaw)
    view = RouteMap(np.ones((1, 1), np.int8), (.275, -.025), .05, pose, 10.1, 101)
    contact = NearContact.measured(view, 0, 0)
    assert contact.world_center == pytest.approx((x, y))
    with_contact, _, _ = _guide_grid(history.for_solve(START, contact, 10.2))
    assert set(zip(*np.nonzero(free & ~with_contact))) == {(r, c) for r in (19, 20) for c in (14, 15)}
    assert history.retained_contact is None
    assert history.for_solve(START, contact, contact.expires_at).retained_contact is None


def test_contact_inside_nominal_clearance_cannot_narrow_that_clearance_to_start_moving():
    history = _MapHistory(.05).update(frame(), SCOPE, 1)
    near = RouteMap(np.ones((1, 1), np.int8), (1.175, -.025), .05, (0., 0., 0.), 10.1, 101)
    contact = NearContact.measured(near, 0, 0)
    parked = (Segment(0., 0.),)
    assert contact.blocks(START, parked, .10)
    assert not contact.blocks(START, parked, .03)
    geometry = history.for_solve(START, contact, 10.2)
    assert geometry.clearance == history.for_pose(START).clearance == .10
    legs, reason, _ = _solve(goal(), START, geometry, ())
    assert not legs and reason == 'measured_chassis_contact'
