"""A gap may preserve one map without granting unearned route clearance."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute
from attue.unified_routes import UnifiedRoutePlanner, _MapHistory
from attue.unified_session import UnifiedNavigation
from test_perception import MOUNT
from test_unified_execution import Axle
from test_unified_routes import START, frame, goal
from test_world_wheel_gap_bridge import stable_world


def test_retained_wall_is_guarded_only_until_measured_again():
    world = stable_world()
    epoch = world.epoch
    history = _MapHistory(.1, wheel_world=world)
    wall = frame(at=1.2, fill=-1)
    wall.cells[50, 40] = 1
    first = history.update(wall, epoch, 1)
    world.update_wheels([(1.51, 17, 6, True)])
    assert world.epoch == epoch
    old_wall = history.update(frame(at=1.51, fill=-1), epoch, 2)
    # A collision margin is derived for the solver. Only the same hit is measured.
    np.testing.assert_array_equal(first.cells, old_wall.cells)
    assert sum(map(len, old_wall.grid.blocked)) > sum(map(len, first.grid.blocked))
    measured_again = history.update(replace(wall, stamp=1.55), epoch, 3)
    assert measured_again.grid.blocked == first.grid.blocked
    cleared = history.update(frame(at=1.6, fill=0), epoch, 4)
    assert not any(cleared.grid.blocked)


def test_same_map_old_offer_and_new_first_edge_compete_on_remaining_clearance():
    world = stable_world()
    epoch = world.epoch
    world.update_wheels([(1.51, 17, 6, True)])
    planner = UnifiedRoutePlanner(wheel_world=world)
    route = GlobalRoute('s', epoch, 1, 1, START, (Segment(1., 0.),), 2.5,
                        source_stamp=1.52, pose_reference_at=1.2)
    assert not planner._route_within_wheel_margin(route, START)
    new = replace(route, revision=2, pose_reference_at=1.51)
    assert planner._route_within_wheel_margin(new, START)
    assert planner._needs_first_leg(route, None, SimpleNamespace(pose=START), None, 1.52)


def test_middle_observation_only_inherits_the_second_gap():
    world = stable_world((17,17))
    epoch = world.epoch
    history = _MapHistory(.1, wheel_world=world)
    old = frame(at=1.2, fill=-1)
    old.cells[35,40] = old.cells[65,40] = 1
    history.update(old, epoch, 1)
    world.update_wheels([(1.55,17,17,True), (1.65,17,17,True)])
    middle = frame(at=1.65, fill=-1)
    middle.cells[65,40] = 1
    history.update(middle, epoch, 2)
    world.update_wheels([(2.,17,17,True)])
    final = history.update(frame(at=2., fill=-1), epoch, 3)
    hits = np.argwhere(final.cells == 1)
    lower, upper = sorted(map(tuple, hits))
    # The two columns are equally far from the axle. The second was seen
    # again after the first gap, so its collision envelope must be narrower.
    assert len(final.grid.blocked[lower[0]]) > len(final.grid.blocked[upper[0]])


def test_stale_wall_blocks_only_a_near_edge_in_its_uncertainty_region():
    world = stable_world()
    epoch = world.epoch
    planner = UnifiedRoutePlanner(wheel_world=world)
    old = frame(at=1.2, fill=-1)
    old.cells[50,40] = 1  # x in [2.0, 2.1], y in [0.0, 0.1].
    geometry = _MapHistory(.1).update(old, epoch, 1)
    world.update_wheels([(1.51, 17, 6, True)])
    close = (1.6, .15, 2.0, .25)
    clear = (1.0, -1.0, 2.0, -.6)
    for geo, views in ((geometry, ()), (None, ((old, 2.2),))):
        assert planner._gap_conflicts(epoch, START, close, geo, views, None, 1.52)
        assert not planner._gap_conflicts(epoch, START, clear, geo, views, None, 1.52)


@pytest.mark.parametrize("finish", ["in_scope", "new_epoch", "expired", "motor_fault"])
def test_pending_near_depth_keeps_latest_real_exposure_only(tmp_path, finish):
    now = [1.44]
    nav = UnifiedNavigation(Mock(), MOUNT, Mock(), tmp_path, wheel_model=Axle(),
                            clock=lambda: now[0], scene_archive=False)
    nav.world = stable_world()
    nav.routes = Mock()
    epoch = nav.world.epoch
    raw = np.ones((8, 8), np.int8)
    def packet(stamp, cap):
        return SimpleNamespace(depth_exposure_s=stamp, camera_generation=epoch[0], cap=cap,
                               prepared_layers=(raw, raw, raw.astype(bool), None))
    for stamp, cap in ((1.40, 40), (1.43, 43), (1.41, 41)):
        nav._deliver_near_depth(packet(stamp, cap))
    nav.routes.submit_near_map.assert_not_called()
    nav.world.update_wheels([(1.51, 17, 6, True)])
    now[0] = 1.51
    if finish == "new_epoch":
        nav.world.set_generation(epoch[0]+1)
    elif finish == "expired":
        now[0] = 2.3
    elif finish == "motor_fault":
        nav.invalidate_wheels(1.44)
    nav._retry_near_depth(nav.world.epoch)
    nav._retry_near_depth(nav.world.epoch)
    if finish == "in_scope":
        nav.routes.submit_near_map.assert_called_once()
        arrived, = nav.routes.submit_near_map.call_args.args
        assert (arrived.cap, arrived.stamp) == (43, 1.43)
        assert arrived.pose == nav.world.pose_at(1.43, epoch=epoch)
    else:
        nav.routes.submit_near_map.assert_not_called()


def test_clipped_route_keeps_old_geometry_and_target_reference_time():
    world = stable_world()
    planner = UnifiedRoutePlanner(clock=lambda: 1.55, wheel_world=world)
    original = replace(goal(at=1.2), epoch=world.epoch)
    planner.submit(original, None, session_id="s", epoch=world.epoch, pose=START)
    with planner._cv:
        planner._publish(planner._input, (Segment(1., 0.),), START, 'follow_station',
                         2.5, 1, pose_reference_at=1.14)
        a = planner.latest()
        planner._publish(planner._input, (Segment(.6, 0.),), Pose(.15, 0., 0.),
                         'measured_route_limit', 2.5, 2, basis=a, pose_reference_at=1.53)
    assert a.pose_reference_at == planner.latest().pose_reference_at == 1.14


@pytest.mark.parametrize('variant', ['fresh', 'old_frame', 'current_wall', 'historical_wall',
                                      'unfused_wall', 'new_gap'])
def test_gap_margin_requires_a_bounded_post_gap_edge_before_publication(variant):
    from attue.unified_routes import _LocalCandidate, _solve
    from test_unified_first_leg import stopped

    world = stable_world()
    epoch = world.epoch
    scope = 's', epoch
    history = _MapHistory(.1, wheel_world=world)
    prior = frame(at=1.2, fill=-1)
    # The measured square is beside the vehicle; only its uncertainty reaches the chassis.
    prior.cells[54, 25] = 1
    if variant == 'historical_wall':
        prior.cells[50, 25] = 1
    history.update(prior, epoch, 1)
    world.update_wheels([(1.51, 17, 6, True)])
    geometry = history.update(frame(at=1.51, fill=-1), epoch, 2)
    assert geometry.measured_grid is not None
    now = 1.57
    g = replace(goal(at=1.52), epoch=epoch)
    reason = _solve(g, START, geometry, ())[1]
    assert reason == ('measured_chassis_contact' if variant == 'historical_wall' else 'wheel_gap_local_review')

    p = UnifiedRoutePlanner(clock=lambda: now, wheel_world=world)
    p.submit(g, None, session_id=scope[0], epoch=epoch, pose=START)
    motion = stopped(1.55, scope=scope)
    p.set_motion(motion)
    p._geometry = geometry
    if variant == 'unfused_wall':
        old = frame(at=1.20, fill=-1)
        old.cells[50, 28] = 1
        p.submit_near_map(old, epoch=epoch)
    near = frame(at=1.19 if variant == 'old_frame' else 1.54, fill=-1)
    near.cells[70, 70] = 0  # sensor supplied returns; old wall's column stays unknown
    if variant == 'current_wall':
        near.cells[50, 32] = 1
    p.submit_near_map(near, epoch=epoch)
    leg = Segment(.3, 0.)
    candidate = _LocalCandidate(p._input, near, START, leg, near.stamp+.75, p._fence,
                                motion, geometry, .03, None)
    if variant == 'new_gap':
        world.update_wheels([(1.82, 17, 6, True)])
    assert bool(p._offer_first_leg(candidate)) == (variant == 'fresh')
    if variant == 'fresh':
        active = p.latest()
        assert active.segments == (leg,) and p._edge_checked_since_gap(active)
        assert not p._edge_checked_since_gap(replace(active, pose_reference_at=1.2))
        assert not p._post_gap_edge(epoch, near, now, motion, (START, (Segment(.6, 0.),)), .03)

        # On the following feedback and depth, renew this exact rolling segment.
        # The retained margin is the same; the new measured sweep remains clear.
        now = active.valid_until - .12
        p.set_motion(replace(motion, route=active, feedback_at=now-.01, velocity=.05,
                             peak_rpm=5., acknowledged_motion=(.05, 0., 5.)))
        next_frame = replace(near, stamp=now-.02, cap=near.cap+1)
        p.submit_near_map(next_frame, epoch=epoch)
        assert p._renew_checked_edge(active, next_frame)
        renewed = p.execution_deadline(active)
        assert renewed > active.valid_until and p.latest() is active

        now = renewed-.12
        p.submit(replace(g, evidence_at=now, valid_until=now+1.2), None,
                 session_id=scope[0], epoch=epoch, pose=START)
        p.set_motion(replace(p._motion, feedback_at=now-.01))
        blocked = replace(next_frame, stamp=now-.02, cap=next_frame.cap+1, cells=next_frame.cells.copy())
        blocked.cells[50,32] = 1
        p.submit_near_map(blocked, epoch=epoch)
        assert not p._renew_checked_edge(active, blocked)
