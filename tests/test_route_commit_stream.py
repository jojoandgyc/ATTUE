"""Concurrency checks at the common publication worker using only in-memory inputs."""
from dataclasses import replace
import math
import threading
from unittest.mock import patch

import numpy as np
import pytest

from attue.planner import Pose, Segment
from attue.spatial_frames import compose_planar, inverse_planar
from attue.swept_geometry import first_contact
from attue.unified_local import pending_route_contact, review_committed_view
from attue.unified_routes import UnifiedRoutePlanner
from test_unified_first_leg import stopped
from test_unified_routes import SCOPE, START, frame, goal, wait_for


CONTEXT = dict(session_id='run', epoch=SCOPE, pose=START)
PUBLICATION = 'attue-route-publication'


def observation(at, *, hit=None, free=None, cap=110):
    # Returns outside the route establish a valid exposure even when the
    # route corridor is entirely unknown. A zero explicitly clears a cell.
    source = replace(frame(at=at, fill=-1), cap=cap)
    source.cells[85, 90] = 0
    if hit is not None:
        source.cells[hit] = 1
    if free is not None:
        source.cells[free] = 0
    return source


def after_publication_sweep(inject):
    def check(*args, **kwargs):
        result = pending_route_contact(*args, **kwargs)
        if threading.current_thread().name == PUBLICATION:
            inject()
        return result
    return patch('attue.unified_routes.pending_route_contact', check)


@pytest.mark.parametrize("usable", [True, False], ids=["ready-edge", "aged-edge"])
def test_global_commit_retry_gives_ready_first_edge_one_turn(usable):
    # A candidate arrives while the publisher sweeps a long answer. A new
    # measured axle position requires another pass over that answer.
    clock, commits = [10.], []
    entered, release = threading.Event(), threading.Event()
    planner = UnifiedRoutePlanner(commits.append, clock=lambda: clock[0])

    def pause_full_review():
        if not entered.is_set():
            entered.set()
            assert release.wait(4.)

    with after_publication_sweep(pause_full_review):
        planner.start()
        try:
            planner.set_motion(stopped(9.99))
            planner.submit(goal(), frame(at=9.9), **CONTEXT)
            assert entered.wait(2.)
            planner.set_motion(stopped(10., pose=Pose(.01, 0., 0.)))
            planner.submit_near_map(frame(at=9.98), epoch=SCOPE)
            wait_for(lambda: planner._local_candidate is not None)
            if not usable:
                # The map and destination still have time, the near exposure
                # has too little for a new command and its braking margin.
                clock[0] = 10.68
                planner.set_motion(stopped(10.67, pose=Pose(.01, 0., 0.)))
            release.set()
            wait_for(lambda: bool(commits))
            assert commits[0].reason == ('global_first_leg' if usable else 'follow_station')
            wait_for(lambda: any(r.reason == 'follow_station' for r in commits))
            assert planner.error is None
        finally:
            release.set()
            planner.close()


@pytest.mark.parametrize('path', ['first_leg', 'full'])
@pytest.mark.parametrize('yaw', [0., math.pi/4.], ids=['axis-aligned', 'diagonal'])
def test_off_path_changes_keep_arriving_until_the_first_commit(path, yaw):
    # Each publication review sees a different positive on the far left.
    # A retry that only succeeds after the camera stops fails this test.
    updates, commits = [], []
    planner = UnifiedRoutePlanner(lambda r: commits.append((r, len(updates))), clock=lambda: 10.)
    pose = Pose(0., 0., yaw)
    target = replace(goal(xy=(3.*math.cos(yaw), 3.*math.sin(yaw))), heading=yaw)
    exposure_pose = (0., 0., yaw)

    def inject():
        index = len(updates)
        if index < 32 and not commits:
            stamp = 9.8 + .005*index
            # For the diagonal case these side cells are inside the world
            # AABB but at least 0.6 m from its straight centreline in the camera.
            cell = (56+index//8, 24+index%8) if yaw else (80, 30+index)
            source = replace(observation(stamp, hit=cell, cap=200+index), pose=exposure_pose)
            updates.append(source)
            planner.submit_near_map(source, epoch=SCOPE)

    with after_publication_sweep(inject):
        try:
            initial = None if path == 'first_leg' else replace(frame(at=9.5), pose=exposure_pose)
            planner.submit(target, initial, **{**CONTEXT, 'pose': pose})
            if path == 'first_leg':
                planner.set_motion(stopped(9.99, pose=pose))
            planner.submit_near_map(replace(frame(at=9.7), pose=exposure_pose), epoch=SCOPE)
            planner.start()
            wait_for(lambda: commits or planner.error)
            assert planner.error is None
            route, count = commits[0]
            assert route.segments and route.reason == ('global_first_leg' if path == 'first_leg' else 'follow_station')
            assert 0 < count < 32
        finally:
            planner.close()


@pytest.mark.parametrize('source_kind', ['near', 'full'])
@pytest.mark.parametrize('clear', [False, True], ids=['newer-hole', 'measured-free'])
def test_unsampled_obstacle_survives_newer_history_until_its_cell_is_free(source_kind, clear):
    # A wall may be seen only by the fast camera stream, or on a previous
    # full raster. The later full CAP does not see that part of the floor.
    commits, traces = [], []
    planner = UnifiedRoutePlanner(commits.append, clock=lambda: 10., trace=lambda _, **row: traces.append(row))
    wall = (50, 32)
    blocked_view = observation(9.80, hit=wall)
    planner.start()
    try:
        if source_kind == 'near':
            planner.submit_near_map(blocked_view, epoch=SCOPE)
        else:
            assert planner.submit_map(blocked_view, epoch=SCOPE)
            wait_for(lambda: planner._map_revision == 1)
        assert planner.submit_map(observation(9.95, free=wall if clear else None), epoch=SCOPE)
        wait_for(lambda: planner._geometry is not None and planner._geometry.stamp == 9.95)
        planner.submit(goal(), None, **CONTEXT)
        wait_for(lambda: commits or any(row.get('phase') == 'discarded' for row in traces) or planner.error)
        assert planner.error is None
        if clear:
            assert commits and commits[0].reason == 'follow_station'
        else:
            assert all(pending_route_contact(r, r.start, None, [(blocked_view, 10.6)], 10.) is None
                       for r in commits)
    finally:
        planner.close()


@pytest.mark.parametrize('kind', ['wall', 'wall_then_hole', 'wall_then_free', 'session', 'epoch', 'withdraw'])
def test_changes_after_first_leg_sweep_are_checked_before_any_commit(kind):
    entered, release, finished = (threading.Event() for _ in range(3))
    commits = []
    planner = UnifiedRoutePlanner(commits.append, clock=lambda: 10.)
    original_offer = planner._offer_first_leg
    initial = frame(at=9.80)

    def hold_once():
        if not entered.is_set():
            entered.set()
            assert release.wait(4.)

    def offer(candidate):
        try:
            return original_offer(candidate)
        finally:
            if candidate.frame is initial:
                finished.set()

    withdrawer = None
    with after_publication_sweep(hold_once), patch.object(planner, '_offer_first_leg', offer):
        planner.start()
        try:
            planner.submit(goal(), None, **CONTEXT)
            planner.set_motion(stopped(9.99))
            planner.submit_near_map(initial, epoch=SCOPE)
            assert entered.wait(2.)
            if kind == 'session':
                planner.submit(None, None, **{**CONTEXT, 'session_id': 'next'})
            elif kind == 'epoch':
                planner.submit_near_map(frame(at=9.96), epoch=(2, 1))
            elif kind == 'withdraw':
                withdrawer = threading.Thread(target=planner.withdraw, args=('run', SCOPE, START, 'operator_pause'))
                withdrawer.start()
                wait_for(lambda: planner._withdrawal is not None)
            else:
                wall = (50, 32)
                planner.submit_near_map(observation(9.90, hit=wall), epoch=SCOPE)
                if kind != 'wall':
                    cleared = wall if kind == 'wall_then_free' else None
                    planner.submit_near_map(observation(9.95, free=cleared, cap=111), epoch=SCOPE)
            release.set()
            assert finished.wait(2.)
            if kind == 'wall_then_free':
                wait_for(lambda: any(r.segments for r in commits))
            else:
                assert not any(r.segments for r in commits)
            assert planner.error is None
        finally:
            release.set()
            if withdrawer:
                withdrawer.join(2.)
            planner.close()


@pytest.mark.parametrize('speed_source', ['measured', 'acknowledged'])
def test_new_braking_envelope_hits_a_history_cell_outside_the_forward_leg(speed_source):
    # The rear contact is absent from all fresh exposures. Only history
    # retains it, and only the new reverse stopping sweep can touch it.
    now, commits, traces = [8.], [], []
    changed = threading.Event()
    planner = UnifiedRoutePlanner(commits.append, clock=lambda: now[0], trace=lambda _, **row: traces.append(row))
    still = stopped(9.98)
    if speed_source == 'measured':
        moving = replace(still, velocity=-.35, peak_rpm=24., feedback_at=9.99)
    else:
        moving = replace(still, acknowledged_motion=(-.35, 0., 24.), feedback_at=9.99)

    def brake_update():
        if not changed.is_set():
            planner.set_motion(moving)
            changed.set()

    with after_publication_sweep(brake_update):
        planner.start()
        try:
            assert planner.submit_map(observation(7.95, hit=(50, 16)), epoch=SCOPE)
            wait_for(lambda: planner._map_revision == 1)
            now[0] = 10.
            assert planner.submit_map(observation(9.95), epoch=SCOPE)
            wait_for(lambda: planner._map_revision == 2)
            planner.set_motion(still)
            planner.submit(goal(), None, **CONTEXT)
            wait_for(lambda: commits or any(r.get('phase') == 'discarded' for r in traces) or planner.error)
            assert planner.error is None and changed.is_set()
            assert not any(r.segments for r in commits)
        finally:
            planner.close()


@pytest.mark.parametrize('clear', [False, True], ids=['newer-hole', 'measured-free'])
def test_stopped_remainder_checks_observations_during_its_final_review(clear):
    clock, commits, traces = [10.], [], []
    planner = UnifiedRoutePlanner(commits.append, clock=lambda: clock[0], trace=lambda _, **row: traces.append(row))
    wall_cell = (50, 46)  # 2.6 m ahead, beyond both the stopped body and the first edge.
    wall = observation(10.67, hit=wall_cell, cap=311)
    checked = replace(frame(at=10.60), cap=310)
    injected = threading.Event()

    def review(route, pose, motion, view, now, **options):
        result = review_committed_view(route, pose, motion, view, now, **options)
        if view is checked and result[0] == 'clear' and not injected.is_set():
            injected.set()
            planner.submit_near_map(wall, epoch=SCOPE)
            planner.submit_near_map(observation(10.69, free=wall_cell if clear else None, cap=312), epoch=SCOPE)
        return result

    with patch.object(planner, '_offer_first_leg', lambda _: None), patch('attue.unified_routes.review_committed_view', review):
        planner.start()
        try:
            planner.submit(goal(), frame(at=8.90), **CONTEXT)
            wait_for(lambda: commits)
            first = commits[0]
            clock[0] = 10.70
            planner.submit(replace(goal(at=10.65), cap=301), None, **CONTEXT)
            planner.set_motion(stopped(10.69))
            assert planner.execution_deadline(first) < clock[0]
            planner.submit_near_map(checked, epoch=SCOPE)
            if clear:
                wait_for(lambda: any(r.reason == 'revalidated_global_remainder' for r in commits[1:]) or planner.error)
            else:
                wait_for(lambda: any(r.get('phase') == 'global_remainder_review' for r in traces) or planner.error)
                assert all(pending_route_contact(r, r.start, None, [(wall, 11.47)], clock[0]) is None
                           for r in commits[1:])
            assert injected.is_set() and planner.error is None
        finally:
            planner.close()


@pytest.mark.parametrize('legs,camera_yaw', [
    ((Segment(.7, 0.),), math.pi/4.),
    ((Segment(-.35, -.6),), -math.pi/4.),
    ((Segment(0., 1.1),), math.pi/2.),
    ((Segment(.55, .8), Segment(.3, -.6)), .37),
], ids=['diagonal-straight', 'reverse-arc', 'turn-in-place', 'two-arcs'])
def test_final_cell_proof_never_clears_an_exact_contact(legs, camera_yaw):
    from attue.unified_local import SweptCellProof, clear_outside_sweeps, sweep_world_bounds

    start = Pose(.22, -.17, math.pi/4.)
    sweeps = [(start, Segment(-.17, .2)), (start, Segment(.11, -.3))]
    at = start
    for leg in legs:
        sweeps.append((at, leg))
        at = leg.advance(at)
    bounds = sweep_world_bounds(sweeps, .1)
    proof = SweptCellProof(sweeps, .1)
    assert proof.vertices is not None
    source = replace(frame(), cells=np.zeros((40, 60), dtype=np.int8), origin=(-2., -2.),
                     pose=(-.12, .08, camera_yaw))
    allowed = np.zeros_like(source.cells, dtype=bool)
    for row, col in np.ndindex(allowed.shape):
        source.cells[row, col] = 1
        allowed[row, col] = clear_outside_sweeps(source, bounds, 16384, proof)
        source.cells[row, col] = 0
    assert allowed.any() and not allowed.all()
    # Test the union of every allowed cell against the independent continuous
    # sweep. One false clearance anywhere in the raster supplies a witness.
    inverse = inverse_planar(source.pose)
    for at, arc in sweeps:
        local = compose_planar(inverse, (at.x, at.y, at.yaw))
        witness = first_contact(lambda r0,r1,c0,c1: allowed[r0:r1,c0:c1], allowed.shape,
                                source.origin, source.resolution, local, arc.distance, arc.angle, 1.,
                                clearance=.1, inspect_visible_portion=True)
        assert not isinstance(witness, tuple), (at, arc, witness)


@pytest.mark.parametrize('layer', ['cells', 'static', 'dynamic'])
def test_final_proof_rejects_cell_tangent_to_reverse_braking_at_45_degrees(layer):
    from attue.unified_local import SweptCellProof, braking_sweeps, clear_outside_sweeps, sweep_world_bounds

    pose = Pose(.30, -.18, math.pi/4.)
    motion = stopped(9.99, pose=pose, acknowledged_motion=(-.35, 0., 24.))
    brakes = braking_sweeps(motion, 10.)
    sweeps = [*brakes, (pose, Segment(.30, 0.))]
    bounds = sweep_world_bounds(sweeps, .1)
    proof = SweptCellProof(sweeps, .1)
    # The right boundary of column 10 coincides with the rear braking
    # envelope after reaction and deceleration. The forward route misses it.
    edge = -.15 - .10 - .35*(.11 + 24./(2.*60.) + .10)
    source = replace(frame(fill=-1), origin=(edge-1.1, -5.), pose=(pose.x, pose.y, pose.yaw))
    hit = (50, 10)
    mask = np.zeros_like(source.cells, dtype=bool)
    mask[hit] = True
    if layer == 'cells':
        source.cells[hit] = 1
    elif layer == 'static':
        source = replace(source, static=mask.astype(np.int8))
    else:
        source = replace(source, dynamic=mask)

    def exact(arc):
        return first_contact(lambda r0,r1,c0,c1: mask[r0:r1,c0:c1], mask.shape,
                             source.origin, source.resolution, (0.,0.,0.), arc.distance, arc.angle, 1.,
                             clearance=.1, inspect_visible_portion=True)

    assert not isinstance(exact(sweeps[-1][1]), tuple)
    assert exact(brakes[0][1])[:2] == hit
    assert not clear_outside_sweeps(source, bounds, 16384, proof)
