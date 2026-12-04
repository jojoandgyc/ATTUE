from dataclasses import replace
import math
import threading
import time
from unittest.mock import patch

import numpy as np
import pytest

from attue.planner import Pose
from attue.spatial_frames import apply_planar, inverse_planar
from attue.unified_routes import (
    RouteMap, UnifiedRoutePlanner, _MapHistory, _clear_prefix, _solve,
)
from attue.unified_world import UnifiedWorld, WorldGoal


SCOPE = (1, 1)
START = Pose(0.,0.,0.)


def goal(at=10., xy=(3.,0.), kind='follow'):
    return WorldGoal(SCOPE,(1,2,3),kind,(0.,0.,0.),(4.4,0.),xy,0.,1,at,at,at+1.2,100)


def frame(at=10., fill=0, wall=False):
    cells = np.full((100,110), fill, dtype=np.int8)
    if wall:
        cells[48:53, 40:42] = 1
    return RouteMap(cells,(-2.,-5.),.10,(0.,0.,0.),at,round(10*at))


def wait_for(pred):
    deadline = time.monotonic()+4.
    while time.monotonic()<deadline:
        if pred():
            return
        time.sleep(.005)
    assert pred()


def test_unknown_cells_are_not_obstacles_and_goal_station_is_exact():
    g = _MapHistory(.1).update(frame(fill=-1), SCOPE, 1)
    legs, reason, _ = _solve(goal(xy=(2.,.5)), START, g, ())
    assert reason=='follow_station'
    end = START
    for leg in legs:
        end = leg.advance(end)
    assert math.dist((end.x,end.y),(2.,.5))<1.e-8
    assert abs(end.yaw)<1.e-8


@pytest.mark.parametrize("recorded_pose, recorded_target", [
    ((.01746575, -.02922976, -.16591482), (2.51329045, -.01777546)),  # CAP179
    ((-.07063059, .25883268, -.70977352), (2.47723031, -1.03985153)),  # CAP393
])
@pytest.mark.parametrize("side", [1, -1])
def test_visible_target_approach_starts_toward_the_target(recorded_pose, recorded_target, side):
    world = UnifiedWorld(None)
    forward, left = apply_planar(inverse_planar(recorded_pose), recorded_target)
    target = apply_planar(recorded_pose, (forward, side*left))
    station, heading = world._station(recorded_pose, target, visible=True)
    follow = replace(goal(), pose=recorded_pose, target_xy=target, station_xy=station, heading=heading)
    start = Pose(*recorded_pose)
    geometry = _MapHistory(.1).update(frame(fill=-1), SCOPE, 1)

    segments, reason, _ = _solve(follow, start, geometry, ())
    assert reason == "follow_station"
    arc, = segments
    assert arc.distance > 0 and side*arc.angle > 0
    end = arc.advance(start)
    assert end.yaw == pytest.approx(heading)
    camera_pose = end.x + math.cos(end.yaw), end.y + math.sin(end.yaw), end.yaw
    assert apply_planar(inverse_planar(camera_pose), target) == pytest.approx((1.4, 0.))


def test_visible_target_at_follow_distance_or_closer():
    world = UnifiedWorld(None, camera_xy=(1., .2))
    geometry = _MapHistory(.1).update(frame(fill=-1), SCOPE, 1)
    for target in ((2.4,.2), (1.9,.4)):
        station, heading = world._station((0.,0.,0.), target, visible=True)
        follow = replace(goal(), target_xy=target, station_xy=station, heading=heading)
        segments, reason, _ = _solve(follow, START, geometry, ())
        if target == (2.4,.2):
            assert reason == "following_distance" and not segments
        else:
            arc, = segments
            assert arc.distance < 0 and arc.angle > 0
            end = arc.advance(START)
            camera = apply_planar((end.x,end.y,end.yaw), world.camera_xy)
            assert apply_planar(inverse_planar((*camera,end.yaw)), target) == pytest.approx((1.4, 0.))


def test_measured_obstacle_is_routed_around_and_full_curve_verified():
    g = _MapHistory(.1).update(frame(wall=True), SCOPE, 1)
    legs, reason, _ = _solve(goal(xy=(4.,0.)),START,g,())
    assert reason=='obstacle_detour'
    assert _clear_prefix(g,START,legs)==(legs,True)
    p = START
    for leg in legs:
        p=leg.advance(p)
    assert math.dist((p.x,p.y),(4.,0.)) < .04


def test_alternate_rolling_station_beats_first_reachable_pivot_around_obstacle():
    measured = frame()
    measured.cells[44, 33] = 1
    geometry = _MapHistory(.1).update(measured, SCOPE, 1)
    target = (3.5, -1.)
    station, heading = UnifiedWorld(None)._station((0., 0., 0.), target, visible=True)
    follow = replace(goal(), target_xy=target, station_xy=station, heading=heading)
    legs, reason, _ = _solve(follow, START, geometry, ())
    assert reason == 'follow_station' and legs[0].distance > 0.
    assert _clear_prefix(geometry, START, legs) == (legs, True)


def test_last_metric_course_respects_blockage_and_cannot_reverse_past_station():
    course = replace(goal(xy=(3., 0.)), evidence_kind='last_metric_course')
    geometry = _MapHistory(.1).update(frame(wall=True), SCOPE, 1)
    legs, reason, _ = _solve(course, START, geometry, ())
    assert reason == 'measured_route_limit' and 0. < legs[0].distance < 3.
    assert _clear_prefix(geometry, START, legs) == (legs, True)
    assert not _solve(course, Pose(3.2, 0., 0.), geometry, ())[0]


def test_unclassified_positive_and_transient_person_expire_separately_from_static():
    history = _MapHistory(.1)
    f = frame(wall=True)
    unknown = np.full_like(f.cells,-1)
    dynamic = np.zeros_like(f.cells,bool)
    dynamic[52,42] = True
    g = history.update(replace(f,static=unknown,dynamic=dynamic), SCOPE,1)
    assert np.count_nonzero(g.cells==1)>=11
    empty = replace(f,cells=unknown,static=unknown,dynamic=None)
    g = history.update(replace(empty,stamp=10.6), SCOPE,2)
    assert np.any(g.cells==1)
    g = history.update(replace(empty,stamp=10.9), SCOPE,3)
    assert not np.any(g.cells==1)
    history.update(replace(f,stamp=11.,static=f.cells), SCOPE,4)
    g = history.update(replace(empty,stamp=13.), SCOPE,5)
    assert np.any(g.cells==1)


def test_stale_solve_cannot_reopen_new_obstacle_even_when_solver_is_blocked():
    clock = [10.]
    planner = UnifiedRoutePlanner(clock=lambda:clock[0])
    entered,release = threading.Event(),threading.Event()
    original = _solve
    def slow(g,p,geometry,visited,**options):
        if g.cap==101 and not release.is_set():
            entered.set()
            assert release.wait(3.)
        return original(g,p,geometry,visited,**options)
    kwargs = dict(session_id='run',epoch=SCOPE,pose=START)
    with patch('attue.unified_routes._solve',slow):
        planner.start()
        try:
            planner.submit(goal(),frame(),**kwargs)
            wait_for(lambda:planner.latest() is not None)
            a = planner.latest()
            assert len(a.segments)==1
            clock[0] = 10.1
            target = replace(goal(at=10.1),cap=101)
            planner.submit(target,None,**kwargs)
            assert entered.wait(3.)
            planner.submit(target,frame(at=10.1,wall=True),**kwargs)
            wait_for(lambda:planner.latest().restriction_revision>a.revision)
            clipped = planner.latest()
            assert clipped.reason=='measured_route_limit'
            assert sum(s.distance for s in clipped.segments)<1.
            release.set()
            wait_for(lambda:planner.latest().revision>clipped.revision)
            b = planner.latest()
            assert b.restriction_revision >= clipped.revision
            # The raw raster can fence A before the corresponding history revision is ready.
            assert b.map_revision >= clipped.map_revision
            assert b.source_cap==101
            assert not planner.error
        finally:
            release.set()
            planner.close()


def test_withdraw_cancels_pending_work_and_old_epoch_cannot_revive():
    planner = UnifiedRoutePlanner(clock=lambda:10.)
    planner.start()
    kwargs=dict(session_id='run',epoch=SCOPE,pose=START)
    try:
        planner.submit(goal(),frame(),**kwargs)
        wait_for(lambda:planner.latest() is not None)
        planner.withdraw('run',SCOPE,START,'pause')
        assert not planner.latest().segments
        planner.submit(goal(), frame(at=10.01), **kwargs)
        assert not planner.latest().segments
        planner.submit(None,None,session_id='new',epoch=(2,1),pose=START)
        planner.submit(goal(),frame(at=10.1),**kwargs)
        assert planner.latest() is None
    finally:
        planner.close()


def test_pause_retains_physical_map_and_new_epoch_drops_it():
    planner = UnifiedRoutePlanner(clock=lambda:10.)
    planner.start()
    try:
        planner.submit(goal(),frame(wall=True),session_id='gate-1',epoch=SCOPE,pose=START)
        wait_for(lambda:planner.latest() is not None and planner.latest().reason=='obstacle_detour')
        old = planner.latest()
        assert old.reason=='obstacle_detour'
        planner.submit(goal(),None,session_id='gate-2',epoch=SCOPE,pose=START)
        wait_for(lambda:planner.latest() is not None and planner.latest().reason=='obstacle_detour')
        assert planner.latest().reason=='obstacle_detour'
        assert planner.latest().map_revision==old.map_revision
        planner.submit(replace(goal(),epoch=(1,2)),frame(at=10.1),
                       session_id='gate-2',epoch=(1,2),pose=START)
        wait_for(lambda:planner.latest() is not None)
        assert planner.latest().reason=='follow_station'
    finally:
        planner.close()


def test_slow_earlier_target_cannot_issue_translation_after_target_moves_to_follow_distance():
    entered, release = threading.Event(),threading.Event()
    published = []
    original = _solve
    def delayed(g,p,m,v,**options):
        if g.cap==100:
            entered.set()
            assert release.wait(3.)
        return original(g,p,m,v,**options)
    planner = UnifiedRoutePlanner(published.append,clock=lambda:10.2)
    scope = dict(session_id='gate',epoch=SCOPE,pose=START)
    with patch('attue.unified_routes._solve',delayed):
        planner.start()
        try:
            planner.submit(goal(),frame(),**scope)
            assert entered.wait(3.)
            planner.submit(replace(goal(at=10.2,xy=(0.,0.)),cap=102),None,**scope)
            release.set()
            wait_for(lambda:len(published))
            assert [r.source_cap for r in published]==[102]
            assert not published[-1].segments
        finally:
            release.set()
            planner.close()


def test_new_map_fences_older_unacknowledged_path_even_if_latest_route_is_clear():
    from attue.planner import Segment
    published = []
    planner = UnifiedRoutePlanner(published.append,clock=lambda:10.3)
    scope = dict(session_id='gate',epoch=SCOPE,pose=START)
    def preferred(g,p,m,v,**options):
        # The alternative has a checked departure after turning away from the
        # person; the obstacle on the first route leaves this bypass clear.
        return ((Segment(3.,0.),) if g.cap==100 else (Segment(0.,math.pi/2), Segment(.5,0.)),
                'test_route',None)
    with patch('attue.unified_routes._solve',preferred):
        planner.start()
        try:
            planner.submit(goal(),frame(),**scope)
            wait_for(lambda:len(published)>0)
            first=published[-1]
            planner.executing(first.revision)
            next_target=replace(goal(at=10.2),cap=102)
            planner.submit(next_target,None,**scope)
            wait_for(lambda:len(published)>1)
            assert published[-1].restriction_revision==first.restriction_revision
            planner.submit(next_target,frame(at=10.3,wall=True),**scope)
            wait_for(lambda:published[-1].restriction_revision>first.revision)
            assert published[-1].segments[0].distance==0.
        finally:
            planner.close()


def test_short_loss_rotation_and_long_loss_reachable_observation():
    base = frame(fill=-1)
    # Free alley visible ahead, with unknown around its far edge.
    base.cells[36:65,12:71]=0
    g = _MapHistory(.1).update(base,SCOPE,1)
    short = replace(goal(kind='search'),heading=-.5)
    legs, reason, _ = _solve(short,START,g,())
    assert len(legs)==1 and legs[0].distance==0 and legs[0].angle<0 and reason=='search_heading'
    hold, reached, _ = _solve(short,Pose(START.x,START.y,short.heading),g,())
    assert hold==() and reached=='search_heading_reached'
    legs, reason, xy = _solve(goal(kind='explore'),START,g,())
    assert reason=='observation_position' and xy is not None
    assert _clear_prefix(g,START,legs)[1]
    p=START
    for leg in legs:
        p=leg.advance(p)
    assert math.dist((p.x,p.y),xy)<.13


def test_window_copy_preserves_source_evidence_age_pose_and_ring_wrap():
    from attue.history_map import HistoryMap
    history = HistoryMap(.1,1.,5.)
    source = frame(wall=True)
    for stamp,pp in ((10.,(0.,0.,.3)), (10.4,(.75,-.21,.38)),(11.5,(1.3,.5,.6))):
        history.update(stamp,pp,source.cells,source.origin,SCOPE)
        for now in (stamp,stamp+2.):
            cells, origin = history.world_window(now)
            old = history.view(now,(0.,0.,0.),cells.shape,origin)
            assert np.array_equal(cells,old)
            cells.fill(1)
            assert not np.all(history.world_window(now)[0]==1)


def test_burst_obstacle_then_depth_hole_preserves_earlier_measurement():
    gate, release = threading.Event(), threading.Event()
    original = _MapHistory.update
    def delayed(history, f, epoch, revision):
        if f.stamp==10.:
            gate.set()
            assert release.wait(3.)
        return original(history,f,epoch,revision)

    published = []
    planner = UnifiedRoutePlanner(published.append, clock=lambda: 10.3)
    kwargs = dict(session_id='s',epoch=SCOPE,pose=START)
    with patch('attue.unified_routes._MapHistory.update',delayed):
        planner.start()
        try:
            planner.submit(goal(),frame(),**kwargs)
            assert gate.wait(2.)
            planner.submit(goal(),frame(at=10.1, wall=True),**kwargs)
            assert not planner.submit_map(frame(at=10.2, fill=-1), epoch=SCOPE)
            release.set()
            wait_for(lambda:any(r.map_revision==2 and r.reason=='obstacle_detour' for r in published))
            assert all(r.reason in ('measured_route_limit','obstacle_detour')
                       for r in published if r.map_revision>=2)
        finally:
            release.set()
            planner.close()


def test_missing_source_cannot_bootstrap_or_refresh_either_camera_input():
    planner = UnifiedRoutePlanner(clock=lambda: 10.)
    try:
        # A derived start strip can contain clear cells even when the actual capture has no usable returns.
        derived = replace(frame(), source_depth_valid=False)
        assert not planner.submit_map(derived, epoch=SCOPE)
        planner.submit_near_map(derived, epoch=SCOPE)
        assert planner._raw_frame is None and planner._near_map is None and not planner._maps
        assert planner.latest() is None
        far = replace(frame(fill=-1), source_depth_valid=True)
        planner.submit_near_map(far, epoch=SCOPE)
        assert planner.submit_map(far, epoch=SCOPE)
        assert planner._near_map is far and planner._raw_frame is far
        assert not planner.submit_map(replace(derived,stamp=10.01), epoch=SCOPE)
        planner.submit_near_map(replace(derived,stamp=10.01), epoch=SCOPE)
        assert planner._near_map is far and planner._raw_frame is far
    finally:
        planner.close()


def test_saturated_depth_producer_does_not_delay_target_update_or_solve():
    entered, release, submitted = threading.Event(), threading.Event(), threading.Event()
    waiting = threading.Event()
    original = _MapHistory.update
    seen_maps = []

    def stalled(history, f, epoch, revision):
        seen_maps.append(f.cap)
        if f.cap == 102:
            entered.set()
            assert release.wait(4.)
        return original(history,f,epoch,revision)

    def trace(event, **fields):
        if event == 'attue_route_map' and fields['phase'] == 'waiting' and fields['cap'] == 108:
            waiting.set()

    published = []
    planner = UnifiedRoutePlanner(published.append, clock=lambda: 10.7, trace=trace)
    scope = dict(session_id='g',epoch=SCOPE,pose=START)

    def depth_worker():
        if planner.submit_map(frame(at=10.8), epoch=SCOPE):
            submitted.set()

    sender = threading.Thread(target=depth_worker)
    with patch('attue.unified_routes._MapHistory.update',stalled):
        planner.start()
        try:
            assert planner.submit_map(frame(),epoch=SCOPE)  # depth can arrive first
            planner.submit(goal(),None,**scope)
            wait_for(lambda:bool(published))
            assert planner.submit_map(frame(at=10.2),epoch=SCOPE)
            assert entered.wait(2.)
            assert planner.submit_map(frame(at=10.3), epoch=SCOPE)
            sender.start()
            assert waiting.wait(2.)
            assert not submitted.is_set()
            planner.submit(replace(goal(at=10.7,xy=(2.,.5)),cap=107),None,**scope)
            wait_for(lambda:published[-1].source_cap==107)
            assert published[-1].segments and published[-1].map_revision==1
            assert not submitted.is_set()
            release.set()
            sender.join(2.)
            assert submitted.is_set()
            wait_for(lambda: seen_maps == [100, 102, 103, 108])
        finally:
            release.set()
            planner.close()
            if sender.ident is not None:
                sender.join(2.)


def test_first_route_can_use_new_depth_while_replacement_solve_is_waiting():
    first_started, first_release = threading.Event(), threading.Event()
    second_started, second_release = threading.Event(), threading.Event()
    published = []
    clock = [10.]

    def delayed(g, pose, geometry, visited, **options):
        started, release = ((first_started, first_release) if geometry.revision == 1
                            else (second_started, second_release))
        started.set()
        assert release.wait(3.)
        return _solve(g, pose, geometry, visited, **options)

    planner = UnifiedRoutePlanner(published.append, clock=lambda: clock[0])
    with patch('attue.unified_routes._solve', delayed):
        planner.start()
        try:
            assert planner.submit_map(frame(at=8.6), epoch=SCOPE)
            planner.submit(goal(), None, session_id='s', epoch=SCOPE, pose=START)
            assert first_started.wait(2.)
            clock[0] = 10.2
            assert planner.submit_map(frame(at=10.2), epoch=SCOPE)
            wait_for(lambda: planner._seen_map == 2)
            first_release.set()
            assert second_started.wait(2.)  # The old solve has completed, the new one cannot publish.
            wait_for(lambda: bool(published))
            first = published[0]
            assert first.map_revision == 2 and first.segments
            assert first.valid_until == goal().valid_until
        finally:
            first_release.set()
            second_release.set()
            planner.close()


def test_first_route_rechecks_obstacle_arriving_mid_validation():
    solve_started, solve_release = threading.Event(), threading.Event()
    check_started, check_release = threading.Event(), threading.Event()
    observed = []

    def delayed_solve(g, pose, geometry, visited, **options):
        if geometry.revision == 1:
            solve_started.set()
            assert solve_release.wait(3.)
        return _solve(g, pose, geometry, visited, **options)

    def delayed_check(geometry, pose, legs):
        if threading.current_thread().name == 'attue-route-publication' and geometry.revision == 2:
            check_started.set()
            assert check_release.wait(3.)
        return _clear_prefix(geometry, pose, legs)

    planner = UnifiedRoutePlanner(observed.append, clock=lambda: 10.3)
    with patch('attue.unified_routes._solve', delayed_solve), \
            patch('attue.unified_routes._clear_prefix', delayed_check):
        planner.start()
        try:
            planner.submit(goal(), frame(), session_id='s', epoch=SCOPE, pose=START)
            assert solve_started.wait(2.)
            assert planner.submit_map(frame(at=10.1), epoch=SCOPE)
            wait_for(lambda: planner._seen_map == 2)
            solve_release.set()
            assert check_started.wait(2.)
            wall = frame(at=10.2, wall=True)
            assert planner.submit_map(wall, epoch=SCOPE)
            wait_for(lambda: planner._map_revision == 3)
            check_release.set()
            wait_for(lambda: bool(observed))
            first = observed[0]
            assert first.map_revision == 3
            assert first.reason in ('measured_route_limit', 'obstacle_detour')
            measured = _MapHistory(wall.resolution).update(wall, SCOPE, 3)
            assert _clear_prefix(measured, first.start, first.segments)[1]
        finally:
            solve_release.set()
            check_release.set()
            planner.close()


def test_new_depth_cannot_renew_an_expired_target():
    started, release = threading.Event(), threading.Event()
    published, traced = [], []
    clock = [10.]

    def delayed(g, pose, geometry, visited, **options):
        started.set()
        assert release.wait(3.)
        return _solve(g, pose, geometry, visited, **options)

    planner = UnifiedRoutePlanner(published.append, clock=lambda: clock[0],
                                  trace=lambda event, **fields: traced.append((event, fields)))
    with patch('attue.unified_routes._solve', delayed):
        planner.start()
        try:
            planner.submit(goal(at=9.), frame(), session_id='s', epoch=SCOPE, pose=START)
            assert started.wait(2.)
            clock[0] = 10.21
            assert planner.submit_map(frame(at=10.21), epoch=SCOPE)
            wait_for(lambda: planner._seen_map == 2)
            release.set()
            wait_for(lambda: any(event == 'attue_route_plan' and fields['phase'] == 'discarded'
                                 and fields.get('reason') == 'target_expired' for event, fields in traced))
            assert not published
        finally:
            release.set()
            planner.close()


def test_short_candidate_and_measured_restriction_share_one_global_publisher():
    from attue.unified_continuation import RouteProgress

    published = []
    arrivals = []
    gate = threading.Event()
    release = threading.Event()
    actual = _solve

    def solve(g, pose, geometry, visited, **options):
        arrivals.append(options["local_candidate"])
        if g.cap == 102:
            gate.set()
            assert release.wait(3.)
        return actual(g, pose, geometry, visited, **options)

    def record(route):
        published.append((threading.current_thread().name, route))

    clock = [10.]
    planner = UnifiedRoutePlanner(record, clock=lambda: clock[0])
    scope = dict(session_id='run', epoch=SCOPE, pose=START)
    stopped = RouteProgress(None, START, 0, 0., 9.99, 0., 0., 0., 60., scope=('run', SCOPE))
    with patch('attue.unified_routes._solve', solve):
        planner.start()
        try:
            planner.submit(goal(), None, **scope)
            planner.set_motion(stopped)
            planner.submit_near_map(frame(at=9.95), epoch=SCOPE)
            wait_for(lambda: planner._local_candidate is not None)
            assert not published
            planner.submit_map(frame(), epoch=SCOPE)
            wait_for(lambda: bool(published))
            a = planner.latest()
            assert arrivals[0] is not None
            assert a.segments[0].distance == pytest.approx(3.)

            clock[0] = 10.1
            planner.submit(replace(goal(at=10.1), cap=102), None, **scope)
            assert gate.wait(2.)
            planner.set_motion(replace(stopped, route=a, feedback_at=10.09, velocity=.12, peak_rpm=12.))
            blocked = frame(at=10.09)
            blocked.cells[50, 31] = 1
            planner.submit_near_map(blocked, epoch=SCOPE)
            wait_for(lambda: planner.latest().restriction_revision > a.revision)
            assert not release.is_set()
            assert planner.latest().reason == "near_route_obstructed"
            planner.withdraw('run', SCOPE, START, 'pause')
            assert planner.latest().reason == "pause"
            assert {worker for worker, _ in published} == {'attue-route-publication'}
        finally:
            release.set()
            planner.close()


def test_slow_or_unjoinable_global_answer_keeps_the_actual_executable_remainder():
    from attue.planner import Segment
    from attue.unified_continuation import RouteProgress

    entered, release = threading.Event(), threading.Event()
    events = []
    published = []
    clock = [10.]
    planner = UnifiedRoutePlanner(published.append, clock=lambda: clock[0],
                                  trace=lambda _, **row: events.append(row))
    kw = dict(session_id='run', epoch=SCOPE, pose=START)

    def solve(g, pose, geometry, visited, **options):
        if g.cap == 101:
            return (), "exploration_observations_exhausted", None
        if g.cap == 102 and pose == START:
            entered.set()
            assert release.wait(3.)
            return (Segment(0., .8),), "search_heading", None
        return _solve(g, pose, geometry, visited, **options)

    with patch('attue.unified_routes._solve', solve):
        planner.start()
        try:
            planner.submit(goal(), frame(), **kw)
            wait_for(lambda: bool(published))
            a = published[0]
            clock[0] = 10.1
            planner.submit(replace(goal(at=10.1), cap=101), None, **kw)
            wait_for(lambda: any(row.get("reason") == "kept_current_route" for row in events))
            assert planner.latest() is a
            clock[0] = 10.2
            planner.submit(replace(goal(at=10.2), cap=102), None, **kw)
            assert entered.wait(2.)
            current = Pose(.40, 0., 0.)
            planner.set_motion(RouteProgress(a, current, 0, .40/3, 10.19, .10, 0., 8., 60.))
            assert planner.latest() is a
            release.set()
            wait_for(lambda: len(published) > 1)
            assert any(row.get("reason") == "route_join_unavailable" for row in events)
            assert all(r.reason != "search_heading" for r in published)
            assert published[-1].start == current
            assert published[-1].restriction_revision == a.restriction_revision
        finally:
            release.set()
            planner.close()


def test_full_capture_can_sustain_only_its_reviewed_executable_path_before_fusion():
    from attue.unified_continuation import RouteProgress
    from attue.unified_local import review_committed_view

    entered, checked = threading.Event(), threading.Event()
    allow_review, allow_fusion, allow_solve = (threading.Event() for _ in range(3))
    clock = [10.]
    planner = UnifiedRoutePlanner(clock=lambda: clock[0])
    original = _MapHistory.update
    kw = dict(session_id='run', epoch=SCOPE, pose=START)

    def build(history, source, *args):
        if source.stamp == 10.45:
            assert allow_fusion.wait(3.)
        return original(history, source, *args)

    def slow_solve(g, *args, **options):
        if g.cap == 101:
            assert allow_solve.wait(3.)
        return _solve(g, *args, **options)

    def review(route, pose, progress, source, now, **limits):
        if source.stamp == 10.45:
            entered.set()
            assert allow_review.wait(3.)
            outcome = review_committed_view(route, pose, progress, source, now, **limits)
            checked.set()
            return outcome
        return review_committed_view(route, pose, progress, source, now, **limits)

    with patch('attue.unified_routes._MapHistory.update', build), \
            patch('attue.unified_routes.review_committed_view', review), \
            patch('attue.unified_routes._solve', slow_solve):
        planner.start()
        try:
            planner.submit(goal(at=9.55), frame(at=9.10), **kw)
            wait_for(lambda: planner.latest() is not None)
            a = planner.latest()
            assert a.valid_until == pytest.approx(10.60)
            clock[0] = 10.5
            planner.submit(replace(goal(at=10.48), cap=101), None, **kw)
            planner.set_motion(RouteProgress(a, START, 0, 0., 10.49, .05, 0., 5., 60.))
            planner.submit_map(frame(at=10.45), epoch=SCOPE)
            assert entered.wait(2.)
            assert planner.execution_deadline(a) == a.valid_until
            allow_review.set()
            assert checked.wait(2.)
            wait_for(lambda: planner.execution_deadline(a) > 11.60)
            assert planner.latest() is a and planner._geometry.revision == 1
            # The prior authorization cannot restart if observations resume too late.
            clock[0] = 12.
            planner.submit(replace(goal(at=12.), cap=102), None, **kw)
            with planner._cv:
                planner._refresh_evidence(a, environment_until=13.5)
            assert planner.execution_deadline(a) < clock[0]
        finally:
            allow_review.set()
            allow_fusion.set()
            allow_solve.set()
            planner.close()


@pytest.mark.parametrize('ack_rpm,can_resume', [(0., True), (3., False)])
def test_expired_route_requires_new_global_revision_after_stopped_sweep(ack_rpm, can_resume):
    from attue.unified_continuation import RouteProgress

    clock, traces = [10.], []
    hold_solver = threading.Event()
    hold_fusion = threading.Event()
    planner = UnifiedRoutePlanner(clock=lambda: clock[0], trace=lambda _, **fields: traces.append(fields))
    kw = dict(session_id='run', epoch=SCOPE, pose=START)
    original = _MapHistory.update

    def slow_solve(g, *args, **options):
        if g.cap == 101:
            assert hold_solver.wait(3.)
        return _solve(g, *args, **options)

    def build(history, source, *args):
        if source.stamp == 10.7:
            assert hold_fusion.wait(3.)
        return original(history, source, *args)

    with patch('attue.unified_routes._solve', slow_solve), patch('attue.unified_routes._MapHistory.update', build):
        planner.start()
        try:
            planner.submit(goal(), frame(at=9.1), **kw)
            wait_for(lambda: planner.latest() is not None)
            a = planner.latest()
            clock[0] = 10.72
            assert planner.execution_deadline(a) < clock[0]
            current = Pose(.23, 0., 0.)
            planner.submit(replace(goal(at=10.65), cap=101), None, **{**kw, 'pose': current})
            planner.set_motion(RouteProgress(None, current, 0, 0., 10.71, 0., 0., 0., 60.,
                                             (0., 0., ack_rpm), ('run', SCOPE)))
            planner.submit_map(frame(at=10.7), epoch=SCOPE)
            wait_for(lambda: any(r.get('phase') == 'global_remainder_review' for r in traces))
            b = planner.latest()
            assert planner.execution_deadline(a) < clock[0]
            if can_resume:
                assert b.revision > a.revision and b.reason == 'revalidated_global_remainder'
                assert any(r.get('published') and r.get('source') == 'full' for r in traces)
                assert b.source_cap == 101 and b.start.x == pytest.approx(current.x)
                assert b.segments[0].distance + current.x == pytest.approx(a.segments[0].distance)
                assert b.valid_until == pytest.approx(11.85)
            else:
                assert b is a
                assert any(r.get('reason') == 'wheels_not_confirmed_stopped' for r in traces)
        finally:
            hold_solver.set()
            hold_fusion.set()
            planner.close()


@pytest.mark.parametrize("case", ["free", "distant_wall", "at_nose", "holes", "stale",
                                  "different_target", "rolling", "ack_moving", "newer_contact", "newer_clear",
                                  "goal_window_improves", "stop_reconfirmed"])
def test_stopped_remainder_can_use_latest_camera_grid_while_history_is_busy(case):
    from attue.planner import Segment
    from attue.unified_continuation import NEAR_DEPTH_MAX_AGE_S, RouteProgress
    from attue.unified_local import review_committed_view

    clock, traces = [10.], []
    release, first_review, newer_ready = (threading.Event() for _ in range(3))
    hold_started = threading.Event()
    planner = UnifiedRoutePlanner(clock=lambda: clock[0], trace=lambda _, **fields: traces.append(fields))
    initial_build = _MapHistory.update
    current = Pose(.23, 0., 0.)
    kw = dict(session_id='run', epoch=SCOPE, pose=START)

    def build(history, source, *args):
        if source.cap == 90:
            hold_started.set()
            assert release.wait(3.)
        return initial_build(history, source, *args)

    def review(route, pose, progress, source, now, **options):
        result = review_committed_view(route, pose, progress, source, now, **options)
        if case in ("newer_contact", "newer_clear", "stop_reconfirmed") and source.cap == 107 and result[0] == "clear":
            first_review.set()
            assert newer_ready.wait(3.)
        return result

    # Exercise old-route recovery even when a new independent first edge is available.
    offer_first = planner._offer_first_leg if case == 'different_target' else lambda _: None
    with patch.object(planner, '_offer_first_leg', offer_first), patch(
            'attue.unified_routes._MapHistory.update', build), patch('attue.unified_routes.review_committed_view', review):
        planner.start()
        try:
            planner.submit(goal(), frame(at=8.9), **kw)
            wait_for(lambda: planner.latest() is not None)
            a = planner.latest()
            planner.submit_map(frame(at=9.), epoch=SCOPE)
            assert hold_started.wait(2.)
            # Both accepted full images are now stale. Seeing the person again
            # cannot renew A in the absence of a current depth capture.
            clock[0] = 10.72
            target = replace(goal(at=10.65), cap=101)
            if case == "different_target":
                target = replace(target, identity=(2,2,3))
            if case == "goal_window_improves":
                target = replace(target, valid_until=10.8)
            planner.submit(target, None, **{**kw, 'pose': current})
            stopped = RouteProgress(None, current, 0, 0., 10.71, 0., 0., 0., 60.,
                                    (0., 0., 0.), ('run', SCOPE))
            if case == "rolling":
                stopped = replace(stopped, velocity=.04, peak_rpm=3.)
            if case == "ack_moving":
                stopped = replace(stopped, acknowledged_motion=(.04, 0., 3.))
            planner.set_motion(stopped)
            wait_for(lambda: any(r.get('reason') == 'map_expired' and r.get('cap') == 101 for r in traces))
            assert planner.latest() is a and planner.execution_deadline(a) < clock[0]
            depth = replace(frame(at=9.8 if case == "stale" else 10.7,
                                  fill=-1 if case == "holes" else 0), cap=107)
            if case == "distant_wall":
                depth.cells[50, 46] = 1
            if case == "at_nose":
                depth.cells[50, 33] = 1
            planner.submit_near_map(depth, epoch=SCOPE)
            if case == "goal_window_improves":
                wait_for(lambda: any(r.get('cap') == 107 and r.get('phase') == 'near_check_timing' for r in traces))
                assert planner.latest() is a
                planner.submit(replace(goal(at=10.7), cap=102), None, **{**kw, 'pose': current})
            if case == "stop_reconfirmed":
                assert first_review.wait(2.)
                planner.set_motion(replace(stopped, velocity=.04, peak_rpm=3.))
                newer_ready.set()
                wait_for(lambda: any(r.get('reason') == 'wheels_not_confirmed_stopped' for r in traces))
                assert planner.latest() is a
                planner.set_motion(stopped)
            if case in ("newer_contact", "newer_clear"):
                assert first_review.wait(2.)
                newer = replace(frame(at=10.71), cap=108)
                if case == "newer_contact":
                    newer.cells[50, 33] = 1
                planner.submit_near_map(newer, epoch=SCOPE)
                newer_ready.set()
            if case == 'different_target':
                wait_for(lambda: planner.latest().revision > a.revision)
                new = planner.latest()
                assert planner.execution_deadline(a) < clock[0]
                assert new.reason == 'global_first_leg' and new.source_goal.identity == target.identity
                assert new.segments == (Segment(.3, 0.),) and new.start == current
                return
            if case in ('holes', 'stale', 'rolling', 'ack_moving'):
                wait_for(lambda: any(r.get('cap') == 107 and r.get('phase') in ('near_local_waiting','near_check_timing') for r in traces))
                assert planner.latest() is a and planner.execution_deadline(a) < clock[0]
                return
            wait_for(lambda: planner.latest().revision > a.revision)
            b = planner.latest()
            assert planner._geometry.revision == 1 and planner.execution_deadline(a) < clock[0]
            if case in ('at_nose', 'newer_contact'):
                assert b.reason == 'near_route_obstructed' and not b.segments
                assert not any(r.get('reason') == 'revalidated_global_remainder' for r in traces)
            else:
                assert b.start.x == pytest.approx(current.x) and b.start.y == current.y and b.start.yaw == current.yaw
                reviewed_at = 10.7
                if case == "newer_clear":
                    # Either clear capture can finish the stopped review first.
                    # Its own exposure bounds the published geometry.
                    def committed():
                        return next((row for row in traces if row.get("phase") == "global_remainder_review"
                                     and row.get("published") and row.get("route_revision") == a.revision), None)

                    wait_for(committed)
                    review = committed()
                    assert review["cap"] in (107, 108)
                    reviewed_at = {107: depth.stamp, 108: newer.stamp}[review["cap"]]
                    assert review["exposure"] == reviewed_at
                assert b.valid_until == pytest.approx(reviewed_at+NEAR_DEPTH_MAX_AGE_S)
                assert planner._route_evidence[b.revision][0] == b.valid_until
                assert any(r.get('published') and r.get('source') == 'near' for r in traces)
                if case == 'distant_wall':
                    assert b.reason == 'measured_route_limit' and b.restriction_revision == b.revision
                    assert .05 < b.segments[0].distance < 1.5
                else:
                    assert b.reason == 'revalidated_global_remainder'
                    assert b.segments[0].distance == pytest.approx(a.segments[0].distance-current.x)
        finally:
            newer_ready.set()
            release.set()
            planner.close()


@pytest.mark.parametrize("travel,turn", [(0.2, 0.), (0., .2)])
def test_measured_budget_requests_one_new_solve_before_braking(travel, turn):
    from attue.unified_continuation import RouteProgress
    from attue.unified_execution import ExecutionBudget

    entered, release = threading.Event(), threading.Event()
    jobs = []
    clock = [10.]
    planner = UnifiedRoutePlanner(clock=lambda: clock[0])

    def solve(g, pose, geometry, visited, **options):
        jobs.append(pose)
        if len(jobs) == 1:
            clock[0] += .40  # The latest measured dispatch-to-publication delay exceeds the default.
        else:
            entered.set()
            assert release.wait(3.)
        return _solve(g, pose, geometry, visited, **options)

    with patch('attue.unified_routes._solve', solve):
        planner.start()
        try:
            planner.submit(goal(), frame(), session_id="run", epoch=SCOPE, pose=START)
            wait_for(lambda: planner.latest() is not None)
            a = planner.latest()
            budget = ExecutionBudget(travel, turn, 0., 0., .30)
            progress = RouteProgress(a, Pose(.12, 0., 0.), 0, .04, clock[0], .10, 0., 8., 60.,
                                     (.10, 0., 8.), ('run', SCOPE), budget)
            for _ in range(20):
                planner.set_motion(progress)
            assert entered.wait(2.)
            assert planner.latest() is a and jobs == [START, progress.pose]
            assert planner._global_replan == 1
        finally:
            release.set()
            planner.close()


def test_optional_candidate_worker_can_be_blocked_through_a_global_replan():
    from attue.unified_continuation import RouteProgress
    from attue.unified_local import check_current_leg

    entered, release = threading.Event(), threading.Event()
    planner = UnifiedRoutePlanner(clock=lambda: 10.)
    kw = dict(session_id='run', epoch=SCOPE, pose=START)

    def stall_candidate(*args, **options):
        if threading.current_thread().name == 'attue-near-candidate':
            entered.set()
            assert release.wait(3.)
        return check_current_leg(*args, **options)

    with patch('attue.unified_routes.check_current_leg', stall_candidate):
        planner.start()
        try:
            planner.submit(goal(), frame(), **kw)
            wait_for(lambda: planner.latest() is not None)
            a = planner.latest()
            motion = RouteProgress(a, START, 0, 0., 9.99, .05, 0., 4., 60.)
            planner.set_motion(motion)
            planner.submit_near_map(frame(at=9.98), epoch=SCOPE)
            assert entered.wait(2.)
            planner.set_motion(motion, replan=True)
            wait_for(lambda: planner.latest().revision > a.revision)
            assert not release.is_set() and planner.latest().reason == 'follow_station'
        finally:
            release.set()
            planner.close()


@pytest.mark.parametrize('reason', ['pause', 'near_route_obstructed'])
def test_hard_stop_blocks_lock_free_deadline_while_publication_is_in_flight(reason):
    from attue.unified_continuation import RouteProgress

    entered, release = threading.Event(), threading.Event()
    published = []
    planner = UnifiedRoutePlanner(published.append, clock=lambda: 10.)
    kw = dict(session_id='run', epoch=SCOPE, pose=START)
    publish = planner._publish
    sender = None

    def pause_publication(data, legs, start, kind, *args, **kwargs):
        if kind == reason:
            entered.set()
            assert release.wait(3.)
        publish(data, legs, start, kind, *args, **kwargs)

    with patch.object(planner, '_publish', side_effect=pause_publication):
        planner.start()
        try:
            # The measured obstruction follows the clear map used to plan A.
            planner.submit(goal(), frame(at=9.95), **kw)
            wait_for(lambda: planner.latest() is not None)
            a = planner.latest()
            assert planner.execution_deadline(a) > 10.
            if reason == 'pause':
                sender = threading.Thread(target=planner.withdraw, args=('run', SCOPE, START, reason))
                sender.start()
            else:
                planner.set_motion(RouteProgress(a, START, 0, 0., 9.99, .1, 0., 10., 60.))
                observed = frame(at=9.98)
                observed.cells[50, 31] = 1
                planner.submit_near_map(observed, epoch=SCOPE)
            assert entered.wait(2.)
            assert planner.latest() is a
            assert planner.execution_deadline(a) < 10.
            release.set()
            wait_for(lambda: len(published) > 1)
            assert published[1].reason == reason and all(not route.segments for route in published[1:])
            assert planner.execution_deadline(a) < 10.
        finally:
            release.set()
            if sender:
                sender.join(2.)
            planner.close()


def test_near_evidence_for_short_entry_checks_and_limits_the_next_pivot():
    from attue.planner import Segment
    from attue.unified_continuation import RouteProgress, check_continuation

    clock = [10.]
    gate, release = threading.Event(), threading.Event()
    published = []
    planner = UnifiedRoutePlanner(lambda route: published.append((threading.current_thread().name, route)),
                                  clock=lambda: clock[0])
    legs = (Segment(.08, 0.), Segment(0., 1.2))
    scope = dict(session_id="run", epoch=SCOPE, pose=START)

    def solve(g, pose, geometry, visited, **options):
        if g.cap == 101:
            gate.set()
            assert release.wait(3.)
        return legs, "obstacle_detour", None

    with patch('attue.unified_routes._solve', solve):
        planner.start()
        try:
            planner.submit(goal(), frame(at=9.4), **scope)
            wait_for(lambda: bool(published))
            a = planner.latest()
            assert a.valid_until == pytest.approx(10.9)
            clock[0] = 10.8
            planner.submit(replace(goal(at=10.79), cap=101), None, **scope)
            assert gate.wait(2.)
            progress = RouteProgress(a, START, 0, 0., 10.79, .01, 0., 1., 60.)
            planner.set_motion(progress)
            fresh = frame(at=10.75)
            fresh.cells[58, 29] = 1  # Clear of 8 cm straight travel, inside the front corner's later pivot.
            assert check_continuation(progress, a, 0, 0., fresh, None, clock[0])[1] == "verified"
            planner.submit_near_map(fresh, epoch=SCOPE)
            wait_for(lambda: planner.latest().restriction_revision > a.revision)
            name, clipped = published[-1]
            assert name == "attue-route-publication" and not release.is_set()
            assert clipped.reason == "measured_route_limit" and clipped.segments[0] == legs[0]
            assert len(clipped.segments) == 2 and 0. < clipped.segments[1].angle < legs[1].angle
            assert clipped.valid_until == a.valid_until
            assert planner.execution_deadline(a) < clock[0]
        finally:
            release.set()
            planner.close()
