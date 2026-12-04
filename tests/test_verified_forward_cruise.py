"""Real planner, wheel model and both dispatch guards with a simulated wire and floor."""
from dataclasses import replace
import math
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import numpy as np

from attue.live_board import LEGACY, navigation_settings
from attue.planner import Pose, Segment
from attue.unified_execution import forward_cruise_route
from attue.unified_motor import UnifiedExecutor
from attue.unified_routes import _MapHistory, _solve, UnifiedRoutePlanner
from test_unified_pipeline import Intent
from test_unified_routes import START, SCOPE, frame, goal, wait_for


class CruiseBench:
    def __init__(self, *, length=3., limit=300, cap=None, forward_follow_accel_scale=1., speed=100):
        self.now = 10.
        self.pose = START
        self.g = goal(self.now, (length, 0.))
        self.raster = frame(self.now)
        self.planner = UnifiedRoutePlanner(clock=lambda: self.now)
        self.planner.submit(self.g, None, session_id='run', epoch=SCOPE, pose=self.pose)
        self.planner._geometry = _MapHistory(.1).update(self.raster, SCOPE, 1)
        legs, reason, _ = _solve(self.g, START, self.planner._geometry, ())
        with self.planner._cv:
            self.planner._publish(self.planner._input, legs, START, reason, self.g.valid_until, 1,
                                  speed_limit=cap, environment_until=self.raster.stamp+1.5)
        self.route = self.planner.latest()
        self.planner.submit_near_map(self.raster, epoch=SCOPE)
        with patch.object(sys, 'path', [str(LEGACY), *sys.path]):
            from continuous_follow.navigation_runtime import WheelModel
        self.model = WheelModel(.816814, .5225, .5424, limit)
        self.sides = []
        self.after_right = None
        state = SimpleNamespace(world=SimpleNamespace(epoch=SCOPE, pose_at=lambda t: (
            self.pose.x, self.pose.y, self.pose.yaw)), routes=self.planner, motion_scope=lambda t: ('run',SCOPE,None))
        cfg = SimpleNamespace(max_rpm=limit, acceleration_rpm_s=100, deceleration_rpm_s=60)
        self.ctl = UnifiedExecutor(SimpleNamespace(write=self.write), self.model, cfg, state,
                                   SimpleNamespace(emit=lambda *args, **kw: None), threading.Event(), Intent, None,
                                   forward_cruise_rpm=speed,
                                   forward_follow_accel_scale=forward_follow_accel_scale,
                                   clock=lambda: self.now)

    def write(self, intent):
        if not intent.stop:
            self.ctl.guard(intent, pair_start=True)
            self.sides.append(('right', intent.right_rpm))
            if self.after_right:
                self.after_right()
            self.ctl.guard(intent)
            self.sides.append(('left', intent.left_rpm))
        return dict(acknowledged=True, dispatched=True, kind='stop' if intent.stop else 'speed')

    def tick(self, *, depth=True, goal_update=True):
        wheels = self.ctl.last_pair or (0, 0)
        speed, yaw = self.model.motion(*wheels)
        self.pose = Segment(speed*.055, yaw*.055).advance(self.pose)
        self.now += .055
        self.ctl.history.append((self.now, *wheels, True))
        prog = self.ctl._route_progress(self.pose, self.now, wheels, ('run', SCOPE), self.now)
        self.planner.set_motion(prog)
        if goal_update:
            self.g = replace(self.g, cap=self.g.cap+1, evidence_at=self.now, seen_at=self.now, valid_until=self.now+1.2)
            self.planner.submit(self.g, None, session_id='run', epoch=SCOPE, pose=self.pose)
        if depth:
            self.raster = replace(frame(self.now), pose=(self.pose.x, self.pose.y, self.pose.yaw))
            self.planner.submit_near_map(self.raster, epoch=SCOPE)
        self.ctl.tick(reserve_feedback=True)


@pytest.mark.parametrize('accel_scale', [1., navigation_settings('unified')['forward_follow_accel_scale']])
def test_full_measured_straight_sends_100_through_both_wheel_guards(accel_scale):
    b = CruiseBench(forward_follow_accel_scale=accel_scale)
    reviews = []
    b.planner.trace = lambda _, **event: reviews.append(event) if event.get('phase') == 'straight_cruise_review' else None
    worker = threading.Thread(target=b.planner._near_loop)
    worker.start()
    try:
        for i in range(23):
            b.tick(depth=i % 2 == 0)
            if i % 2 == 0 and i > 0:
                wait_for(lambda: b.planner._straight_review is not None and b.planner._straight_review.frame is b.raster)
        assert ('left', 100) in b.sides and ('right', 100) in b.sides
        pairs = [speed for side, speed in b.sides if side == 'left']
        assert max(pairs) == 100
        assert all(new-old <= math.ceil(100 * accel_scale * .055) for old,new in zip(pairs,pairs[1:]))
        assert any(r['reason'] == 'reviewed' and r['route_revision'] == b.route.revision for r in reviews)
        assert len(reviews) <= 3
    finally:
        b.planner.close()
        worker.join(2)
        assert not worker.is_alive()


def prime(b):
    # Acquire a paired ACK; no high-speed proof exists for the initial wheel command.
    b.tick()
    b.tick()
    p = b.planner
    proof = p._review_straight_cruise(b.route,b.raster,None,p._geometry,p._motion,b.g,b.now)
    p._straight_review = proof
    return proof


@pytest.mark.parametrize('speed_cap', [None, 18])
def test_default_forward_ramp_builds_from_ack_and_respects_speed_cap(speed_cap):
    normal = CruiseBench(cap=speed_cap)
    tuned = CruiseBench(cap=speed_cap, forward_follow_accel_scale=navigation_settings('unified')['forward_follow_accel_scale'])
    sent = []
    for bench in (normal, tuned):
        acknowledged = []
        for _ in range(5):
            bench.tick(depth=False)
            acknowledged.append(bench.ctl.last_pair)
        sent.append(acknowledged)
    base, faster = sent
    assert base[0] == faster[0] == (5, 5)
    if speed_cap is None:
        assert faster.index((24, 24)) + 1 == base.index((24, 24))
        assert all(max(pair) <= 24 for pair in faster)  # no higher-speed clearance here
    else:
        assert base == faster and all(max(pair) <= speed_cap for pair in faster)


@pytest.mark.parametrize('kind', ['occupied', 'missing_depth', 'pivot', 'reverse', 'tight_curve',
                                  'unconfirmed', 'goal_expired', 'no_ack', 'limited_route'])
def test_incomplete_clearance_or_unsupported_motion_gets_no_cruise_authority(kind):
    b = CruiseBench(cap=18 if kind=='limited_route' else None)
    b.tick(); b.tick()
    p, r, f, g = b.planner, b.route, b.raster, b.g
    m = p._motion
    if kind=='occupied':
        f.cells[49:52, 44:46] = 1
    if kind=='missing_depth':
        f = replace(f, source_depth_valid=False, measured_cells=np.full_like(f.cells, -1))
    if kind in ('pivot','reverse','tight_curve'):
        arc = {'pivot':Segment(0.,.5),'reverse':Segment(-3.,0.),'tight_curve':Segment(3.,.75)}[kind]
        r = replace(r,segments=(arc,))
    if kind=='goal_expired': g = replace(g,valid_until=b.now)
    if kind=='unconfirmed': g = replace(g,evidence_kind='provisional_range')
    if kind=='no_ack': m = replace(m,acknowledged_motion=(0.,0.,0.))
    assert p._review_straight_cruise(r,f,None,p._geometry,m,g,b.now) is None


@pytest.mark.parametrize('event,allowed', [('clear_frame', True), ('compatible_offer',True),('changed_curve',False),
                                           ('actual_obstacle',False), ('expired_depth',False)])
def test_change_between_left_and_right_writes(event, allowed):
    b = CruiseBench()
    assert prime(b) is not None

    def change():
        if b.ctl._pending_command.right_rpm <= 24:
            return
        if event in ('compatible_offer','changed_curve'):
            angle = 0. if allowed else .4
            with b.planner._cv:
                b.planner._publish(b.planner._input,(Segment(3.2,angle),),START,'follow_station',b.g.valid_until,1)
        if event in ('clear_frame', 'actual_obstacle'):
            b.planner.submit_near_map(frame(b.now+.001,wall=not allowed), epoch=SCOPE)
        if event == 'expired_depth':
            b.now = b.raster.stamp+.751
            b.ctl.history.append((b.now,25.,25.,True))
            b.planner._motion=replace(b.planner._motion,feedback_at=b.now)

    b.after_right = change
    if allowed:
        for i in range(5):
            b.tick(depth=False)
            if b.sides[-1][1]>24: break
        assert b.sides[-2][0]=='right' and b.sides[-1][0]=='left' and b.sides[-1][1]>24
    else:
        with pytest.raises(Exception, match='new_action_revoked_pair|execution_changed_or_transaction_expired'):
            for i in range(5):
                b.tick(depth=False)
        assert b.sides[-1][0]=='right' and b.sides[-1][1]>24


@pytest.mark.parametrize('length,limit', [(.3, 300), (3., 44)])
def test_endpoint_and_configured_max_still_limit_speed(length,limit):
    b = CruiseBench(length=length,limit=limit)
    for i in range(22):
        b.tick()
        p=b.planner
        if p._motion is not None and p._motion.route:
            p._straight_review=p._review_straight_cruise(b.route,b.raster,None,p._geometry,p._motion,b.g,b.now)
    speeds=[s for _,s in b.sides]
    # 100 RPM needs ~1.49 m with the board wheel size, 60 RPM/s braking and 0.26 s reaction.
    if length == .3:
        assert max(speeds) <= min(limit,40)
    else:
        assert max(speeds) == limit

@pytest.mark.parametrize('obstacle_source', [None, 'fused_history', 'retained_static', 'retained_person', 'new_raw'])
def test_newly_entered_unknown_cells_preserve_measured_obstacle_checks(obstacle_source):
    b = CruiseBench()
    b.tick(); b.tick()
    p = b.planner
    current = replace(frame(b.now-.02, fill=-1), source_depth_valid=True)
    hit = frame(b.now-.05, fill=-1)
    hit.cells[49:51, 46:48] = 1
    geometry, views, raw = p._geometry, (), None
    if obstacle_source == 'fused_history':
        history = _MapHistory(.1)
        history.update(hit, SCOPE, 1)
        geometry = history.update(current, SCOPE, 2)
    elif obstacle_source in ('retained_static', 'retained_person'):
        if obstacle_source == 'retained_person':
            hit = replace(hit, dynamic=(hit.cells == 1).astype(np.uint8))
        views = ((hit, b.now+.1),)
    elif obstacle_source == 'new_raw':
        raw = replace(hit, stamp=b.now-.01)
    proof = p._review_straight_cruise(b.route,current,raw,geometry,p._motion,b.g,b.now,views)
    assert (proof is not None) == (obstacle_source is None)
    assert np.all(current.cells == -1)


def test_collinear_extension_keeps_pair_only_inside_original_stopping_envelope():
    b = CruiseBench()
    assert prime(b)
    for _ in range(5):
        b.tick(depth=False)
    initial = b.ctl.last_pair
    assert min(initial) > 24
    with b.planner._cv:
        b.planner._publish(b.planner._input, (Segment(4.,0.),), START, 'follow_station',b.g.valid_until,1)
    extended = b.planner.latest()
    b.tick(depth=False)
    assert b.ctl._acknowledged_route is extended
    assert min(b.ctl.last_pair) >= min(initial)
    deadline = b.ctl.follower.cruise_until(extended,b.now,b.pose,extended,b.ctl.last_pair,b.ctl.last_pair)
    assert b.now < deadline <= b.route.valid_until
    # Neither the extra metre nor a later expiry on B backs an inherited fast pair.
    assert b.ctl.follower.cruise_until(extended,b.now,Pose(2.8,0.,0.),extended,
                                       b.ctl.last_pair,b.ctl.last_pair) == -float('inf')


def test_short_collinear_extension_prices_the_pair_to_be_sent_and_actual_speed():
    b = CruiseBench(length=1.)
    assert prime(b)
    for _ in range(5):
        b.tick(depth=False)
    before = b.ctl.last_pair
    assert before == (29, 29)
    with b.planner._cv:
        b.planner._publish(b.planner._input, (Segment(1.2, 0.),), START,
                           'follow_station', b.g.valid_until, 1)
    extended = b.planner.latest()
    b.tick(depth=False)
    assert b.ctl._acknowledged_route is extended
    assert b.sides[-2:] == [('right', 34), ('left', 34)]
    # The extension cannot lend its extra length to brake a faster measured
    # or previously acknowledged pair, even when the next request is only 34.
    for measured, ack in [((100, 100), before), (before, (100, 100))]:
        assert b.ctl.follower.cruise_until(extended, b.now, b.pose, extended,
                                           measured, ack, requested_peak=34) == -float('inf')


@pytest.mark.parametrize('accel_scale', [1., navigation_settings('unified')['forward_follow_accel_scale']])
def test_unwritten_acceleration_does_not_accumulate_above_last_pair(accel_scale):
    b = CruiseBench(forward_follow_accel_scale=accel_scale)
    assert prime(b)
    for _ in range(5): b.tick(depth=False)
    last = b.ctl.last_pair
    assert min(last)>24
    b.raster = frame(b.now)
    b.planner.submit_near_map(b.raster,epoch=SCOPE)
    b.planner._straight_review = b.planner._review_straight_cruise(
        b.route,b.raster,None,b.planner._geometry,b.planner._motion,b.g,b.now)
    b.ctl.speed_pair_not_before=b.now+.18
    for _ in range(3): b.tick(depth=False)
    assert b.ctl.last_pair == last
    b.tick(depth=False)
    assert 0 < b.ctl.last_pair[0]-last[0] <= math.ceil(100 * accel_scale * .055)


def test_optional_review_selects_the_pair_confirmed_during_normal_near_check():
    b = CruiseBench()
    b.tick()
    b.tick()
    p = b.planner
    old = p._motion.route
    events = []
    replacement = []
    finished = threading.Event()

    def record(_, **event):
        if event['phase'] == 'near_check_timing' and not replacement:
            assert event['wheel_route_revision'] == old.revision
            # Like CAP2251, the ordinary depth sweep began on A. B is a
            # slightly different arc and becomes the actual paired route
            # before optional work starts; the target also has a new sample.
            with p._cv:
                p._publish(p._input, (Segment(3., .055),), START, 'follow_station', b.g.valid_until, 1)
            replacement.append(p.latest())
            b.tick(depth=False)
        if event['phase'] == 'straight_cruise_review':
            events.append(event)
            finished.set()

    p.trace = record
    worker = threading.Thread(target=p._near_loop)
    worker.start()
    try:
        assert finished.wait(2)
        latest, = replacement
        assert latest is b.ctl._acknowledged_route is p._motion.route
        assert events[0]['route_revision'] == latest.revision
        assert events[0]['target_cap'] == b.g.cap
        assert events[0]['reason'] == 'reviewed'
        assert p._straight_review.route is latest
    finally:
        p.close()
        worker.join(2)


@pytest.mark.parametrize('interruption', ['unconfirmed_offer', 'new_depth_obstacle', 'depth_expires',
                                           'withdrawn', 'close', 'epoch'])
def test_optional_review_discards_changed_authority_before_committing(interruption):
    b = CruiseBench()
    b.tick()
    b.tick()
    p, f, scope = b.planner, b.raster, ('run', SCOPE)
    assess = p._assess_straight_cruise
    invoked = []

    def change(*args, cancelled):
        proof, reason = assess(*args, cancelled=cancelled)
        assert proof is not None
        if interruption == 'unconfirmed_offer':
            with p._cv:
                p._publish(p._input, (Segment(3., .055),), START, 'follow_station', b.g.valid_until, 1)
            assert p._motion.route is b.route and p.latest() is not b.route
        elif interruption == 'new_depth_obstacle':
            p.submit_near_map(frame(b.now+.001, wall=True), epoch=SCOPE)
        elif interruption == 'depth_expires':
            b.now = f.stamp+.751
        elif interruption == 'close':
            p.close()
        elif interruption == 'epoch':
            p.submit_near_map(frame(b.now+.001), epoch=(SCOPE[0], SCOPE[1]+1))
        else:
            p.withdraw(*scope, b.pose, 'paused')
        invoked.append(True)
        assert cancelled() is (interruption != 'new_depth_obstacle')
        return proof, reason

    with patch.object(p, '_assess_straight_cruise', side_effect=change):
        p._review_current_cruise(f, scope)
    assert invoked and p._straight_review is None


def test_unacknowledged_curved_offer_is_never_reviewed_as_the_current_route():
    b = CruiseBench()
    b.tick()
    b.tick()
    p = b.planner
    with p._cv:
        p._publish(p._input, (Segment(3., .055),), START, 'follow_station', b.g.valid_until, 1)
    offered = p.latest()
    p._review_current_cruise(b.raster, ('run', SCOPE))
    assert p._straight_review.route is b.route and p._straight_review.waiting_offer is offered
    assert p._motion.route is b.route and p._executing == b.route.revision
    assert p.straight_cruise_deadline(b.route, b.now, b.pose, b.route, .45) > b.now
    assert p.straight_cruise_deadline(offered, b.now, b.pose, b.route, .45) == -math.inf


@pytest.mark.parametrize('arc', [Segment(1.803, .217), Segment(1.822, .163)])
def test_measured_gentle_forward_curves_can_write_above_ordinary_limit(arc):
    end = arc.advance(START)
    b = CruiseBench(speed=65)
    p = b.planner
    b.g = replace(b.g, station_xy=(end.x, end.y), heading=end.yaw)
    p.submit(b.g, None, session_id='run', epoch=SCOPE, pose=b.pose)
    with p._cv:
        p._publish(p._input, (arc,), START, 'follow_station', b.g.valid_until, 1)
    b.route = p.latest()
    assert forward_cruise_route(b.route)
    assert not forward_cruise_route(replace(b.route, segments=(Segment(.30, .03),)))
    assert not forward_cruise_route(replace(b.route, segments=(arc, Segment(.50, -.20))))
    for _ in range(18):
        b.tick()
        p._review_current_cruise(b.raster, ('run', SCOPE))
    assert p._straight_review is not None
    assert max(rpm for side, rpm in b.sides if side == 'right') > 24
    assert max(rpm for side, rpm in b.sides if side == 'left') > 24


def test_cap276_curve_can_cruise_through_unknown_cells_with_real_depth_source():
    arc = Segment(1.602, -.046)
    end = arc.advance(START)
    b = CruiseBench(speed=65)
    p = b.planner
    b.g = replace(b.g, station_xy=(end.x, end.y), heading=end.yaw)
    p.submit(b.g, None, session_id='run', epoch=SCOPE, pose=b.pose)
    with p._cv:
        p._publish(p._input, (arc,), START, 'follow_station', b.g.valid_until, 1)
    b.route = p.latest()
    for _ in range(18):
        b.tick(depth=False)
        source = replace(frame(b.now, fill=-1), source_depth_valid=True,
                         pose=(b.pose.x, b.pose.y, b.pose.yaw))
        p.submit_near_map(source, epoch=SCOPE)
        p._review_current_cruise(source, ('run', SCOPE))
        assert np.all(source.cells == -1)
    assert max(rpm for side, rpm in b.sides if side == 'right') > 24
    assert max(rpm for side, rpm in b.sides if side == 'left') > 24


def test_optional_review_skips_busy_publication_lock():
    b = CruiseBench()
    b.tick()
    b.tick()
    done = threading.Event()

    def check():
        b.planner._review_current_cruise(b.raster, ('run', SCOPE))
        done.set()

    with b.planner._cv:
        worker = threading.Thread(target=check)
        worker.start()
        assert done.wait(1)
    worker.join(1)
    assert b.planner._straight_review is None


def test_benign_arriving_depth_preserves_measured_corridor_without_reaging():
    b = CruiseBench(speed=65)
    b.tick(); b.tick()
    p, source = b.planner, b.raster
    assess = p._assess_straight_cruise

    def new_depth(*args, cancelled):
        proof, reason = assess(*args, cancelled=cancelled)
        assert proof is not None
        b.now += .015
        p.submit_near_map(frame(b.now), epoch=SCOPE)
        return proof, reason

    with patch.object(p, '_assess_straight_cruise', side_effect=new_depth):
        p._review_current_cruise(source, ('run', SCOPE))
    assert p._straight_review.frame is source
    assert p._near_map is not source
    assert p.straight_cruise_deadline(b.route,b.now,b.pose,b.route,.42) == pytest.approx(source.stamp+.75)


@pytest.mark.parametrize('tier', [35,45,65])
def test_wheels_receive_each_cruise_stage_using_a_long_verified_first_leg(tier):
    b = CruiseBench(speed=tier, length=2.)
    p = b.planner
    with p._cv:
        p._publish(p._input, (Segment(2.,0.),), START, 'global_first_leg', b.g.valid_until, 1)
    b.route = p.latest()
    for _ in range(17):
        b.tick()
        p._review_current_cruise(b.raster, ('run', SCOPE))
    assert ('left',tier) in b.sides and ('right',tier) in b.sides
    assert max(value for _, value in b.sides) == tier


def test_pacing_uses_live_metric_goal_and_stops_granting_prediction_after_expiry():
    b = CruiseBench(speed=65)
    p = b.planner
    target = replace(b.g, target_xy=(2.5,0.), course_velocity=(.8,0.), follow_distance_m=1.4)
    p.submit(target, None, session_id='run', epoch=SCOPE, pose=START)
    assert p.forward_follow_pace(b.route,b.now,START) == pytest.approx(.88)
    assert p.forward_follow_pace(b.route,b.now+.25,START) == pytest.approx(1.04)
    assert p.forward_follow_pace(b.route,b.now+.451,START) is None
