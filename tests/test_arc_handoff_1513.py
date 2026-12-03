"""Finite curved station approaches can remain valid while the target moves outward."""
from dataclasses import replace
import math

import pytest

from attue.planner import Pose, Segment
from attue.spatial_frames import apply_planar
from attue.unified_execution import GlobalRoute, RouteFollower
from attue.unified_routes import UnifiedRoutePlanner, _supports_remaining_route
from attue.unified_world import WorldGoal
from test_unified_execution import Axle


@pytest.fixture
def field():
    # 15:13 events 19485, 19553, 19714 and 19782. The map offer and
    # previously accepted evidence deadline are kept on the original clock.
    scope = (1, 6)
    start = Pose(.9810548382395216, .26771756681600134, .7588755676590013)
    leg = Segment(.32609603482065036, .10565525681677235)
    source = WorldGoal(scope, (1, 1, 1), 'follow', (.979740, .270554, .759052),
                       (2.7957190769714453, 2.3016353216066117), (1.2053905657956678, .5041773314044944),
                       .8464622137816373, 0, 12365.973931888, 12365.974092888, 12367.174092888, 1865)
    newer = replace(source, pose=(.9904364566054205, .2606329859314353, .767172468836299),
                    target_xy=(2.9616141230082498, 2.500120616360296),
                    station_xy=(1.3919667142130754, .684574689631205), heading=.8579102370820548,
                    seen_at=12366.708637002, evidence_at=12366.708798002, valid_until=12367.908798002, cap=1885)
    route = GlobalRoute('field', scope, 280, 125, start, (leg,), source.valid_until,
                        reason='follow_station', source_goal=source)
    return route, newer, Pose(1.0283243997012694, .2971476792619271, .7759356310667647)


@pytest.mark.parametrize('environment_until, allow', [
    (12367.908236465502, True), (12367.641632381003, False)])
def test_cap1885_current_goal_and_environment_reach_tick_877(field, environment_until, allow):
    route, newer, pose = field
    now = [12367.330311851]
    planner = UnifiedRoutePlanner(clock=lambda: now[0])
    def submit(g):
        planner.submit(g, None, session_id=route.session_id, epoch=route.epoch, pose=Pose(*g.pose))
    submit(route.source_goal)
    route = replace(route, goal_generation=planner._input.goal_generation)
    planner._latest = route
    planner._offered.append(route)
    # By the previous target update the 1878 exposure was usable until this timestamp.
    # Only an independent map review can advance the environment side of the lease.
    old_end = 12367.641632381003
    planner._route_evidence[route.revision] = old_end, old_end
    submit(newer)
    now[0] = 12367.454814225
    planner._refresh_evidence(route, environment_until=environment_until)
    assert planner.execution_deadline(route) == pytest.approx(min(environment_until,newer.valid_until), rel=0, abs=1e-7)
    now[0] = 12367.604015186
    follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100., brake_rpm_s=60.)
    follower.sync_acknowledged_pair((12, 14))
    cmd = follower.tick(route, session_id=route.session_id, epoch=route.epoch, pose=pose,
                        measured_pair=(18, 20), now=now[0], execution_deadline=planner.execution_deadline)
    assert (cmd.left_rpm > 0 and cmd.right_rpm > 0) is allow
    assert cmd.reason == ('tracking' if allow else 'braking_for_expiry')


@pytest.mark.parametrize('change', ['lateral', 'opposite', 'rebound', 'outside_join', 'lost_metric',
                                    'worse_bearing', 'different_identity', 'target_at_endpoint'])
def test_new_evidence_cannot_extend_a_wrong_or_unused_turn(field, change):
    r, g, p = field
    end = r.segments[0].advance(r.start)
    beyond = lambda x, y: apply_planar((end.x, end.y, end.yaw), (x,y))
    if change == 'lateral':
        g = replace(g, station_xy=beyond(.5,.20))
    elif change == 'opposite':
        g = replace(g, station_xy=beyond(-.4,0.))
    elif change == 'rebound':
        r = replace(r, source_goal=replace(r.source_goal, station_xy=beyond(-.45,.15)))
    elif change == 'outside_join':
        p = Pose(p.x, p.y + .5, p.yaw)
    elif change == 'lost_metric':
        g = replace(g, evidence_kind='provisional_range')
    elif change == 'worse_bearing':
        g = replace(g, target_xy=apply_planar((p.x,p.y,p.yaw), (2.65, -.12)))
    elif change == 'different_identity':
        g = replace(g, identity=(1,1,2))
    else:
        # The old arc is complete even though the person's new station is farther ahead.
        p = end
    assert not _supports_remaining_route(r, g, p)


@pytest.mark.parametrize('travel,angle', [(d,a) for d in (-.5,.5) for a in (-.14,.14)])
def test_reverse_and_forward_mirrored_arcs(travel, angle, field):
    r, template, _ = field
    start=Pose(0.,0.,0.)
    arc=Segment(travel,angle)
    end=arc.advance(start)
    xy=apply_planar((end.x,end.y,end.yaw),(math.copysign(.35,travel),0.))
    person=apply_planar((*xy,end.yaw),(2.4,0.))
    r=replace(r,start=start,segments=(arc,),source_goal=replace(r.source_goal,station_xy=(end.x,end.y),heading=end.yaw))
    g=replace(template,station_xy=xy,target_xy=person,heading=end.yaw)
    assert _supports_remaining_route(r,g,start)
