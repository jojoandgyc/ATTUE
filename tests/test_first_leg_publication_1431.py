"""CAP972→985 field timing and destinations with in-memory depth and wheel feedback."""
from dataclasses import replace
from unittest.mock import patch

import pytest

from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute
from attue.unified_routes import (
    UnifiedRoutePlanner, _LocalCandidate, _MapHistory, _near_goal_legs, check_current_leg,
    continuation_deadline, pending_route_contact,
)
from test_unified_first_leg import stopped
from test_unified_routes import SCOPE, frame, goal, wait_for
from test_near_route_compatibility import before_publish, global_route


@pytest.mark.parametrize("update", ["stationary_pose", "near_wall", "history_wall", "off_path",
                                    "stale_feedback", "braking_motion"])
def test_stopped_first_leg_joins_during_pose_updates(update):
    """CAP1923 pattern: pose keeps changing during the sweep after a confirmed stop."""
    clock, published = [10.0], []
    planner = UnifiedRoutePlanner(published.append, clock=lambda: clock[0])
    start = Pose(0., 0., 0.)
    g = goal()
    planner.submit(g, None, session_id='run', epoch=SCOPE, pose=start)
    still = stopped(9.99)
    planner.set_motion(still)
    source = frame(at=9.95)
    planner.submit_near_map(source, epoch=SCOPE)
    wanted = _near_goal_legs(g, start)[0]
    leg, _, _ = check_current_leg(still, start, wanted, source, None, clock[0], clearance=.1)
    assert leg is not None
    deadline, _ = continuation_deadline(source, still, g)
    candidate = _LocalCandidate(planner._input, source, start, leg, deadline,
                                planner._fence, still, None, .1, None)
    # At review the pose already projects 1.5 cm along the leg. A subsequent
    # correction can put it back at the start while both wheels remain at zero.
    planner.set_motion(stopped(10., pose=Pose(.015, 0., 0.)))
    passes = []

    def update_while_checking(*args, **kwargs):
        hit = pending_route_contact(*args, **kwargs)
        passes.append(args[1])
        clock[0] += .01
        pose = Pose(0., 0., -.001 * len(passes))
        if update == "off_path":
            pose = Pose(0., .3, 0.)
        fresh = stopped(clock[0], pose=pose)
        if update == "stale_feedback":
            fresh = replace(fresh, feedback_at=clock[0]-.2)
        if update in ("near_wall", "history_wall", "braking_motion") and len(passes) == 1:
            wall = frame(at=clock[0])
            # A wall ahead clips the first leg. The rear cell is outside
            # that leg and is hit only by the new reverse braking sweep.
            col = 16 if update == "braking_motion" else 32
            wall.cells[50, col] = 1
            if update == "near_wall":
                planner.submit_near_map(wall, epoch=SCOPE)
            else:
                planner._geometry = _MapHistory(.1).update(wall, SCOPE, 1)
        if update == "braking_motion":
            fresh = replace(fresh, acknowledged_motion=(-.35, 0., 24.))
        planner.set_motion(fresh)
        return hit

    with patch('attue.unified_routes.pending_route_contact', update_while_checking):
        accepted = planner._offer_first_leg(candidate)
    if update == "stationary_pose":
        assert accepted and len(published) == 1 and passes == [start]
        assert published[0].segments == (leg,) and published[0].start == start
    else:
        assert not accepted and not published


@pytest.mark.parametrize('change', ['same_target', 'no_new_candidate', 'wall_then_hole', 'new_owner',
                                     'turn_away', 'insufficient_time'])
def test_first_edge_completion_uses_the_observation_actually_reviewed(change):
    now = [9823.912984]
    published, traces = [], []
    planner = UnifiedRoutePlanner(published.append, clock=lambda: now[0],
                                  trace=lambda _, **fields: traces.append(fields))
    start = Pose(.347722, -1.767860, -1.206873)
    actual = Pose(.348611, -1.767234, -1.210751)
    original = replace(goal(at=9823.261371, xy=(.979509, -3.008864)), cap=972,
                       target_xy=(2.290485, -5.019174), heading=-.992928)
    latest = replace(goal(at=9823.795691, xy=(.981607, -3.020880)), cap=985,
                     target_xy=(2.287036, -5.034796), heading=-.995684)

    def depth(stamp, cap):
        return replace(frame(at=stamp), cap=cap, pose=(start.x, start.y, start.yaw))

    def prepare(g, source, pose):
        planner.submit(g, None, session_id='run', epoch=SCOPE, pose=pose)
        motion = stopped(now[0]-.01, pose=pose)
        planner.set_motion(motion)
        planner.submit_near_map(source, epoch=SCOPE)
        desired = _near_goal_legs(g, pose)[0]
        leg, _, _ = check_current_leg(motion, pose, desired, source, None, now[0], clearance=.1)
        assert leg is not None
        deadline, _ = continuation_deadline(source, motion, g)
        return _LocalCandidate(planner._input, source, pose, leg, deadline, planner._fence,
                               motion, None, .1, None)

    first = prepare(original, depth(9823.561920, 979), start)
    planner._local_candidate = first
    new_depth = depth(9824.163034, 995)
    if change == 'wall_then_hole':
        new_depth.cells[:] = -1
        new_depth.cells[90, 90] = 0  # depth present but cannot clear the preceding wall
    if change == 'new_owner':
        latest = replace(latest, identity=(1, 2, 4))
    if change == 'turn_away':
        latest = replace(latest, heading=latest.heading+1.1, station_xy=(-.9, -1.))

    def inject(*args, **kwargs):
        hit = pending_route_contact(*args, **kwargs)
        if now[0] != 9823.912984:
            return hit
        now[0] = 9824.533394  # old candidate has aged 621 ms during handoff
        if change == 'insufficient_time':
            now[0] = new_depth.stamp + .61
        if change == 'wall_then_hole':
            wall = depth(9824.10, 990)
            wall.cells[50, 32] = 1
            planner.submit_near_map(wall, epoch=SCOPE)
        second = prepare(latest, new_depth, actual)
        if change != 'no_new_candidate':
            planner._local_candidate = second
        return hit

    with patch('attue.unified_routes.pending_route_contact', inject):
        accepted = planner._offer_first_leg(first)
    if change in ('same_target', 'no_new_candidate'):
        assert accepted and len(published) == 1
        route, = published
        assert route.source_cap == latest.cap and route.start == start
        assert route.segments == (first.segment,)
        assert route.valid_until == pytest.approx(new_depth.stamp + .75)
        event = next(r for r in traces if r.get('phase') == 'first_leg_published')
        assert (event['candidate_source_cap'], event['source_cap']) == (979, 995)
    else:
        assert not accepted and not published


def test_a_replan_cannot_clear_the_braking_witness_but_new_depth_can(monkeypatch):
    now, routes, events = [10.], [], []
    p = UnifiedRoutePlanner(routes.append, clock=lambda: now[0],
                            trace=lambda _, **f: events.append(f))
    p.start()
    try:
        context = dict(session_id='run', epoch=SCOPE, pose=Pose(0., 0., 0.))
        p.submit(goal(at=9.9), None, **context)
        p.set_motion(stopped(9.99))
        # The initial map sees free space before the 9.80 s wall appears.
        # Only the final 10.02 s observation actually sees through that wall.
        run = global_route(p, 9.75)
        progress = stopped(9.99, route=run)
        p.set_motion(progress)
        wall = frame(at=9.8)
        wall.cells[50, 36] = 1
        braking = replace(progress, acknowledged_motion=(.8, 0., 65.))
        with before_publish(p, monkeypatch, wall):
            p.set_motion(braking, replan=True)
        wait_for(lambda: any(r.reason == 'near_route_obstructed' for r in routes))
        stop = next(r for r in routes if r.reason == 'near_route_obstructed')
        p.set_motion(braking, replan=True)
        wait_for(lambda: any(e.get('phase') == 'discarded' and e.get('reason') in ('near_obstacle_retained', 'superseded')
                             for e in events) or any(r.segments and r.revision > stop.revision for r in routes))
        assert not any(r.segments and r.revision > stop.revision for r in routes)
        pivot = GlobalRoute('run', SCOPE, 0, p._map_revision, context['pose'], (Segment(0., -.20),), 10.8)

        def pivot_checked(expected_reason):
            with p._cv:
                data, fence, geometry = p._input, p._fence, p._geometry
            with p._checked_publication(pivot, data, fence, geometry) as (reason, _, _):
                # The publisher may still be applying the previous stop. A
                # geometric answer is available once that handoff completes.
                if reason == 'authority_changed':
                    return False
                assert reason == expected_reason
                return True

        # Even if the older solve was superseded, the retained witness must
        # block the moving braking envelope. At rest the pivot clears it.
        wait_for(lambda: pivot_checked('near_obstacle_retained'))
        p.set_motion(stopped(10.))
        wait_for(lambda: pivot_checked(None))
        assert p._near_contact is not None
        # Current depth explicitly sees the cell free. The same path and the
        # same acknowledged braking envelope are eligible on the new evidence.
        now[0] = 10.04
        braking = replace(braking, feedback_at=10.03)
        p.set_motion(braking)
        p.submit_near_map(frame(at=10.02), epoch=SCOPE)
        wait_for(lambda: p._near_contact is None)
        p.set_motion(braking, replan=True)
        wait_for(lambda: any(r.segments and r.revision > stop.revision for r in routes))
    finally:
        p.close()
