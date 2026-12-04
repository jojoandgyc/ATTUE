"""CAP1970 wheel timing and geometry, with independently controlled depth evidence."""
from dataclasses import replace

import pytest

from attue.planner import Pose, Segment
from attue.unified_continuation import RouteProgress, bounded_local_segment, continuation_deadline
from attue.unified_execution import GlobalRoute, segment_join
from attue.unified_routes import UnifiedRoutePlanner, _LocalCandidate, _near_goal_legs
from test_unified_routes import SCOPE, frame, goal


@pytest.mark.parametrize("case", ["clear", "wall", "changed_ack", "reverse", "new_direction",
                                  "detached_far", "no_depth", "late_frame", "expired_goal"])
def test_new_exposure_rechecks_a_forward_pair_detached_from_its_old_arc(case):
    now = 92100.812137188
    start = Pose(3.4989231114, 3.0804977384, 2.6106946677)
    pose = Pose(3.5051493873, 3.0890387434, 2.6090798448)
    g = replace(goal(at=92100.24760916049, xy=(2.9659067945, 3.3636371203)),
                target_xy=(.8003167873, 4.3981514606), heading=2.6959391565, evidence_kind="metric")
    if case == "expired_goal":
        g = replace(g, valid_until=now)
    direction = -1. if case == "new_direction" else 1.
    original = GlobalRoute("run", SCOPE, 190, 106, Pose(3.7539322351, 2.8082275474, 2.5312807476),
                           (Segment(.3873360485, direction*.0349705594),), 92101.114030339,
                           reason="follow_station", source_goal=g)
    if case == "clear":
        assert segment_join(original.start, original.segments[0], pose)[0] > original.clearance_m
    out, events = [], []
    planner = UnifiedRoutePlanner(out.append, clock=lambda: now,
                                  trace=lambda _, **row: events.append(row))
    planner.submit(g, None, session_id="run", epoch=SCOPE, pose=start)
    planner._latest, planner._revision = original, original.revision
    scope = ("run", SCOPE)
    ack = (.033, .018, 3.)
    previous = RouteProgress(original, start, 0, .93554, 92100.704697153, *ack, 60., ack, scope)
    updated = replace(previous, route=None, pose=pose, fraction=0., feedback_at=92100.803761021,
                      velocity=.020, peak_rpm=2.)
    if case == "changed_ack":
        updated = replace(updated, acknowledged_motion=(0., 0., 0.))
    if case == "reverse":
        updated = replace(updated, velocity=-.02)
    if case == "detached_far":
        updated = replace(updated, pose=Pose(start.x+.20, start.y, start.yaw))
    planner.set_motion(updated)
    old = replace(frame(at=92100.0476155715), cap=2027, pose=(start.x,start.y,start.yaw))
    fresh = replace(frame(at=92100.581603788 if case != "late_frame" else old.stamp+.001),
                    cap=2041, pose=old.pose, source_depth_valid=case != "no_depth")
    if case == "wall":
        fresh.cells[50, 31] = 1
    planner.submit_near_map(old, epoch=SCOPE)
    planner.submit_near_map(fresh, epoch=SCOPE)
    leg = bounded_local_segment(_near_goal_legs(g, start)[0])
    deadline, _ = continuation_deadline(old, previous, g)
    candidate = _LocalCandidate(planner._input, old, start, leg, deadline, planner._fence,
                                previous, None, .1, None)
    accepted = planner._offer_first_leg(candidate)
    assert accepted == (case == "clear")
    if accepted:
        assert out[0].segments == (leg,) and out[0].start == start
        assert out[0].valid_until == min(g.valid_until, fresh.stamp + .75)
        published = next(e for e in events if e.get("phase") == "first_leg_published")
        assert published["detached_approach_rechecked"]
        assert (published["candidate_source_cap"], published["source_cap"]) == (2027, 2041)
    else:
        assert not out
