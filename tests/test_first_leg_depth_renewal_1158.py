"""Logged CAP1552/1562 timing and separate, controlled depth occupancy."""
from dataclasses import replace
import threading

import pytest

from attue.planner import Pose
from attue.unified_routes import (
    UnifiedRoutePlanner, _LocalCandidate, _MapHistory, _near_goal_legs, check_current_leg, continuation_deadline,
)
from test_unified_first_leg import stopped
from test_unified_routes import SCOPE, frame, goal, wait_for


@pytest.mark.parametrize("change", ["clear", "hit", "outside_frame", "missing_depth", "target_expired", "no_time"])
def test_1552_rechecks_its_actual_arc_on_delivered_1562_before_the_next_hint(change):
    now = [87000.872838704]
    out, traces = [], []
    p = UnifiedRoutePlanner(out.append, clock=lambda: now[0], trace=lambda _, **fields: traces.append(fields))
    pose = Pose(.2684588831, 2.230388945, 2.081340152)
    g = replace(goal(at=87000.3926337885, xy=(-.325443429, 3.194313786)), cap=1552,
                target_xy=(-1.646308485, 5.198139004), heading=2.153592205)
    if change == "target_expired":
        g = replace(g, valid_until=87000.90)
    p.submit(g, None, session_id="run", epoch=SCOPE, pose=pose)
    wheels = stopped(87000.836015263, pose=pose, velocity=.035, yaw_rate=-.06, peak_rpm=4.)
    p.set_motion(wheels)
    first = replace(frame(at=g.evidence_at), pose=(pose.x, pose.y, pose.yaw), cap=1552)
    p.submit_near_map(first, epoch=SCOPE)
    desired = _near_goal_legs(g, pose)[0]
    leg, _, _ = check_current_leg(wheels, pose, desired, first, None, now[0], clearance=.1)
    assert leg is not None
    deadline, _ = continuation_deadline(first, wheels, g)
    candidate = _LocalCandidate(p._input, first, pose, leg, deadline, p._fence, wheels, None, .1, None, now[0])
    p._local_candidate = candidate
    now[0] = 87000.883387437
    fresh = replace(frame(at=87000.726596454), pose=first.pose, cap=1562)
    if change == "hit":
        fresh.cells[50, 31] = 1
    if change == "outside_frame":
        fresh = replace(fresh, origin=(6., 6.))
    if change == "missing_depth":
        fresh = replace(fresh, source_depth_valid=False)
    if change == "no_time":
        fresh = replace(fresh, stamp=first.stamp+.001)
    p.submit_near_map(fresh, epoch=SCOPE)
    now[0] = 87000.924689599
    accepted = p._offer_first_leg(candidate)
    assert p._local_candidate is candidate  # 1562's independent hint was ready only at 87000.966
    if change == "clear":
        assert accepted and len(out) == 1
        route, = out
        assert route.segments == (leg,) and route.start == pose
        assert route.valid_until == min(g.valid_until, fresh.stamp+.75)
        assert p._route_evidence[route.revision][0] == fresh.stamp+.75
        row = next(r for r in traces if r.get("phase") == "first_leg_published")
        assert (row["candidate_source_cap"], row["source_cap"]) == (1552, 1562)
    else:
        assert not accepted and not out


def test_new_exposure_wakes_the_publisher_after_the_old_hint_expired():
    now = [87015.277]
    out, checks = [], []
    p = UnifiedRoutePlanner(out.append, clock=lambda: now[0], trace=lambda _, **fields: checks.append(fields))
    start = Pose(0., 0., 0.)
    g = replace(goal(at=87015.05), cap=1961)
    p.submit(g, None, session_id="run", epoch=SCOPE, pose=start)
    p.set_motion(stopped(now[0]-.01))
    first = replace(frame(at=87014.753313963), cap=1961)
    p.submit_near_map(first, epoch=SCOPE)
    desired = _near_goal_legs(g, start)[0]
    leg, _, _ = check_current_leg(p._motion, start, desired, first, None, now[0], clearance=.1)
    assert leg is not None
    deadline, _ = continuation_deadline(first, p._motion, g)
    candidate = _LocalCandidate(p._input, first, start, leg, deadline, p._fence, p._motion, None, .1, None)
    p._local_candidate = candidate
    now[0] = 87015.529719642
    p.set_motion(stopped(now[0]-.01))
    p.submit_near_map(replace(frame(at=87014.82010173), cap=1963), epoch=SCOPE)
    # Exercise the production publisher alone; the second near hint and full
    # map worker are deliberately unavailable throughout the handoff.
    thread = threading.Thread(target=p._map_loop)
    thread.start()
    try:
        wait_for(lambda: p._awaiting_first_leg_depth is not None)
        assert not out
        now[0] = 87015.56249427
        fresh = replace(frame(at=87015.3210193135), cap=1978)
        p.submit_near_map(fresh, epoch=SCOPE)
        wait_for(lambda: bool(out))
        assert len(out) == 1 and out[0].segments == (leg,)
        assert out[0].valid_until == fresh.stamp+.75
        assert any(r.get("candidate_source_cap")==1961 and r.get("source_cap")==1978 for r in checks)
    finally:
        p.close()
        thread.join(2.)
    assert not thread.is_alive()


@pytest.mark.parametrize("endpoint_cells", [0, -1])
def test_long_hint_reuses_its_checked_edge_with_valid_replacement_depth(endpoint_cells):
    now = [10.]
    out = []
    p = UnifiedRoutePlanner(out.append, clock=lambda: now[0])
    start = Pose(0., 0., 0.)
    g = goal(at=10., xy=(1.24, 0.))
    p.submit(g, None, session_id="run", epoch=SCOPE, pose=start)
    wheels = stopped(9.99)
    p.set_motion(wheels)
    first = replace(frame(at=9.70), source_depth_valid=True)
    history = _MapHistory(.1).update(first, SCOPE, 1)
    p._geometry = history
    p.submit_near_map(first, epoch=SCOPE)
    desired = _near_goal_legs(g, start)[0]
    leg, _, _ = check_current_leg(wheels, start, desired, first, history, now[0], clearance=.1, max_distance=1.6)
    assert leg is not None and leg.distance > 1.
    deadline, _ = continuation_deadline(first, wheels, g)
    c = _LocalCandidate(p._input, first, start, leg, deadline, p._fence, wheels, history, .1, None)
    now[0] = 10.33
    p.set_motion(stopped(10.32))
    fresh = replace(frame(at=10.29, fill=endpoint_cells), source_depth_valid=True)
    p.submit_near_map(fresh, epoch=SCOPE)
    assert p._offer_first_leg(c)
    route, = out
    assert route.segments == (leg,)
    assert route.valid_until == min(g.valid_until, fresh.stamp+.75)
    assert p._route_evidence[route.revision][0] == fresh.stamp+.75
