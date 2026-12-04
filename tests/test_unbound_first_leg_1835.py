"""A fresh depth frame can replace a compatible first edge before its startup lease runs out."""
from dataclasses import replace

import pytest

from attue.planner import Segment
from attue.unified_continuation import continuation_deadline
from attue.unified_execution import GlobalRoute
from attue.unified_routes import UnifiedRoutePlanner, _LocalCandidate, _MapHistory, check_current_leg
from test_adaptive_metric_first_leg import edge, measured, progress
from test_unified_routes import SCOPE, START, goal


@pytest.mark.parametrize('case', ['startup', 'stopped', 'new_wall', 'depth_missing', 'endpoint_unseen',
                                  'new_owner', 'wrong_scope', 'reverse_feedback', 'reverse_ack',
                                  'no_ack', 'stale_feedback', 'older_depth', 'short_lease', 'shorter_edge',
                                  'wrong_turn', 'pivot', 'old_renewed'])
def test_pre_brake_handoff_checks_unbound_motion_and_preserves_the_issued_route(case, monkeypatch):
    # Times relative to the CAP1835 candidate-ready event. The original STOP
    # was acknowledged 94 ms later. Geometry here is a controllable corridor.
    now = 10.
    g = replace(goal(at=now-.385, xy=(1.576, 0.)), cap=1831)
    old = GlobalRoute('run', SCOPE, 183, 102, START, (Segment(1.571, 0.),), now+.165,
                      reason='global_first_leg', source_goal=g, source_stamp=g.evidence_at)
    p = UnifiedRoutePlanner(clock=lambda: now)
    p.submit(g, None, session_id='run', epoch=SCOPE, pose=START)
    p._latest, p._executing, p._revision = old, old.revision, old.revision
    w = replace(progress(), feedback_at=now-.040, acknowledged_motion=(.027227, 0., 2.))
    if case == 'stopped':
        w = replace(w, acknowledged_motion=(0.,0.,0.))
    view = measured(now-.251)
    gmap = _MapHistory(.1).update(view, SCOPE, 102)
    leg, reason, _ = edge(g, view, gmap, advance=w)
    assert leg.distance == pytest.approx(1.576) and reason == 'verified'
    if case == 'shorter_edge':
        leg = Segment(1.3, 0.)
    if case == 'wrong_turn':
        leg = Segment(1.576, -.4)
    if case == 'pivot':
        leg = Segment(0., .2)
    if case == 'depth_missing':
        view = replace(view, source_depth_valid=False)
    if case == 'short_lease':
        view = replace(view, stamp=now-.55)
    if case == 'older_depth':
        p._route_evidence[old.revision] = view.stamp+.75, old.valid_until
    p._geometry = gmap
    p.submit_near_map(view, epoch=SCOPE)
    c = _LocalCandidate(p._input, view, START, leg, continuation_deadline(view,w,g)[0],
                        p._fence, w, gmap, .1, None)
    if case == 'new_wall':
        latest = measured(now-.20)
        latest.cells[50, 42] = 1
        p.submit_near_map(latest, epoch=SCOPE)
    if case == 'endpoint_unseen':
        # The valid exposure can leave floor at the endpoint unknown.
        view.cells[:, :] = -1
        view.cells[10, 65] = 0
    if case == 'new_owner':
        other = replace(g, identity=(1, 2, 4), cap=1845, evidence_at=now-.1)
        p.submit(other, None, session_id='run', epoch=SCOPE, pose=START)
    if case == 'wrong_scope':
        w = replace(w, scope=('other', SCOPE))
    if case == 'reverse_feedback':
        w = replace(w, velocity=-.03, peak_rpm=2.)
    if case == 'reverse_ack':
        w = replace(w, acknowledged_motion=(-.03, 0., 2.))
    if case == 'no_ack':
        w = replace(w, acknowledged_motion=None)
    if case == 'stale_feedback':
        w = replace(w, feedback_at=now-.16)
    if case == 'old_renewed':
        def renew_while_reviewing(*args, **kwargs):
            p._route_evidence[old.revision] = now+.51, now+.51
            return check_current_leg(*args, **kwargs)
        monkeypatch.setattr('attue.unified_routes.check_current_leg', renew_while_reviewing)
    p.set_motion(w)
    result = p._offer_first_leg(c)
    assert result is (case in ('startup', 'stopped', 'endpoint_unseen'))
    assert p._executing == 183
    if result:
        assert p.latest().revision == 184
        assert p.latest().valid_until == pytest.approx(now+.499)
        assert p.latest().restriction_revision == old.restriction_revision
        assert p.latest().segments == (leg,)
    else:
        assert p.latest() is old
