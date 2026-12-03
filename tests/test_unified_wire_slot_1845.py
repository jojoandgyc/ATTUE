"""CAP1308 rev44 field route/host clocks, with synthetic guarded register durations."""
from dataclasses import replace
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from attue.live_board import LEGACY, clocked_loop
from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute
from attue.unified_motor import UnifiedExecutor
from test_live_board import Cancel, Clock, Recovering


def replay(*, allow_start_slot=True, during_prepare=None, last_pair=(0, 0), slow_read=False,
           previous_pair_s=.055045412, actual_pair_s=.055045412):
    with patch.object(sys, "path", [str(LEGACY), *sys.path]):
        from continuous_follow.navigation_runtime import WheelModel
        from continuous_follow.types import MotionIntent
    t = Clock()
    t.t = 26102.307020203
    epoch = (1, 0)
    start = Pose(2.5677088572072777, .32506755001500315, .44481473708200336)
    route = GlobalRoute("run", epoch, 44, 78, start, (Segment(.37797939418265425, .36171362012589414),),
                        26102.594476235005, source_cap=1308, source_stamp=26101.6295418165, target_session=1)
    pos = (2.5690639378820808, .3196714544781114, .44908619235077274)
    events, sides, reads = [], [], []
    latest, hazard, live_deadline = [route], [None], [route.valid_until]
    def emit(kind, **values):
        events.append((kind, t(), values))
        if kind == 'attue_tick' and values['sequence'] == 735:
            t.t = 26102.390432383  # sampled_at + field's age at the first preflight
        if kind == 'attue_pair_deferred' and values['sequence'] == 735:
            t.t = max(t(), 26102.431215663)  # next read start on the recorded path
    def feedback():
        reads.append(t())
        if len(reads) == 1:
            t.t = 26102.354175361
            return dict(timestamp=26102.348149099, left_rpm=0, right_rpm=0)
        t.wait(.039375734)
        return dict(timestamp=t()-.0036, left_rpm=0, right_rpm=0)
    def write(intent):
        if not intent.stop:
            if during_prepare == "shortened":
                live_deadline[0] = t()+.100  # Still live, already within the required brake reserve.
            if during_prepare == "scope":
                latest[0] = replace(route, revision=45, segments=(), restriction_revision=45)
            if during_prepare == "late":
                # Host stalls before the first register. Even a newly booked
                # regular read slot must not revive the special start window.
                t.wait(.045)
                ctl.feedback_slot_at = t()+.2
            if during_prepare == "pause":
                def pause_during_pose(now):
                    hazard[0] = "gesture_paused"
                    return pos
                state.world.pose_at = pause_during_pose
            ctl.guard(intent, pair_start=True)
            sides.append((intent.sequence, 'right', intent.right_rpm, t()))
            t.wait(actual_pair_s*.5)
            ctl.guard(intent)
            sides.append((intent.sequence, 'left', intent.left_rpm, t()))
            t.wait(actual_pair_s*.5)
        return dict(acknowledged=True, dispatched=True, kind='stop' if intent.stop else 'speed')
    state = SimpleNamespace(
        routes=SimpleNamespace(latest=lambda: latest[0], executing=lambda revision: None,
                               execution_deadline=lambda route: live_deadline[0],
                               set_motion=lambda *args, **kw: None),
        world=SimpleNamespace(epoch=epoch, pose_at=lambda now: pos), error=None,
        feedback=lambda row: None, motion_scope=lambda now: ("run", epoch, hazard[0]),
        invalidate_wheels=lambda stamp: None)
    bus = SimpleNamespace(feedback=feedback, write=write, feedback_recovery_active=False,
                          communication_fault=None, set_gesture_paused=lambda paused: None)
    ctl = UnifiedExecutor(bus, WheelModel(.816814, .5225, .5424, 300),
                          SimpleNamespace(max_rpm=300, acceleration_rpm_s=100, deceleration_rpm_s=60),
                          state, SimpleNamespace(emit=emit), t, MotionIntent, None, clock=t)
    ctl.last_write, ctl.last_pair, ctl.sequence = 26102.285944039, last_pair, 734
    ctl.cancel_error = Cancel
    # Feed the measured previous wire span through the production receipt parser.
    wire_start = 26096.834156962
    ctl._pace_after_speed_attempt(wire_start, wire_start+previous_pair_s, dict(
        dispatched=True, acknowledged=True, kind='speed', transactions=[
            dict(function='0x10', register='0x0041', stage='complete', started=wire_start, first_rx_ms=8.)]))
    if not allow_start_slot:
        ctl._prepare_start_slot = lambda cmd, now, tick: cmd
    if slow_read:
        original = ctl.feedback
        def expensive():
            result = original()
            ctl.last_feedback_read = (ctl.last_feedback_read[0], .105)
            return result
        ctl.feedback = expensive
    sensors = SimpleNamespace(done=SimpleNamespace(is_set=lambda: False),
                              hub=SimpleNamespace(gesture_paused=lambda: False))
    clocked_loop(ctl, sensors, t, SimpleNamespace(cancel=Cancel, feedback=Recovering), ctl.log,
                 clock=t, duration=.19)
    return events, sides, reads


@pytest.mark.parametrize('pair_s', [.032980816, .055045412])
def test_cap1308_handoff_reaches_both_registers_before_mandatory_read_and_braking(pair_s):
    before, before_sides, _ = replay(allow_start_slot=False)
    tracking = [r for e, t, r in before if e == 'attue_route_tracking']
    assert tracking[0]['requested_pair'] == (3, 5)
    assert any(e == 'attue_pair_deferred' for e, t, r in before)
    assert tracking[1]['reason'] == 'braking_for_expiry' and not before_sides
    after, sides, reads = replay(actual_pair_s=pair_s)
    assert [(side, rpm) for seq, side, rpm, t in sides if seq == 735] == [('right', 1), ('left', 1)]
    receipt = next(t for e, t, r in after if e == 'attue_write' and r['sequence'] == 735)
    assert receipt == pytest.approx(26102.390432383 + pair_s, abs=1e-8, rel=0.)
    assert receipt <= reads[1] + 1e-9
    assert reads[1] + .039375734 < 26102.348149099 + .150
    assert receipt + .11 + 1/60 < 26102.594476235005


@pytest.mark.parametrize('options', [
    {'last_pair': (1, 1)}, {'previous_pair_s': .065}, {'slow_read': True}, {'during_prepare': 'late'},
    {'during_prepare': 'scope'}, {'during_prepare': 'pause'}, {'during_prepare': 'shortened'},
])
def test_no_start_slot_on_coast_slow_read_deadline_or_revocation(options):
    events, sides, _ = replay(**options)
    assert not [s for s in sides if s[0] == 735]
    assert not any(e == 'attue_write' and r['sequence'] == 735 and (r['left_rpm'] or r['right_rpm'])
                   for e, _, r in events)


def test_one_earlier_renewal_includes_one_feedback_read_and_paired_write():
    from attue.unified_continuation import RouteProgress
    from attue.unified_execution import ExecutionBudget
    from attue.unified_routes import UnifiedRoutePlanner
    from test_unified_routes import SCOPE, START, frame, goal, wait_for

    planner = UnifiedRoutePlanner(clock=lambda: 10.)
    planner.start()
    try:
        planner.submit(goal(), frame(), session_id="run", epoch=SCOPE, pose=START)
        wait_for(lambda: planner.latest() is not None)
        route = planner.latest()
        # Raw solve + next control tick leaves 50 ms before braking, less
        # than the observed 47 ms status read and 55 ms complete write.
        seconds = planner._delivery_horizon + .050
        budget = ExecutionBudget(.2, 0., .02, 0., seconds)
        p = RouteProgress(route, START, 0, 0., 10., .1, 0., 8., 60.,
                          (.1, 0., 8.), ('run', SCOPE), budget)
        planner.set_motion(p)
        assert planner._global_replan == 0
        for _ in range(4):
            planner.set_motion(replace(p, execution_budget=replace(budget, serial_handoff_s=.047+.055)))
        assert planner._global_replan == 1
    finally:
        planner.close()
