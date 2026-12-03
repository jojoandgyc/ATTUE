"""Fresh motor guards during concurrent map work, including the CAP779 field window."""
from dataclasses import replace
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute, WheelCommand
from attue.unified_motor import UnifiedExecutor
from test_unified_pipeline import Intent
from test_unified_world import make, wheel


def test_published_pose_availability_tracks_the_exact_wheel_interval():
    world = make(*(wheel(i*.01) for i in range(520)))
    epoch = world.epoch
    samples = [-1., .01, .08, .1, .21, 5.19, 5.34, 5.341, math.inf, math.nan]
    for t in samples:
        assert world.has_pose_at(t, epoch) == (world.pose_at(t, epoch=epoch) is not None)
    world.update_wheels([wheel(8.)])  # new wheel origin after a gap
    assert not world.has_pose_at(8., epoch)
    assert world.has_pose_at(8., world.epoch)
    world.invalidate_motion(8.01)
    assert not world.has_pose_at(8.01, world.epoch)
    world.set_generation(2)
    assert not world.has_pose_at(8.02, world.epoch)
    world.update_wheels([wheel(8.03), (8.04, 0., 0., False)])
    assert not world.has_pose_at(8.03, world.epoch)


# Field #403: route 106, wheel observation, write/next feedback budget, and
# time of attue_tick were recorded. No SPEED was actually transmitted here.
STAMP = 9903.028906057
BEFORE_WIRE = 9903.043340
ORIGINAL_RESERVE = .099312562
READ_MS = 26.721519
DEADLINE = 9903.505972618499


def field_guard():
    now = [BEFORE_WIRE]
    world = make(wheel(STAMP))
    route = GlobalRoute("field", world.epoch, 106, 10, Pose(0., 0., 0.),
                        (Segment(.30, 0.),), DEADLINE, source_cap=779)
    current = [route]
    state = SimpleNamespace(world=world, routes=SimpleNamespace(latest=lambda: current[0]),
                            motion_scope=lambda t: ("field", world.epoch, None))
    ctl = UnifiedExecutor(None, SimpleNamespace(max_rpm=300),
                          SimpleNamespace(max_rpm=300, acceleration_rpm_s=100, deceleration_rpm_s=60),
                          state, None, SimpleNamespace(is_set=lambda: False), None, None, clock=lambda: now[0])
    ctl.sequence = 403
    ctl.follower.route = route
    ctl._execution_deadline = lambda r: current[0].valid_until
    ctl._pending_command = WheelCommand(8, 8, "tracking", 106, "field", world.epoch, route.valid_until)
    ctl.last_pair = (0, 0)
    ctl.feedback_slot_at = 9903.110926729
    ctl.history.append((STAMP, 0., 0., True))
    ctl._startup_write_window = (STAMP, ORIGINAL_RESERVE, 9903.152184538)
    return ctl, world, current, now, SimpleNamespace(stop=False, sequence=403, expires_at=9903.337735)


def test_cap779_preflight_with_actual_elapsed_budget_still_rejects():
    ctl, _, _, now, intent = field_guard()
    now[0] = STAMP + .08409  # recorded in attue_pair_deferred at 7727
    with pytest.raises(RuntimeError, match="feedback_refresh_before_pair"):
        ctl.guard(intent, pair_start=True)


def test_cap779_an_unrelated_map_pose_read_cannot_spend_the_stationary_wire_slot():
    ctl, world, _, now, intent = field_guard()
    # Compare an injected 69 ms map-contention delay with the measured free
    # window. The log cannot attribute the real 69 ms to a particular lock.
    original = world.pose_at
    def delayed_pose(t):
        now[0] += .069
        return original(t)
    with patch.object(world, "pose_at", side_effect=delayed_pose) as expensive:
        with patch.object(world, "has_pose_at", None):
            with pytest.raises(RuntimeError, match="feedback_refresh_before_pair"):
                ctl.guard(intent, pair_start=True)
        now[0] = BEFORE_WIRE
        expensive.reset_mock()
        # Pinned driver order: first-side check, pair reservation, right,
        # companion check, left. Simulated timing only, same read reservation.
        ctl.guard(intent)
        ctl.guard(intent, pair_start=True)
        now[0] += .009
        ctl.guard(intent)
        expensive.assert_not_called()
    assert BEFORE_WIRE + ORIGINAL_RESERVE + READ_MS/1000 < STAMP + .15


@pytest.mark.parametrize("change, reason", [
    ("revoke", "new_action_revoked_pair"), ("rebase", "owner_or_camera_changed"),
    ("expiry", "localization_restarting"), ("pause", "gesture_paused"),
])
def test_companion_reads_current_authority_even_without_a_rejoin(change, reason):
    ctl, world, current, now, intent = field_guard()
    ctl.guard(intent, pair_start=True)
    if change == "revoke":
        current[0] = replace(current[0], revision=107, restriction_revision=107, segments=())
    elif change == "rebase":
        world.invalidate_motion(now[0])
    elif change == "expiry":
        now[0] = STAMP + .151
    else:
        ctl.state.motion_scope = lambda t: ("field", world.epoch, "gesture_paused")
    with pytest.raises(RuntimeError, match=reason):
        ctl.guard(intent)


def test_rejoining_always_reads_coordinates_and_checks_remaining_sweep():
    ctl, world, _, _, intent = field_guard()
    ctl.follower._rejoin_route = ctl.follower.route
    with patch.object(world, "pose_at", wraps=world.pose_at) as pose:
        with pytest.raises(RuntimeError, match="new_action_revoked_pair"):
            ctl.guard(intent)
        pose.assert_called_once()


def test_feedback_may_stay_fresh_while_map_pose_expires_during_final_scope_read():
    ctl, world, _, now, intent = field_guard()
    ctl.history.append((STAMP + .11, 0., 0., True))
    now[0] = STAMP + .145
    calls = []
    def scope(_):
        if calls:
            now[0] += .010
        calls.append(now[0])
        return "field", world.epoch, None
    ctl.state.motion_scope = scope
    with pytest.raises(RuntimeError, match="localization_restarting"):
        ctl.guard(intent)


@pytest.mark.parametrize("case", ["uncontended", "map_busy", "late_before_driver"])
def test_cap779_actual_writer_reserves_before_entering_driver_and_requires_both_acks(case):
    ctl, world, current, now, _ = field_guard()
    ctl.sequence = 402
    ctl.intent_type = Intent
    ctl._speed_checks = []
    ctl.last_write = STAMP - .5
    log, sides, attempted = [], [], []
    ctl.motion_attempted = lambda: attempted.append(now[0])
    ctl.log = SimpleNamespace(emit=lambda event, **data: log.append((event, data)))
    def write(intent):
        ctl.guard(intent)
        ctl.guard(intent, pair_start=True)
        ctl._pair_guard_passed = True  # the pinned guarded_motion_check sets this
        # Actual SPEED transaction timings from the next successful pair,
        # #411 line 7910, translated onto #403. There is no actual #403 ACK.
        first = now[0]
        sides.append(("right", intent.right_rpm))
        now[0] += .004934873
        ctl.guard(intent)
        sides.append(("left", intent.left_rpm))
        now[0] = first + .010693974
        return dict(dispatched=True, acknowledged=True, kind="speed", completed_at=now[0])
    ctl.motor = SimpleNamespace(write=write)
    route = current[0]
    ticket = SimpleNamespace(execution_id=106, expires_at=DEADLINE)
    plan = SimpleNamespace(cap=779, map_stamp=STAMP, action="global_route",
                           target_id=(1,), exploration_token=None)
    def attempt():
        ctl._write_pair((8, 8), "tracking", 9903.037735162, ticket, route,
                        deferred=False, reserve_feedback=True, refresh_replacement=True,
                        force_hold_reason=None, previous_hazard="tracking", plan=plan)
    if case == "late_before_driver":
        now[0] = STAMP + .084090579  # observed deferral, cause of delay not recorded
        with pytest.raises(RuntimeError, match="feedback_refresh_before_pair"):
            attempt()
        assert sides == [] and attempted == []
        assert ctl._first_reservation_at == (403, now[0])
        assert ctl._speed_checks == [] and ctl.last_pair == (0, 0)
        return
    delayed = world.pose_at
    def blocked_pose(t):
        now[0] += .069 if case == "map_busy" else 0.
        return delayed(t)
    with patch.object(world, "pose_at", side_effect=blocked_pose) as interpolation:
        attempt()
        interpolation.assert_not_called()
    assert ctl.last_pair == (8, 8) and sides == [("right", 8), ("left", 8)]
    assert ctl._first_reservation_at == (403, BEFORE_WIRE)
    assert attempted == [BEFORE_WIRE] and ctl._driver_entered_at == BEFORE_WIRE
    assert [c["phase"] for c in ctl._speed_checks] == ["before_pair", "pair_start", "companion"]
    ack = next(r for e, r in log if e == "attue_write")
    assert ack["sequence"] == 403 and ack["receipt"]["acknowledged"]
    assert ack["receipt"]["completed_at"] == pytest.approx(BEFORE_WIRE + .010693974, abs=1e-8, rel=0)
