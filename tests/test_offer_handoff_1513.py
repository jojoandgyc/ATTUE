"""A same-path replacement must be able to move before retiring a usable active arc."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import threading

import pytest

from attue.live_board import LEGACY
from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute, RouteFollower
from attue.unified_motor import UnifiedExecutor
from test_unified_pipeline import Wire, Intent


A = GlobalRoute('run', (1, 1), 47, 47, Pose(1.7212592343, -.1131283594, -.0699497269),
                (Segment(.3429604961, .0464820467),), 12317.514256992, restriction_revision=32,
                source_cap=565, target_session=1, goal_generation=2)
B = replace(A, revision=49, start=Pose(1.778879734, -.117117154, -.0699643995),
            segments=(Segment(.2953372719, .0447416285),), source_cap=572)
T = 12317.413517981
POSE = Pose(1.8161165013, -.1300564329, -.0718139106)
OLD_UNTIL = 12317.715142141


def board_model():
    with patch.object(sys, "path", [str(LEGACY), *sys.path]):
        from continuous_follow.navigation_runtime import WheelModel
    return WheelModel(.816814, .5225, .5424, 300)


def field_tick(follower, route, t, position, measured, deadlines, acknowledged):
    return follower.tick(route, session_id=A.session_id, epoch=A.epoch, now=t, pose=position,
                         measured_pair=measured, execution_deadline=lambda r: deadlines[r.revision],
                         acknowledged_route=acknowledged)


def prime(follower):
    for t, pose, wheels in (
            (12317.11388846, Pose(1.733877358, -.114004846, -.068940083), (20, 20)),
            (12317.257045367, Pose(1.772676397, -.116684505, -.06929914), (20, 19))):
        field_tick(follower, A, t, pose, wheels, {47: OLD_UNTIL}, A)
        follower.sync_acknowledged_pair((16, 17))  # #301 ACK, #302 yielded to feedback


def test_303_existing_ack_is_used_until_a_replacement_can_move():
    now, offer, deadlines = [T], [B], {47: OLD_UNTIL, 49: B.valid_until}
    routes = SimpleNamespace(latest=lambda: offer[0], execution_deadline=lambda r: deadlines[r.revision],
                             executing=Mock(), set_motion=Mock())
    world = SimpleNamespace(epoch=A.epoch, pose_at=lambda t: (POSE.x, POSE.y, POSE.yaw))
    clock = lambda: now[0]
    wire = Wire(clock)
    ctl = UnifiedExecutor(wire, board_model(), SimpleNamespace(max_rpm=300, acceleration_rpm_s=100,
                          deceleration_rpm_s=60), SimpleNamespace(world=world, routes=routes,
                          motion_scope=lambda t: (A.session_id, A.epoch, None)), Mock(), threading.Event(),
                          Intent, None, clock=clock, pilot_rpm=24)
    prime(ctl.follower)
    wire.executor = ctl
    ctl._acknowledged_route = A
    ctl.sequence = 302
    ctl.last_pair = (16, 17)
    ctl.last_write = T - .25
    ctl.history.append((T - .02, 16., 16., True))
    ctl.tick()
    assert [(cmd.left_rpm, cmd.right_rpm, cmd.stop) for cmd in wire.sent] == [(10, 12, False)]
    routes.executing.assert_called_with(47)
    assert ctl._acknowledged_route is A
    # A new independent geometry/target check renews the same offered revision.
    now[0] += .065
    deadlines[49] = now[0] + .55
    ctl.history.append((now[0] - .01, 12., 12., True))
    ctl.tick()
    routes.executing.assert_called_with(49)
    assert ctl._acknowledged_route is B and len(wire.sent) == 2 and not wire.sent[-1].stop


@pytest.mark.parametrize("case", ["restricted", "arrived", "closer", "new_target", "sharp_turn",
                                  "lower_speed", "unacknowledged", "old_expired", "reverse_turn"])
def test_old_arc_cannot_override_a_stop_or_a_different_action(case):
    f = RouteFollower(board_model(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60)
    prime(f)
    offer, deadline, ack = B, OLD_UNTIL, A
    if case == "restricted":
        offer = replace(B, restriction_revision=B.revision)
    elif case == "arrived":
        offer = replace(B, segments=(), reason="following_distance")
    elif case == "closer":
        offer = replace(B, segments=(Segment(.17, .02),))
    elif case == "new_target":
        offer = replace(B, goal_generation=B.goal_generation+1)
    elif case == "sharp_turn":
        offer = replace(B, segments=(Segment(.32, .80),))
    elif case == "lower_speed":
        offer = replace(B, speed_limit_rpm=2)
    elif case == "unacknowledged":
        ack = None
    elif case == "old_expired":
        deadline = T - .01
    elif case == "reverse_turn":
        offer = replace(B, start=POSE, segments=(Segment(-.33, -.06),))
    cmd = field_tick(f, offer, T, POSE, (16, 16), {47:deadline, 49:B.valid_until}, ack)
    assert cmd.revision != 47 or cmd.reason in ("wheel_transition", "following_distance_braking")


def test_reverse_arcs_are_compared_in_the_direction_of_travel():
    f = RouteFollower(board_model(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60)
    a = replace(A, start=Pose(0, 0, 0), segments=(Segment(-.33, .04),))
    b = replace(a, revision=49, segments=(Segment(-.4, .048),))
    times = {47:T+1, 49:T+.1}
    field_tick(f, a, T-.05, a.start, (-9, -9), times, None)
    cmd = field_tick(f, b, T, a.start, (-9, -9), times, a)
    assert cmd.revision == 47 and max(cmd.left_rpm, cmd.right_rpm) < 0
