"""A route and a real encoder sample can share an epoch across a short interval
without sharing a sufficiently accurate relative pose for a given manoeuvre.
"""
import math
from dataclasses import replace

import pytest

from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute, RouteFollower
from test_feedback_path_resume import ResumeBench
from test_unified_execution import Axle


def test_route_budget_reserves_uncertain_translation_and_turn():
    route = GlobalRoute("run", (1, 0), 1, 1, Pose(0., 0., 0.),
                        (Segment(1., .1),), 14., source_stamp=10.)
    follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60,
                             gap_pose_error=lambda epoch, reference: .04)
    cmd = follower.tick(route, session_id="run", epoch=route.epoch, pose=route.start,
                        measured_pair=(2, 2), now=10.)
    assert cmd.left_rpm > 0 and cmd.right_rpm > 0
    nominal = follower.execution_budget((2, 2), (2, 2))
    bounded = follower.execution_budget((2, 2), (2, 2), pose_error=.04)
    assert bounded.remaining_m == pytest.approx(nominal.remaining_m - .04)
    assert bounded.remaining_rad < nominal.remaining_rad
    assert bounded.seconds_to_brake < nominal.seconds_to_brake


@pytest.mark.parametrize("position,uncertainty,continues", [
    ((.22, .01, 0.), .035, True),
    ((.22, .035, 0.), .075, False),
    ((.77, 0., 0.), .045, False),
    ((.22, 0., 0.), math.inf, False),
])
def test_feedback_pause_rejoins_only_inside_remaining_swept_space(position, uncertainty, continues):
    b = ResumeBench()
    b.pause()
    b.pose = position
    b.executor.follower._gap_pose_error = lambda epoch, reference: uncertainty
    b.tick(10.2, (4., 4.))
    assert bool(b.last_command()["left_rpm"]) is continues
    assert (b.executor._acknowledged_route is b.route) is continues


def test_fresh_local_geometry_can_join_when_pre_gap_route_cannot():
    from attue.swept_geometry import MEASURED_BODY

    limits = []

    def error(epoch, reference):
        limits.append((epoch, reference))
        return .09 if reference < 10.2 else 0.

    route = GlobalRoute("run", (1, 0), 1, 1, Pose(0., 0., 0.),
                        (Segment(0., .8),), 14., source_stamp=10.18, pose_reference_at=9.8)
    follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60,
                             gap_pose_error=error)
    pose = Pose(0., 0., .8 - .045 / MEASURED_BODY.radius)
    def tick(offer, now):
        return follower.tick(offer, session_id="run", epoch=route.epoch, pose=pose,
                             measured_pair=(-2., 2.), now=now)

    old = tick(route, 10.32)
    assert not any((old.left_rpm, old.right_rpm))
    # New map and person are both placed from post-gap data.
    fresh = replace(route, revision=2, start=pose, map_revision=2, pose_reference_at=10.21)
    new = tick(fresh, 10.36)
    assert new.left_rpm < 0 < new.right_rpm and new.revision == fresh.revision
    assert (route.epoch, 9.8) in limits and (route.epoch, 10.21) in limits


def test_companion_rechecks_if_a_gap_appears_between_write_checks():
    b = ResumeBench()
    b.pose = (.12, .025, 0.)
    error = [0.]
    b.executor.follower._gap_pose_error = lambda epoch, reference: error[0]
    b.before_companion = lambda: error.__setitem__(0, .08)
    with pytest.raises(RuntimeError, match="new_action_revoked_pair"):
        b.tick(10.08, (4., 4.))


def test_old_route_outside_error_budget_wakes_replanning_once():
    b = ResumeBench()
    requested = b.planner._global_replan
    b.executor.follower._gap_pose_error = lambda epoch, reference: .15
    b.tick(10.08, (4., 4.))
    assert b.last_command()["reason"] == "wheel_gap_pose_uncertain"
    assert b.planner._global_replan == requested + 1
    b.tick(10.13, (0., 0.))
    assert b.planner._global_replan == requested + 1


@pytest.mark.parametrize("next_segment,continues", [
    (Segment(.5, 0.), True),
    (Segment(0., .3), False),
    (Segment(-.5, 0.), False),
])
def test_gap_envelope_can_cross_waypoint_on_same_checked_line(next_segment, continues):
    route = GlobalRoute("run", (1, 0), 1, 1, Pose(0., 0., 0.),
                        (Segment(.3, 0.), next_segment), 14.)
    follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60,
                             gap_pose_error=lambda epoch, reference: .035)
    command = follower.tick(route, session_id="run", epoch=route.epoch, now=10.,
                            pose=Pose(.28, 0., 0.), measured_pair=(4., 4.))
    assert bool(command.left_rpm) is continues


def test_decelerating_measured_wheels_can_retry_same_join_without_pose_update():
    route = GlobalRoute("run", (1, 0), 1, 1, Pose(0., 0., 0.),
                        (Segment(.32, 0.),), 14.)
    follower = RouteFollower(Axle(), max_rpm=24, accel_rpm_s=100, brake_rpm_s=60,
                             gap_pose_error=lambda epoch, reference: .035)
    arguments = dict(session_id="run", epoch=route.epoch, pose=Pose(.22, 0., 0.))
    first = follower.tick(route, now=10., measured_pair=(22., 22.), **arguments)
    assert not any((first.left_rpm, first.right_rpm))
    next_command = follower.tick(route, now=10.05, measured_pair=(2., 2.), **arguments)
    assert next_command.left_rpm > 0 and next_command.revision == route.revision
