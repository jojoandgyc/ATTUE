"""Real wheel samples, odometry and planner exchange with an in-memory paired link."""
from dataclasses import replace
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from attue.live_board import LEGACY
from attue.live_control import WheelFeedbackRejected
from attue.live_sensor import LiveSensorHub
from attue.planner import Pose, Segment
from attue.unified_motor import UnifiedExecutor
from attue.unified_session import UnifiedNavigation
from test_live_board import Clock, Log
from test_perception import MOUNT
from test_unified_pipeline import Intent, Wire
from test_unified_routes import START, goal


class Bench:
    def __init__(self, tmp_path):
        with patch.object(sys, "path", [str(LEGACY), *sys.path]):
            from continuous_follow.navigation_runtime import WheelModel
        self.model = WheelModel(.816814, .5225, .5424, 300)
        self.clock = Clock()
        self.clock.t = 10.
        self.log = Log()
        hub = LiveSensorHub(MOUNT, self.clock, ir_stop_enabled=False)
        hub._epoch(1)
        hub.operator(None)
        self.nav = UnifiedNavigation(hub, MOUNT, self.log, tmp_path, wheel_model=self.model,
                                     scene_archive=False, clock=self.clock)
        self.nav.world.set_generation(1)
        self.routes = self.nav.routes
        self.routes.executing = Mock(wraps=self.routes.executing)
        self.wire = Wire(self.clock)
        self.wire.feedback = Mock()
        cfg = SimpleNamespace(max_rpm=300, acceleration_rpm_s=100, deceleration_rpm_s=60)
        self.ctl = UnifiedExecutor(self.wire, self.model, cfg, self.nav, self.log,
                                   self.clock, Intent, None, clock=self.clock)
        self.wire.executor = self.ctl

    def offer(self, distance=.8, deadline=11.2):
        session, epoch, hazard = self.nav.motion_scope(self.clock())
        assert hazard is None
        target = replace(goal(), epoch=epoch)
        self.routes.submit(target, None, session_id=session, epoch=epoch, pose=START)
        with self.routes._cv:
            assert self.routes._publish(self.routes._input, (Segment(distance, 0.),), START,
                                        "follow_station", deadline, 1)
        return self.routes.latest()

    def sample(self, stamp, pair, *, age=.005):
        self.clock.t = stamp + age
        self.wire.feedback.return_value = dict(timestamp=stamp, left_rpm=pair[0], right_rpm=pair[1])
        return self.ctl.feedback()

    def moving(self, deadline=11.2):
        route = self.offer(deadline=deadline)
        self.sample(10., (0., 0.))
        self.ctl.tick()
        assert any(self.ctl.last_pair) and self.routes._motion.route is route
        return route

    def assert_motion(self, stamp, pair, ack):
        progress = self.routes._motion
        assert progress is not None and progress.feedback_at == stamp
        assert progress.pose == Pose(*self.nav.world.pose_at(stamp, epoch=self.nav.world.epoch))
        assert progress.scope == self.nav.motion_scope(self.clock())[:2]
        assert (progress.velocity, progress.yaw_rate) == pytest.approx(self.model.motion(*pair))
        assert progress.peak_rpm == max(map(abs, pair))
        assert progress.acknowledged_motion == pytest.approx((*self.model.motion(*ack), max(map(abs, ack))))
        return progress

    def control_state(self):
        return (tuple(self.wire.sent), tuple(self.routes.executing.call_args_list),
                self.ctl.sequence, self.ctl.last_write)


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


def test_new_status_after_deferred_replacement_uses_measured_pose_and_last_paired_ack(bench):
    original = bench.moving()
    ack = bench.ctl.last_pair
    bench.sample(10.060, (8., 8.))
    offer = bench.offer(distance=.55)
    assert offer.revision > original.revision
    bench.ctl.feedback_slot_at = bench.clock()
    with pytest.raises(RuntimeError, match="feedback_refresh_before_pair"):
        bench.ctl.tick(reserve_feedback=True)
    tracking = [row for event, row in bench.log.events if event == "attue_route_tracking"]
    assert tracking[-1]["revision"] == offer.revision
    before = bench.control_state()
    for stamp, measured in ((10.11, (7., 11.)), (10.16, (6., 8.))):
        assert bench.sample(stamp, measured, age=.025) == measured
        progress = bench.assert_motion(stamp, measured, ack)
        assert progress.route is original
        assert progress.segment == 0
        assert progress.fraction == pytest.approx(progress.pose.x / original.segments[0].distance)
        assert progress.execution_budget is not None
        assert progress.execution_budget.remaining_m == pytest.approx(original.segments[0].distance - progress.pose.x)
        assert progress.pose != Pose(*bench.nav.world.pose_at(bench.clock()))
        assert bench.control_state() == before


@pytest.mark.parametrize("map_read", ["same_knot", "later_knot", "pending_fault"])
def test_interpolated_or_extrapolated_coverage_cannot_substitute_for_the_wheel_knot(bench, map_read):
    route = bench.moving()
    before, ack = bench.control_state(), bench.ctl.last_pair
    bench.sample(10.03, (8., 8.))
    stamp, pair = 10.07, (9., 7.)
    epoch = bench.nav.world.epoch
    if map_read == "pending_fault":
        # Navigation waits for the map thread to apply this fault. The old
        # odometry can still extrapolate to the incoming timestamp.
        bench.nav.invalidate_wheels(10.04)
    else:
        knot = stamp if map_read == "same_knot" else stamp + .01
        bench.nav.world.update_wheels(((knot, *pair, True),))
    assert bench.nav.world.has_pose_at(stamp, epoch)
    bench.sample(stamp, pair)
    if map_read == "same_knot":
        p = bench.assert_motion(stamp, pair, ack)
        assert p.route is route and p.fraction > 0.
        assert p.execution_budget.remaining_m == pytest.approx(route.segments[0].distance - p.pose.x)
    else:
        assert bench.routes._motion is None or bench.routes._motion.feedback_at != stamp
    assert bench.control_state() == before


def test_restricting_offer_detaches_geometry_and_keeps_the_actual_ack_before_stop(bench):
    original = bench.moving()
    before, ack = bench.control_state(), bench.ctl.last_pair
    with bench.routes._cv:
        assert bench.routes._publish(bench.routes._input, (), START, "near_route_obstructed",
                                     bench.clock(), 2, restrict=True)
    assert bench.routes.execution_deadline(original) < bench.clock()
    bench.sample(10.04, (11., 8.))
    p = bench.assert_motion(10.04, (11., 8.), ack)
    assert p.route is None and p.execution_budget is None
    assert bench.control_state() == before


def test_rate_limited_tick_cannot_reattach_expired_acknowledged_geometry(bench):
    first = bench.moving(deadline=10.35)
    ack = bench.ctl.last_pair
    bench.sample(10.15, (6., 6.))
    replacement = bench.offer(distance=.55)
    bench.sample(10.36, (7., 8.))
    assert bench.routes.execution_deadline(first) <= bench.clock() < bench.routes.execution_deadline(replacement)
    assert bench.assert_motion(10.36, (7., 8.), ack).route is None
    # Exercise the normal polling tick while the next SPEED slot is reserved.
    bench.ctl.speed_pair_not_before = bench.clock() + .015
    writes = tuple(bench.wire.sent)
    executing = tuple(bench.routes.executing.call_args_list)
    bench.ctl.tick()
    assert tuple(bench.wire.sent) == writes
    assert tuple(bench.routes.executing.call_args_list) == executing
    tracking = [row for event, row in bench.log.events if event == "attue_route_tracking"]
    assert tracking[-1]["revision"] == replacement.revision and any(tracking[-1]["requested_pair"])
    assert any(event == "attue_speed_pair_rate_limited" for event, _ in bench.log.events)
    progress = bench.routes._motion
    assert progress is not None and progress.route is None and progress.execution_budget is None
    assert progress.feedback_at == 10.36
    assert progress.acknowledged_motion == pytest.approx((*bench.model.motion(*ack), max(map(abs, ack))))


def test_off_route_sample_preserves_both_braking_motions_without_retiring_the_offer(bench):
    original = bench.moving()
    before = bench.control_state()
    ack = bench.ctl.last_pair
    bench.sample(10.05, (-160., 160.))
    bench.sample(10.20, (-4., 4.))
    progress = bench.assert_motion(10.20, (-4., 4.), ack)
    assert abs(progress.pose.yaw) > .5
    assert progress.route is None and progress.execution_budget is None
    assert bench.routes.latest() is original
    assert bench.control_state() == before


def test_stop_ack_outside_control_tick_publishes_measured_coast_then_measured_standstill(bench):
    bench.moving()
    # clocked_loop records the paired STOP after withdrawing an intent outside tick().
    bench.clock.t = 10.04
    ctl = bench.ctl
    stop = Intent(ctl.sequence + 1, "SEARCH", 0, 0, 0, bench.clock(), bench.clock()+.3,
                  "attue_pair_withdrawn", 0, 0., True)
    assert bench.wire.write(stop)["acknowledged"]
    ctl.sequence, ctl.last_pair, ctl.last_write = stop.sequence, (0, 0), bench.clock()
    before = bench.control_state()
    for stamp, pair in ((10.07, (6., 5.)), (10.12, (0., 0.))):
        bench.sample(stamp, pair)
        progress = bench.assert_motion(stamp, pair, (0, 0))
        assert progress.route is None and progress.execution_budget is None
        assert bench.control_state() == before


@pytest.mark.parametrize("fault,expected", [
    ("repeat", WheelFeedbackRejected), ("future", WheelFeedbackRejected),
    ("rpm", ValueError), ("read", OSError),
])
def test_rejected_or_failed_status_never_relabels_old_evidence(bench, fault, expected):
    bench.moving()
    before = bench.control_state()
    history = list(bench.ctl.history)
    if fault == "read":
        bench.wire.feedback.side_effect = OSError("status read failed")
    stamp, age = (10. if fault == "repeat" else 10.04), (-.01 if fault == "future" else .01)
    with pytest.raises(expected):
        bench.sample(stamp, (1000. if fault == "rpm" else 20., 9.), age=age)
    assert list(bench.ctl.history) == history
    assert bench.routes._motion is None or bench.routes._motion.feedback_at == history[-1][0]
    assert bench.control_state() == before


def test_odometry_reset_after_ingest_cannot_relabel_sample_into_another_frame(bench):
    original = bench.moving()
    bench.sample(10.05, (15., 15.))
    before = bench.control_state()
    ingest, publish = bench.nav.feedback, bench.routes.set_motion
    seen = []

    def rebase_after_sample(row):
        result = ingest(row)
        bench.nav.world.invalidate_motion(row["timestamp"])
        return result

    def observe_publication(progress, **options):
        if progress is not None:
            seen.append((progress, bench.nav.world.epoch))
        return publish(progress, **options)

    with patch.object(bench.nav, "feedback", rebase_after_sample), \
            patch.object(bench.routes, "set_motion", observe_publication):
        bench.sample(10.10, (10., 8.))
    assert bench.nav.world.epoch != original.epoch
    for progress, epoch_at_publication in seen:
        assert progress.scope[1] == epoch_at_publication == original.epoch
    assert bench.control_state() == before


@pytest.mark.parametrize("fence", ["unknown_ack", "stale", "recovery", "rebase", "pause"])
def test_feedback_does_not_renew_a_fenced_motion_revision(bench, fence):
    original = bench.moving()
    if fence == "unknown_ack":
        bench.ctl.last_pair = None
    elif fence == "recovery":
        bench.ctl.fence_motor_recovery(10.02)
    elif fence == "pause":
        bench.nav.hub.operator("gesture_paused")
    elif fence == "rebase":
        # The physical clocked sample is consumed after an intervening odometry reset.
        bench.nav.world.invalidate_motion(10.02)
    before = bench.control_state()
    bench.sample(10.04, (7., 6.), age=.151 if fence == "stale" else .005)
    progress = bench.routes._motion
    if progress is not None and progress.feedback_at == 10.04:
        assert fence == "rebase" and progress.route is None
        assert progress.scope[1] == bench.nav.world.epoch != original.epoch
    assert bench.control_state() == before
