"""The path cursor, the last paired command and fresh wheel measurements have different lifetimes."""
from dataclasses import replace
from types import SimpleNamespace
import threading

import pytest

from attue.planner import Pose, Segment
from attue.unified_motor import UnifiedExecutor
from attue.unified_routes import UnifiedRoutePlanner
from test_unified_execution import Axle
from test_unified_pipeline import Intent
from test_unified_routes import START, SCOPE, goal


class ResumeBench:
    def __init__(self):
        self.now = 10.
        self.pose = (.08, 0., 0.)
        self.hazard = None
        self.epoch = SCOPE
        self.session = 'run'
        self.requests = []
        self.before_companion = None
        self.events = []
        self.trace = lambda event, **kw: self.events.append((event, kw))
        self.planner = UnifiedRoutePlanner(clock=lambda: self.now, trace=self.trace)
        self.goal = goal(xy=(.85, 0.))
        self.planner.submit(self.goal, None, session_id='run', epoch=SCOPE, pose=START)
        self.route = self.publish()
        self.world = SimpleNamespace(epoch=SCOPE, pose_at=lambda _now: self.pose)
        state = SimpleNamespace(routes=self.planner, world=self.world,
                                motion_scope=lambda t: (self.session, self.epoch, self.hazard))
        config = SimpleNamespace(max_rpm=24, acceleration_rpm_s=100, deceleration_rpm_s=60)
        self.executor = UnifiedExecutor(SimpleNamespace(write=self.write), Axle(), config, state,
                                        SimpleNamespace(emit=self.trace), threading.Event(),
                                        Intent, None, clock=lambda: self.now)
        self.tick(10., (2., 2.))
        assert self.executor._acknowledged_route is self.route

    def publish(self, *, restrict=False, legs=(Segment(.8, 0.),), start=START):
        with self.planner._cv:
            self.planner._publish(self.planner._input, legs, start, 'measured_route_limit' if restrict else 'follow_station',
                                  self.goal.valid_until, 0, restrict=restrict)
        return self.planner.latest()

    def write(self, intent):
        if not intent.stop:
            self.executor.guard(intent, pair_start=True)
            if self.before_companion:
                self.before_companion()
            self.executor.guard(intent)
        self.requests.append(intent)
        return dict(acknowledged=True, dispatched=True, kind='stop' if intent.stop else 'speed')

    def tick(self, at, wheels=None, forced=None):
        self.now = at
        if wheels is not None:
            self.executor.history.append((at-.001, *wheels, True))
        self.executor.tick(force_hold_reason=forced)

    def pause(self):
        self.tick(10.16, forced='wheel_history_gap')
        assert self.requests[-1].stop
        assert self.executor._acknowledged_route is None
        assert self.executor.follower.route is None

    def last_command(self):
        return next(r for k, r in reversed(self.events) if k=='attue_tick')


def test_brief_feedback_pause_reuses_same_acknowledged_leg_after_coasting():
    b=ResumeBench()
    original_fraction=b.executor._last_command.segment_fraction
    b.pause()
    b.tick(10.176)  # no new sample, no authority to move
    assert b.last_command()['left_rpm']==0
    b.pose=(.12, 0., 0.)
    b.tick(10.2,(8.,8.))
    assert b.last_command()['execution_id']==b.route.revision
    assert 0 < b.requests[-1].left_rpm <= 5 and b.requests[-1].left_rpm==b.requests[-1].right_rpm
    assert b.executor._last_command.segment_fraction > original_fraction
    assert b.executor._acknowledged_route is b.route


@pytest.mark.parametrize('change',['off_path','behind_cursor','past_end','opposing','expiry','brake_time',
                                   'pending_obstacle','goal_changed','goal_reached','goal_removed',
                                   'epoch','paused','partial_recovery'])
def test_interrupted_route_needs_live_geometry_goal_and_authority(change):
    b=ResumeBench()
    b.pause()
    at=10.22
    wheels=(5.,5.)
    if change=='off_path': b.pose=(.12,.35,0.)
    if change=='behind_cursor': b.pose=(.01,0.,0.)
    if change=='past_end': b.pose=(.83,0.,0.)
    if change=='opposing': wheels=(-14.,-14.)
    if change=='expiry': at=b.goal.valid_until+.01
    if change=='brake_time': at=b.goal.valid_until-.12
    if change=='pending_obstacle': b.planner._obstruction=(('run',SCOPE),object(),START)
    if change in ('goal_changed','goal_reached','goal_removed'):
        new=replace(b.goal,identity=(2,2,3)) if change=='goal_changed' else None
        if change=='goal_reached': new=replace(b.goal,evidence_at=10.17,station_xy=b.pose[:2])
        b.planner.submit(new,None,session_id='run',epoch=SCOPE,pose=Pose(*b.pose))
    if change=='epoch':
        b.epoch=(2,1); b.world.epoch=b.epoch
    if change=='paused':
        b.hazard='gesture_paused'; b.tick(10.18,(0.,0.)); b.hazard=None
    if change=='partial_recovery': b.executor._clear('guarded_partial_recovered')
    b.tick(at,wheels)
    assert b.last_command()['left_rpm']==0 and b.last_command()['right_rpm']==0
    assert b.executor._acknowledged_route is None


def test_new_offer_during_measurement_pause_can_take_over():
    b=ResumeBench(); b.pause()
    newer=b.publish(legs=(Segment(.65,.012),))
    b.tick(10.22,(0.,0.))
    assert not b.requests[-1].stop and b.executor._acknowledged_route is newer


def test_obstacle_during_recovered_pair_still_cancels_the_companion():
    b=ResumeBench(); b.pause()
    b.before_companion=lambda: b.publish(legs=(),restrict=True)
    with pytest.raises(RuntimeError,match='new_action_revoked_pair'):
        b.tick(10.22,(2.,2.))
    assert b.executor._acknowledged_route is None


def test_later_ordinary_offer_between_sides_allows_compatible_rejoin_to_finish():
    b=ResumeBench(); b.pause()
    b.before_companion=lambda: b.publish(legs=(Segment(.65,.012),))
    b.tick(10.22,(2.,2.))
    assert b.executor._acknowledged_route is b.route
    assert any(k=='attue_feedback_path_resumed' for k,_ in b.events)


def test_changed_identity_between_sides_cancels_resumed_pair():
    b=ResumeBench(); b.pause()
    newer=replace(b.goal,identity=(2,2,3))
    b.before_companion=lambda: b.planner.submit(newer,None,session_id='run',epoch=SCOPE,pose=Pose(*b.pose))
    with pytest.raises(RuntimeError,match='new_action_revoked_pair'):
        b.tick(10.22,(2.,2.))
    assert b.executor._acknowledged_route is None


def test_first_rejoin_deferred_on_wire_cannot_restart_behind_the_measured_cursor():
    b=ResumeBench(); b.pause()
    b.pose=(.17,0.,0.)
    b.executor.speed_pair_not_before=10.5
    b.tick(10.22,(2.,2.))
    assert b.last_command()['left_rpm']>0
    assert b.requests[-1].stop and b.executor._acknowledged_route is None
    b.pose=(.10,0.,0.)
    b.tick(10.52,(0.,0.))
    assert b.last_command()['left_rpm']==b.last_command()['right_rpm']==0
    assert b.executor._acknowledged_route is None


def test_exhausted_time_for_measured_coast_remains_parked():
    b=ResumeBench(); b.pause()
    b.tick(b.route.valid_until-.5,(27.,24.))
    assert b.last_command()['left_rpm']==b.last_command()['right_rpm']==0
    b.tick(b.route.valid_until-.36,(5.,5.))
    assert b.executor._acknowledged_route is b.route

def test_unreachable_ordinary_offer_during_pause_keeps_the_valid_acknowledged_leg():
    bench = ResumeBench()
    bench.pause()
    newer = bench.publish(start=Pose(2., 1., 0.))
    bench.tick(10.22, (5., 5.))
    assert bench.planner.latest() is newer
    assert bench.executor._acknowledged_route is bench.route
    assert not bench.requests[-1].stop


def test_restricted_unreachable_successor_cannot_fall_back_to_old_leg():
    bench = ResumeBench()
    bench.pause()
    bench.publish(start=Pose(2., 1., 0.), restrict=True)
    bench.tick(10.22, (5., 5.))
    assert bench.executor._acknowledged_route is None
    assert bench.requests[-1].stop


def test_second_gap_before_paired_write_preserves_cursor_and_original_deadline():
    bench = ResumeBench()
    deadline = bench.executor.follower._deadline
    bench.pause()
    bench.executor.speed_pair_not_before = 10.5
    bench.pose = (.16, 0., 0.)
    bench.tick(10.22, (2., 2.))
    assert bench.executor._acknowledged_route is None
    bench.tick(10.40, forced="wheel_history_gap")
    bench.pose = (.18, 0., 0.)
    bench.tick(10.51, (1., 1.))
    assert bench.executor._acknowledged_route is bench.route
    assert bench.executor._last_command.valid_until <= deadline
