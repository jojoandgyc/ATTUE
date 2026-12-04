"""A proven coasting trajectory can preserve the map without preserving motion authority."""
from types import SimpleNamespace
from unittest.mock import patch
import threading

import pytest

from attue.live_sensor import LiveSensorHub, Person, SensorBatch
from attue.unified_motor import UnifiedExecutor
from attue.unified_session import UnifiedNavigation
from test_unified_execution import Axle
from test_unified_pipeline import Intent, Wire


def test_verified_stop_retires_command_and_target_but_keeps_measured_map(tmp_path):
    t = [10.]
    clock = lambda: t[0]
    hub = LiveSensorHub({}, clock, ir_stop_enabled=False)
    hub._epoch(1)
    hub.operator(None)
    events = []
    log = SimpleNamespace(emit=lambda kind, **data: events.append((kind, data)))
    model = Axle()
    mount = dict(camera_x_m=1., camera_y_m=0., camera_height_m=.93,
                 pitch_down_deg=5., roll_indicator_deg=0.)
    nav = UnifiedNavigation(hub, mount, log, tmp_path,
                            wheel_model=model, scene_archive=False, clock=clock)
    wire = Wire(clock)
    cfg = SimpleNamespace(max_rpm=60, acceleration_rpm_s=100, deceleration_rpm_s=100)
    motor = UnifiedExecutor(wire, model, cfg, nav, log, threading.Event(), Intent, None, clock=clock)
    def step():
        batch = SensorBatch((), (), (), hub.take_motion()[1])
        with patch.object(nav.frontend, "poll", return_value=batch):
            nav.step()
    def feedback(at, left, right):
        return dict(timestamp=at, left_rpm=left, right_rpm=right)
    step()
    nav.feedback(feedback(10., -8, 7))
    owner = (1, 2, 3)
    hub._target_head = (99, 10., owner)
    assert nav.world.observe(Person(99,1,10.,10.,owner,(3.,0.),"measured",(),10.,10.))
    old_session, epoch, _ = nav.motion_scope(10.)
    route = SimpleNamespace(revision=186, session_id=old_session, epoch=epoch)
    # Rounded encoder sequence from the 14:20 run, including its 172 ms read gap.
    moving = [(0.144,-7,6), (.316,-8,4), (.425,-8,2), (.538,-9,1), (.607,-9,0),
              (.677,-9,0), (.745,-9,-1), (.828,-9,-1), (.894,-8,-1), (.960,-7,-1),
              (1.027,-6,0), (1.090,-5,0), (1.162,-4,0), (1.226,-4,0), (1.296,-3,0),
              (1.362,-2,0), (1.427,-1,0)]
    hub.verified_rollback_history(tuple(feedback(10.+dt,l,r) for dt,l,r in moving))
    zeros = (feedback(11.496,0,0), feedback(11.567,0,0))
    t[0] = 11.569
    motor.confirm_partial_stop(route, 10.04, t[0], zeros)
    assert motor.last_pair == (0,0) and motor._acknowledged_route is None
    assert [row[1:3] for row in motor.history] == [(0.,0.), (0.,0.)]
    assert nav.motion_scope(t[0])[0] != old_session
    step()
    assert nav.world.epoch == epoch and nav.world.metric_owner is None
    assert nav.world.pose_at(t[0])[2] > .20
    assert nav.world.pose_at(10., epoch=epoch) == (0.,0.,0.)
    proof = next(data for kind,data in events if kind == "attue_partial_resume_floor")
    assert proof["coordinates_retained"]
    assert not wire.sent
    # A subsequent ordinary motor fault still invalidates the physical frame.
    nav.invalidate_wheels(11.6)
    t[0] = 11.61
    step()
    assert nav.world.epoch != epoch and nav.world.pose_at(10.) is None


@pytest.mark.parametrize("kind", ["gap", "out_of_range", "unordered", "prior_epoch", "nonzero_end",
                                 "unaccepted", "stale_end"])
def test_bad_stop_evidence_cannot_partially_append_wheels(kind):
    from attue.unified_world import UnifiedWorld
    world = UnifiedWorld(Axle())
    world.set_generation(1)
    world.update_wheels(((10., 12., 12., True),))
    epoch = world.epoch
    rows = [(10.1, 8., 7., True), (10.2, 0., 0., True), (10.3, 0., 0., True)]
    if kind == "gap":
        rows[1:] = [(10.5, 0., 0., True), (10.6, 0., 0., True)]
    if kind == "out_of_range":
        rows[0] = (10.1, -320., 20., True)
    if kind == "unordered":
        rows[1] = (10.08, 0., 0., True)
    if kind == "unaccepted":
        rows[0] = (10.1, 0., 0., False)
    if kind == "nonzero_end":
        rows[-1] = (10.3, 0., 2., True)
    assert not world.integrate_guarded_stop((1,4) if kind=="prior_epoch" else epoch,
        10.04, rows[-1][0] + (.2 if kind=="stale_end" else .001), rows, 70.)
    assert world.epoch == epoch and not world.has_pose_at(10.21,epoch)
