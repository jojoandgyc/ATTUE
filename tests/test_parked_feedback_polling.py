from types import SimpleNamespace

import pytest

from attue.live_board import clocked_loop
from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute
from attue.unified_motor import UnifiedExecutor
from test_live_board import Cancel, Clock, Recovering
from test_unified_execution import Axle
from test_unified_pipeline import Intent


def rig(clock, *, read_time=.01):
    reads = []
    commands = []
    logs = []
    state = SimpleNamespace(gate='gesture_waiting', offered=None, error=None)
    state.motion_scope = lambda now: ('s', (1, 0), state.gate)
    state.routes = SimpleNamespace(latest=lambda: state.offered,
                                   set_motion=lambda *args, **kw: None)
    state.world = SimpleNamespace(epoch=(1, 0), pose_at=lambda now: (0.,0.,0.))
    state.feedback = lambda row: None

    def read():
        reads.append(clock())
        clock.wait(read_time)
        return dict(timestamp=clock(), left_rpm=0., right_rpm=0.)

    def write(intent):
        commands.append(intent)
        return dict(dispatched=True, acknowledged=True, kind='stop')

    motor = SimpleNamespace(feedback=read, write=write, parking_active=False,
                            set_gesture_paused=lambda value: None, communication_fault=None,
                            feedback_recovery_active=False)
    config = SimpleNamespace(max_rpm=24, acceleration_rpm_s=100, deceleration_rpm_s=60)
    log = SimpleNamespace(emit=lambda event, **row: logs.append((event, row)))
    control = UnifiedExecutor(motor, Axle(), config, state, log, clock, Intent, None, clock=clock)
    return control, reads, logs


def drive_loop(control, period):
    sensors = SimpleNamespace(done=SimpleNamespace(is_set=lambda: False),
                              hub=SimpleNamespace(gesture_paused=lambda: False))
    clocked_loop(control, sensors, control.stop, SimpleNamespace(feedback=Recovering, cancel=Cancel),
                 control.log, duration=period, clock=control.clock)


def test_parked_cadence_reduces_reads_and_checks_controls_at_50ms():
    def run(disable):
        clock = Clock()
        control, reads, logs = rig(clock)
        if disable:
            control.steady_stop_for_polling = lambda now: False
        drive_loop(control, 1.5)
        ticks = [row['t'] for event, row in logs if event == 'attue_tick']
        return reads, ticks
    slow, slow_ticks = run(False)
    fast, fast_ticks = run(True)
    assert len(slow) < len(fast)
    assert slow[:3] == pytest.approx(fast[:3])
    assert max(b-a for a, b in zip(slow, slow[1:])) <= .151
    assert max(b-a for a, b in zip(slow, slow[1:])) >= .14
    assert len(slow_ticks) == len(fast_ticks)
    assert max(b-a for a, b in zip(slow_ticks, slow_ticks[1:])) <= .061


@pytest.mark.parametrize('change', ['one_sample', 'wheel_moved', 'new_stop', 'motion_requested',
                                    'new_route', 'recent_gap', 'parking_active', 'recovery'])
def test_parked_schedule_needs_current_hold_and_confirmed_double_zero(change):
    clock = Clock()
    control, _, _ = rig(clock)
    clock.t = 1.7
    control.state.gate = None
    control.history.append((1.69, 0., 0., True))
    control.tick()
    assert control.last_hazard == 'awaiting_route'
    clock.t = 2.
    control.history.clear()
    control.history.extend([(1.88, 0., 0., True), (1.99, 0., 0., True)])
    assert control.steady_stop_for_polling(clock())
    if change == 'one_sample':
        control.history.popleft()
    if change == 'wheel_moved':
        control.history[-1] = (1.99, 1., 0., True)
    if change == 'new_stop':
        control.last_write = 1.90
    if change == 'motion_requested':
        control.last_hazard = 'tracking'
    if change == 'new_route':
        control.state.offered = object()
    if change == 'recent_gap':
        control._wheel_gap = (('s', (1, 0)), 1.70)
    if change == 'parking_active':
        control.motor.parking_active = True
    if change == 'recovery':
        control._motor_recovery_hold = True
    assert not control.steady_stop_for_polling(clock())


def test_new_route_while_parked_reads_and_writes_on_first_control_opportunity():
    clock = Clock()
    ctl, reads, logs = rig(clock)
    ctl.state.gate = None
    ctl.state.routes.executing = lambda revision: None
    route = GlobalRoute('s', (1, 0), 1, 1, Pose(0., 0., 0.), (Segment(.8, 0.),), 4.)
    published = clock() + .422
    wait = clock.wait

    def wake(seconds):
        if clock() < published <= clock() + seconds:
            ctl.state.offered = route
        wait(seconds)
    clock.wait = wake

    writes = []
    stop_write = ctl.motor.write
    def write(intent):
        if intent.stop:
            return stop_write(intent)
        ctl.guard(intent, pair_start=True)
        clock.wait(.003)
        ctl.guard(intent)
        clock.wait(.003)
        writes.append((intent.sequence, intent.left_rpm, intent.right_rpm, clock()))
        return dict(dispatched=True, acknowledged=True, kind='speed', completed_at=clock())

    ctl.motor.write = write
    drive_loop(ctl, .51)
    earlier = [t for t in reads if t < published]
    assert max(b-a for a, b in zip(earlier, earlier[1:])) >= .14
    first_new_read = next(t for t in reads if t >= published)
    assert first_new_read - earlier[-1] <= .101
    first_tick = next(r for n, r in logs if n == 'attue_tick' and r['t'] >= published)
    sequence, left, right, acknowledged = writes[0]
    assert sequence == first_tick['sequence'] and first_tick['execution_id'] == route.revision
    assert left > 0 and right > 0 and first_new_read < acknowledged
    assert acknowledged - published <= .05
