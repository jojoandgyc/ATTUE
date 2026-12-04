"""CAP174, control tick 108. Recorded timing, in-memory RTU replies, no hardware."""
from types import SimpleNamespace

import pytest

from attue.live_board import LEGACY
from attue.planner import Pose, Segment
from attue.unified_execution import GlobalRoute, WheelCommand
from attue.unified_motor import UnifiedExecutor
from test_attue_known_partial_recovery import Driver, MotionIntent, MotionWriteCancelled, fixture, packet
from attue.pair_withdrawal import guarded_motion_check

STAMP = 34624.832135191
TICK = 34624.832489558
GUARD = 34624.832817966
UNTIL = 34625.407834602
READ = .026874957
STOP = 34624.497470596
FIVE = ((34622.161539, .0421), (34622.346016, .0188), (34622.480589, .0295),
        (34622.627471, .0814), (34624.342650, .154545074))


def board(monkeypatch, *, late_left=False):
    # Same byte-level guarded RTU/parser as the board; only the transport is a fake.
    monkeypatch.syspath_prepend(str(LEGACY/'tests/motor'))
    from test_motor_rtu import LEFT_ACK, RIGHT_ACK, setup as rtu
    from continuous_follow.navigation_runtime import WheelModel
    guard, serial, clock = rtu(RIGHT_ACK, b'' if late_left else LEFT_ACK)
    clock.now = GUARD
    serial.read_delay = .005
    monkeypatch.setattr('time.monotonic', clock)
    bench = fixture(reason=None)
    motor = bench.motor
    motor.backend._rtu_guard = guard
    motor.backend.driver = Driver(SimpleNamespace(
        write=lambda key, body: guard.transact(packet(body), 8)))
    motor._feedback_recovery_window_sec = 5.
    epoch = (1, 1)
    pose = (.0100292963, .0000091472, .0014385943)
    route = GlobalRoute('field', epoch, 35, 16, Pose(.0074364562, .0000088949, .0035082499),
                        (Segment(.3, -.0002325792),), UNTIL, source_cap=174)
    state = SimpleNamespace(routes=SimpleNamespace(latest=lambda: route, executing=lambda r: None,
        execution_deadline=lambda r: r.valid_until, set_motion=lambda *a, **kw: None),
        world=SimpleNamespace(epoch=epoch, pose_at=lambda t: pose),
        motion_scope=lambda t: ('field', epoch, None), error=None)
    ctl = UnifiedExecutor(motor, WheelModel(.816814, .5225, .5424, 300),
        SimpleNamespace(max_rpm=300, acceleration_rpm_s=100, deceleration_rpm_s=60), state,
        bench.trace, SimpleNamespace(is_set=lambda: False), MotionIntent, None, clock=clock)
    ctl.cancel_error = MotionWriteCancelled
    motor.motion_guard = lambda intent: guarded_motion_check(ctl, intent)
    motor.motion_pair_guard = lambda intent: guarded_motion_check(ctl, intent, pair_start=True)
    ctl.follower.route = route
    ctl.last_pair, ctl.last_write, ctl.sequence = (0, 0), STOP, 108
    ctl.history.append((STAMP, 1., 1., True))
    ctl._paired_write_samples.extend(FIVE)
    ctl.last_speed_pair_duration_s = FIVE[-1][1]
    ctl._recent_speed_span = (FIVE[-1][0], .06)
    ctl.last_feedback_read = STAMP, READ
    ctl.feedback_slot_at = 34624.905499687
    return ctl, guard, serial, clock


def prepare(ctl, until=UNTIL):
    command = WheelCommand(3, 3, 'tracking', 35, 'field', (1, 1), until)
    ctl._pending_command = ctl._prepare_start_slot(command, TICK, TICK)
    ctl.pending = ctl.follower.route
    ctl._pair_guard_passed = False
    return MotionIntent(108, 'FOLLOW', 1, 3, 3, TICK, TICK+.3, 'tracking', capture_id=174)


def test_recorded_slot_reaches_both_registers_and_leaves_time_for_feedback(monkeypatch):
    ctl, guard, serial, clock = board(monkeypatch)
    intent = prepare(ctl)
    assert ctl._bounded_start_until == pytest.approx(STAMP+.15-READ, abs=1e-8, rel=0.)
    ack = ctl.motor.write(intent)
    assert ack['acknowledged'] and ack['kind'] == 'speed'
    assert [r['register'] for r in ack['transactions']] == ['0x0041', '0x0045']
    assert all(r['speed_ack_deadline'] == ctl._bounded_start_until for r in ack['transactions'])
    done = ack['completed_at']
    assert done < ctl._bounded_start_until < UNTIL
    # Recorded post-STOP feedback was 1/1 while coasting. Below is an
    # explicitly simulated successor encoder snapshot, distinct from the ACK.
    words = [0]*20
    words[2], words[12] = 3, 3
    serial.responses.append(packet(bytes((1, 3, 40))+b''.join(w.to_bytes(2,'big') for w in words)))
    assert guard.read_stop_verification(1, 8, 20, READ) == words
    assert done < clock() < STAMP+.15
    assert serial.write_timeouts[1] < serial.write_timeouts[0] < .15


@pytest.mark.parametrize('failure', ['missing_ack', 'companion_quiet_deadline'])
def test_second_side_timeout_uses_remaining_absolute_budget_and_starts_recovery(monkeypatch, failure):
    from car_control_modular.mssd_motor import MotionWriteRecovering
    from continuous_follow.hardware import MotorFeedbackRecovering
    ctl, guard, serial, clock = board(monkeypatch, late_left=True)
    intent = prepare(ctl)
    unsent = failure == 'companion_quiet_deadline'
    if unsent:
        # CAP720: right ACK complete, ~10.15 ms left, scheduler wakes the
        # companion after 10.64 ms while waiting for frame separation.
        serial.responses.pop()  # no left request, no left response
        normal_write = serial.write
        def finish_right_near_deadline(data):
            written = normal_write(data)
            clock.now = ctl._bounded_start_until - .010151 - 2*serial.read_delay
            return written
        monkeypatch.setattr(serial, 'write', finish_right_near_deadline)
        monkeypatch.setattr(guard, '_sleep', lambda duration: clock.sleep(.010640))
    with pytest.raises(MotionWriteRecovering):
        ctl.motor.write(intent)
    expected = ctl._bounded_start_until + (.010640-.010151 if unsent else 0.)
    assert clock() == pytest.approx(expected, abs=1e-7, rel=0.)
    assert guard.rx_uncertain and ctl.motor.feedback_recovery_active
    assert ctl.motor.backend.last_speed_receipt is None
    assert len(serial.writes) == (1 if unsent else 2)
    if unsent:
        failed = guard.last_recovery['failed_transaction']
        assert failed['stage'] == 'quiet' and failed['tx_written'] == failed['read_calls'] == 0
        assert failed['paired_right_ack_sequence'] == failed['seq'] - 1
        assert guard.last_recovery['failure_mode'] == 'right_ack_left_unsent'
        monkeypatch.setattr(serial, 'write', normal_write)
        monkeypatch.setattr(guard, '_sleep', clock.sleep)
    # The STOP/recovery operations must have the native transaction budget.
    assert getattr(guard._speed_window, 'deadline', None) is None
    assert serial.timeout == .15 and serial.write_timeout is None
    normal_write = serial.write
    def recovery_response(request):
        if request[1] == 6:
            serial.responses.append(request)
        else:
            assert request[1] == 3
            size = 2*int.from_bytes(request[4:6], 'big')
            serial.responses.append(packet(bytes((1, 3, size))+bytes(size)))
        return normal_write(request)
    serial.write = recovery_response
    serial.read_delay = .0005
    for _ in range(100):
        clock.sleep(.020)
        try:
            recovered = ctl.motor.feedback()
        except MotorFeedbackRecovering:
            continue
        break
    else:
        pytest.fail("STOP and zero-wheel recovery did not finish")
    assert recovered['recovery']['outcome'] == 'recovered'
    assert recovered['recovery']['stop_acknowledged'] == ['right', 'left']
    assert recovered['recovery']['fence_completed'] and recovered['recovery']['zero_samples'] == 2
    assert len([p for p in serial.writes if p[1] == 16]) == (1 if unsent else 2)
    assert not guard.rx_uncertain and not ctl.motor.feedback_recovery_active
    assert recovered['left_rpm'] == recovered['right_rpm'] == 0
    assert ctl.motor.backend.last_speed_receipt is None


@pytest.mark.parametrize('case', ['untimed_transport','opposite_wheel','short_route','stale_sample'])
def test_no_bounded_write_with_unusable_evidence(monkeypatch, case):
    ctl, guard, serial, clock = board(monkeypatch)
    if case == 'untimed_transport':
        guard._write_timeout_owner = None
    if case == 'opposite_wheel':
        ctl.history[-1] = (STAMP, -1., 1., True)
    if case == 'stale_sample':
        ctl.history[-1] = (STAMP-.14, 0., 0., True)
        ctl.last_feedback_read = STAMP-.14, READ
    prepare(ctl, TICK+.09 if case == 'short_route' else UNTIL)
    if case in ('short_route','untimed_transport'):
        with pytest.raises(MotionWriteCancelled, match='feedback_refresh_before_pair'):
            ctl._reserve_feedback_for_pair(GUARD)
    else:
        assert ctl._bounded_start_until is None
    assert not serial.writes


def test_clocked_executor_records_ack_and_schedules_next_read(monkeypatch):
    ctl, guard, serial, clock = board(monkeypatch)
    route = ctl.follower.route
    pose = Pose(*ctl.state.world.pose_at(TICK))
    ctl.follower.tick(route, session_id='field', epoch=(1, 1), pose=pose,
                      measured_pair=(1., 1.), now=34624.804970325)
    ctl.follower.sync_acknowledged_pair((0, 0))
    ctl.sequence = 107
    ctl.tick(reserve_feedback=True)
    ack = next(row for kind, row in ctl.log.rows if kind == 'attue_write')
    assert ack['sequence'] == 108 and (ack['left_rpm'], ack['right_rpm']) == (3, 3)
    assert ack['receipt']['acknowledged']
    assert ctl.feedback_slot_at <= clock() and ctl._bounded_start_until is None
    assert ack['receipt']['completed_at'] < STAMP+.15-READ
