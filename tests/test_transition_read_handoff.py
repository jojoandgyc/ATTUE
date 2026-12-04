"""13:13 run, four real wheel-transition decisions. Only the RTU transport is simulated."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from attue.planner import Pose, Segment
from attue.unified_execution import WheelCommand
from test_attue_known_partial_recovery import MotionWriteCancelled, packet
from test_bounded_start_2125 import board

# Guard clock, feedback age and recent maximum read, last wire span, pacing delay,
# route start / arc / pose, measured / acknowledged / requested wheels, route time left.
CASES = [
    (5075.106930, .018667, .036378, .015303, .041342, (.668305,-.117215,-.368305),
     (0.,-.636011), (.665609,-.116157,-.380062), (0.,-3.), (3,-3), (2,-2), .528082),
    (5124.901077, .078264, .031313, .019947, 0., (6.340636,-.667239,.064469),
     (0.,.209440), (6.345031,-.668351,.064986), (0.,2.), (-6,6), (-3,3), .359178),
    (5141.467775, .089339, .036126, .029124, 0., (.531967,-.069962,.571313),
     (.193763,.338626), (.531735,-.070559,.596766), (-1.,2.), (4,11), (3,8), .858448),
    (5141.748569, .084444, .038333, .014273, 0., (.531256,-.070881,.589091),
     (.195219,.343635), (.517415,-.077620,.617965), (0.,1.), (3,8), (1,2), .577654),
]


def case(monkeypatch, index):
    ctl, guard, serial, clock = board(monkeypatch)
    t, age, read, span, pace, start, leg, pose, measured, old, reduced, lease = CASES[index]
    clock.now = t
    serial.read_delay = .002
    route = replace(ctl.follower.route, start=Pose(*start), segments=(Segment(*leg),),
                    source_cap=[279,1591,2057,2060][index], valid_until=t+lease)
    ctl.state.world.pose_at = lambda _: pose
    ctl.state.routes.latest = lambda: route
    ctl.follower.route = None
    ctl.follower.tick(route, session_id=route.session_id, epoch=route.epoch,
                      measured_pair=(0.,0.), pose=route.start, now=t-.1)
    ctl._acknowledged_leg = ctl.follower.execution_leg(0)
    ctl.follower.sync_acknowledged_pair(old)
    ctl._acknowledged_route = route
    ctl._last_command = WheelCommand(*old, 'tracking', route.revision, 'field', route.epoch, t+lease)
    cmd = replace(ctl._last_command, left_rpm=reduced[0], right_rpm=reduced[1], reason='wheel_transition')
    ctl._pending_command = cmd
    ctl.last_pair = old
    ctl.last_write = [5075.106294,5124.735627,5141.409870,5141.575181][index]
    ctl.speed_pair_not_before = t+pace
    ctl.last_speed_pair_duration_s = span
    ctl._recent_speed_span = (t-.175, max(.025, span))
    ctl.history.clear()
    ctl.history.append((t-age, *measured, True))
    ctl.last_feedback_read = t-age, read
    ctl._recent_reads.append(ctl.last_feedback_read)
    ctl.feedback_slot_at = t+.003
    plan = SimpleNamespace(cap=route.source_cap, map_stamp=t-age, target_id=(1,), action='global_route')
    ticket = SimpleNamespace(execution_id=route.revision, expires_at=t+lease)
    def write():
        return ctl._write_transition(reduced, clock(), ticket, route, dict(
            plan=plan, reserve_feedback=True, deferred=clock()<ctl.speed_pair_not_before,
            previous_hazard='', force_hold_reason=None))
    return ctl, guard, serial, clock, write


@pytest.mark.parametrize(('index','reads_first'), [(0,True),(1,False),(2,True),(3,False)])
def test_recorded_decelerations_reach_both_registers(monkeypatch, index, reads_first):
    ctl, guard, serial, clock, write = case(monkeypatch, index)
    t, age, read, span, pace, start, leg, pose, wheels, old, desired, lease = CASES[index]
    if reads_first:
        with pytest.raises(MotionWriteCancelled) as caught:
            write()
        assert caught.value.transition_retry and not caught.value.partial
        assert not serial.writes and ctl.last_pair == old
        retry_by = ctl._transition_read.ack_by
        # Replay a new paired status observation before dispatch. Use the real
        # CRC validator and record the receipt; no motion side has been sent.
        words = [0]*20
        raw = packet(bytes((1,3,40)) + bytes(40))
        serial.responses.insert(0, raw)
        assert guard.read_stop_verification(1,8,20,read) == words
        clock.now = max(clock(),t+read)
        ctl.history.append((clock(),0.,0.,True))
        ctl.last_feedback_read = clock(), read
        ctl._recent_reads.append(ctl.last_feedback_read)
        ctl.feedback_slot_at = clock()+.070
        clock.now = max(clock(),ctl.speed_pair_not_before)
    assert write() == desired
    ack = next(row['receipt'] for kind, row in ctl.log.rows if kind == 'attue_write')
    assert [r['register'] for r in ack['transactions']] == ['0x0041','0x0045']
    assert ack['acknowledged'] and ack['kind'] == 'speed' and ctl.last_pair == desired
    assert all(row['speed_ack_deadline'] >= ack['completed_at'] for row in ack['transactions'])
    assert ack['completed_at'] + read < ctl.wheel_feedback_deadline()
    if reads_first:
        assert ack['completed_at'] < retry_by
    assert not any(kind == 'attue_transition_stop' for kind, _ in ctl.log.rows)


@pytest.mark.parametrize('change', ['restriction','departure','expired','exhausted','unsupported'])
def test_contended_pair_cannot_hold_a_revoked_or_spent_leg(monkeypatch, change):
    ctl, _, serial, clock, write = case(monkeypatch, 2)
    route = ctl.follower.route
    if change == 'restriction':
        ctl.state.routes.latest = lambda: replace(route,revision=36,restriction_revision=36)
    elif change == 'departure':
        ctl.state.world.pose_at = lambda t: (2.,3.,4.)
    elif change == 'expired':
        ctl._execution_deadline = lambda _: clock()+.11
    elif change == 'exhausted':
        ctl._transition_read = replace(ctl._transition_read_slot(route), ack_by=clock()+.005)
    else:
        ctl.motor.backend._rtu_guard._write_timeout_owner = None
    # Replace serial receipts with the STOP acknowledgements expected by this branch.
    serial.responses.clear()
    normal_write = serial.write
    def respond_stop(request):
        assert request[1] == 6
        serial.responses.append(request)
        return normal_write(request)
    serial.write = respond_stop
    assert write() == (0,0)
    assert ctl.last_pair == (0,0)
    assert not any(kind == 'attue_transition_read_first' for kind, _ in ctl.log.rows)


@pytest.mark.parametrize('interrupted', [False, True])
def test_clocked_read_retry_recomputes_and_honors_interlock(monkeypatch, interrupted):
    from attue.live_board import clocked_loop
    from continuous_follow.hardware import MotorFeedbackRecovering

    ctl, guard, serial, clock, first_decision = case(monkeypatch, 2)
    t, age, read, *_ = CASES[2]
    route = ctl.follower.route
    successor = replace(route, revision=route.revision+1, start=Pose(.531256,-.070881,.589091),
                        segments=(Segment(0.,.181488),), mode='align', reason='edge_alignment_heading')
    ctl.state.routes.latest = lambda: successor
    ctl.state.feedback = lambda _: None
    stamps = []
    def feedback():
        if not stamps:
            clock.now = t-age+.00001
        else:
            clock.sleep(read)
        stamps.append(clock())
        return dict(timestamp=clock(),left_rpm=-1.,right_rpm=2.)
    ctl.motor.feedback = feedback
    ctl.motor.set_gesture_paused = lambda _: None
    ctl.state.motion_scope = lambda _: ('field',(1,1),'gesture_paused' if interrupted and len(stamps)>1 else None)
    ctl.stop = SimpleNamespace(is_set=lambda: any(k=='attue_write' for k, _ in ctl.log.rows), wait=clock.sleep)
    original_tick = ctl.tick
    attempts = []
    def tick(**kw):
        attempts.append(clock())
        if len(attempts) == 1:
            # Replay the first request reaching the guard at the recorded age.
            clock.now = t
            ctl.feedback_slot_at = t+.003
            try:
                first_decision()
            finally:
                ctl._bounded_start_until = None
                ctl._pending_command = None
        else:
            original_tick(**kw)
    ctl.tick = tick
    if interrupted:
        serial.responses.clear()
        transmit = serial.write
        def respond_stop(request):
            assert request[1] == 6
            serial.responses.append(request)
            return transmit(request)
        serial.write = respond_stop
    clock.now = t-age-.001
    sensors = SimpleNamespace(done=SimpleNamespace(is_set=lambda:False),
                              hub=SimpleNamespace(gesture_paused=lambda:False))
    clocked_loop(ctl, sensors, ctl.stop, SimpleNamespace(cancel=MotionWriteCancelled, feedback=MotorFeedbackRecovering),
                 ctl.log, duration=.35, clock=clock)
    assert len(stamps)==2 and attempts[1] == stamps[1]
    write = next(row for kind,row in ctl.log.rows if kind=='attue_write')
    assert write['receipt']['acknowledged']
    if interrupted:
        assert (write['left_rpm'],write['right_rpm']) == (0,0)
    else:
        assert write['receipt']['kind']=='speed'
        assert all(0 < a <= b for a,b in zip(ctl.last_pair, (4,11)))
        assert ctl._transition_read is None


def test_real_second_side_timeout_during_deceleration_keeps_recovery(monkeypatch):
    from car_control_modular.mssd_motor import MotionWriteRecovering
    ctl, guard, serial, clock, write = case(monkeypatch, 3)
    serial.responses[-1] = b''
    with pytest.raises(MotionWriteRecovering):
        write()
    assert guard.rx_uncertain and ctl.motor.feedback_recovery_active
    assert len(serial.writes) == 2 and ctl.motor.backend.last_speed_receipt is None
    assert clock() == pytest.approx(ctl._bounded_start_until, rel=0, abs=1e-8)
    assert not any(kind=='attue_write' for kind, _ in ctl.log.rows)


def test_one_status_read_does_not_reset_the_original_braking_deadline(monkeypatch):
    ctl, _, serial, clock, write = case(monkeypatch, 2)
    with pytest.raises(MotionWriteCancelled) as ex:
        write()
    assert ex.value.transition_retry
    until = ctl._transition_read.ack_by
    ctl.history.append((until-.001,-1.,2.,True))
    clock.now=until
    assert ctl.urgent_stop_reason(clock()) == 'transition_braking_budget'
    assert ctl._transition_read_slot(ctl.follower.route) is None
    assert not serial.writes


def test_status_read_cannot_start_late_on_the_old_sample(monkeypatch):
    ctl, _, serial, clock, write = case(monkeypatch, 2)
    with pytest.raises(MotionWriteCancelled):
        write()
    window = ctl._transition_read
    clock.now = window.start_by
    assert clock() < window.ack_by
    assert ctl.urgent_stop_reason(clock()) == 'transition_braking_budget'
    assert not serial.writes


@pytest.mark.parametrize('guard_time, defer', [(.01611, True), (.00047, False)])
def test_timed_deceleration_books_companion_recheck_before_first_wire(monkeypatch, guard_time, defer):
    from test_attue_known_partial_recovery import MotionIntent

    ctl, _, serial, clock = board(monkeypatch)
    # Tick 442 at CAP720, using the route, measured wheels, previous wire
    # spans and shared absolute deadline from the 21:23 recording.
    clock.now = 34505.904847184
    t = clock()
    route = replace(ctl.follower.route, revision=157, source_cap=720,
                    start=Pose(4.743551, -.118377, .358495),
                    segments=(Segment(.556677, .412092),), valid_until=34506.383996910)
    ctl.state.world.pose_at = lambda _: (4.801842, -.127629, .440219)
    ctl.state.routes.latest = lambda: route
    ctl.follower.route = route
    ctl._pending_command = WheelCommand(9, 13, 'wheel_transition', 157, route.session_id,
                                        route.epoch, route.valid_until)
    ctl.last_pair = (13, 19)
    ctl.last_write = 34505.762376347
    first = 34505.739793761
    def side(address, start, rx_ms, elapsed_ms):
        return dict(register=address, function='0x10', stage='complete', rx_uncertain=False,
                    started=start, first_rx_ms=rx_ms, elapsed_ms=elapsed_ms)
    receipt = dict(kind='speed', dispatched=True, acknowledged=True, transactions=[
        side('0x0041', first, 5.488734, 15.660931),
        side('0x0045', 34505.756177132, 5.910764, 6.060677)])
    ctl._pace_after_speed_attempt(first, ctl.last_write, receipt)
    stamp = 34505.867021031
    ctl.history.clear()
    ctl.history.append((stamp, -3., 2., True))
    ctl._recent_reads.append((stamp, .056588))
    ctl._bounded_start_until = 34505.946814878
    ctl.feedback_slot_at = t
    scope = ctl.state.motion_scope
    calls = []
    def contended(t):
        if not calls:
            clock.sleep(guard_time)
        calls.append(t)
        return scope(t)
    ctl.state.motion_scope = contended
    cmd = ctl._pending_command
    intent = MotionIntent(ctl.sequence, 'FOLLOW', 1, cmd.left_rpm, cmd.right_rpm,
                          clock(), clock()+.3, cmd.reason)
    if defer:
        with pytest.raises(MotionWriteCancelled) as caught:
            ctl.guard(intent, pair_start=True)
        assert caught.value.feedback_refresh_required and not caught.value.partial
    else:
        ctl.guard(intent, pair_start=True)
    assert not serial.writes
