"""Two 16:37 field handoffs. Only the serial transport and clock are simulated."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from attue.planner import Pose, Segment
from attue.unified_execution import WheelCommand
from test_bounded_start_2125 import board


def recorded(monkeypatch, tick):
    ctl, guard, serial, clock = board(monkeypatch)
    if tick == 154:
        now, stamp, read_time = 17296.576176, 17296.543086, .021442
        old, desired, measured = (12,9), (10,8), (19.,16.)
        route = replace(ctl.follower.route, revision=26, start=Pose(.093451,-.019738,-.053371),
                        segments=(Segment(.187205,-.088640),), valid_until=17296.806783)
        active_until, next_until = 17297.040782, 17296.806783
        new_start = Pose(.099703,-.017616,-.051540)
        new_legs = (Segment(0.,-1.195314),Segment(.933757,0.),Segment(0.,1.357906))
        pose = (.138260,-.016944,-.041886)
        first_wire, first_rx, last_ack = 17296.545044, .003048, 17296.558566
        prior_reads = [(17296.271516,.059534),(17296.350096,.032465),(17296.452500,.033152)]
        prev_pose = (17296.543557, (.130601,-.016634,-.039145))
        next_read = 17296.621738
    else:
        now, stamp, read_time = 17358.193167, 17358.120387, .027844
        old, desired, measured = (17,10), (13,8), (18.,10.)
        route = replace(ctl.follower.route, revision=253, start=Pose(3.183879,-6.631012,-1.872761),
                        segments=(Segment(.167594,-.182264),), valid_until=17358.553273)
        active_until, next_until = route.valid_until, 17358.853838
        new_start = Pose(3.182737,-6.641069,-1.893319)
        new_legs = (Segment(0.,-.162691),)
        pose = (3.179028,-6.651920,-1.906988)
        first_wire, first_rx, last_ack = 17358.129739, .005308, 17358.146151
        prior_reads = [(17357.870046,.180752),(17357.936841,.046174),(17358.019124,.027326)]
        prev_pose = (17358.129126, (3.182737,-6.641069,-1.893319))
        next_read = 17358.1917
    successor = replace(route, revision=(27 if tick==154 else 256), start=new_start, segments=new_legs,
                        valid_until=next_until)
    ctl._execution_deadline = lambda r: active_until if r is route else r.valid_until
    ctl.state.routes.latest = lambda: successor
    speed, yaw_rate = ctl.model.motion(*measured)
    def pose_at(t):
        delta = t - now
        axle = Segment(speed*delta, yaw_rate*delta).advance(Pose(*pose))
        return axle.x, axle.y, axle.yaw
    ctl.state.world.pose_at = pose_at
    ctl.follower.route = None
    ctl.follower.tick(route, session_id=route.session_id, epoch=route.epoch, pose=route.start,
                      measured_pair=(0.,0.), now=now-.10)
    ctl.follower._pose_sample = (prev_pose[0], prev_pose[1][2])
    ctl.follower._observe_pose(now,Pose(*pose))
    ctl._acknowledged_leg = ctl.follower.execution_leg(0)
    ctl.follower.sync_acknowledged_pair(old)
    ctl._acknowledged_route = route
    ctl._last_command = WheelCommand(*old, 'wheel_transition' if tick==154 else 'tracking',
                                     route.revision, route.session_id, route.epoch, active_until)
    ctl._pending_command = replace(ctl._last_command, left_rpm=desired[0], right_rpm=desired[1],
                                   reason='wheel_transition')
    ctl.last_pair, ctl.last_write = old, last_ack
    ctl._recent_speed_span = (last_ack, .025)
    ctl.last_speed_pair_duration_s = last_ack-first_wire
    ctl.speed_pair_not_before = first_wire + first_rx + .050
    ctl.history.clear()
    ctl.history.append((stamp, *measured, True))
    ctl._recent_reads.extend(prior_reads)
    ctl.last_feedback_read = stamp, read_time
    ctl._recent_reads.append(ctl.last_feedback_read)
    ctl.feedback_slot_at = next_read
    clock.now = now
    serial.read_delay = .002
    plan = SimpleNamespace(cap=route.source_cap, map_stamp=stamp, target_id=(1,), action='global_route')
    ticket = SimpleNamespace(execution_id=route.revision, expires_at=active_until)
    def write():
        return ctl._write_transition(desired, clock(), ticket, route, dict(
            plan=plan, reserve_feedback=True, deferred=clock()<ctl.speed_pair_not_before,
            previous_hazard='', force_hold_reason=None))
    return ctl, serial, clock, write


@pytest.mark.parametrize('tick,desired', [(154,(10,8)),(1161,(13,8))])
def test_same_direction_reductions_reach_both_wheels(monkeypatch, tick, desired):
    ctl, serial, clock, write = recorded(monkeypatch, tick)
    before = clock()
    if tick == 154:
        assert write() == desired
        assert not serial.writes and ctl.last_pair == (12,9)
        assert ctl.paced_transition_at == ctl.speed_pair_not_before
        clock.now = ctl.paced_transition_at
    assert write() == desired
    receipt = next(row['receipt'] for kind,row in ctl.log.rows if kind == 'attue_write')
    assert receipt['kind'] == 'speed' and receipt['acknowledged'] and ctl.last_pair == desired
    assert [r['register'] for r in receipt['transactions']] == ['0x0041','0x0045']
    assert all(r['speed_ack_deadline'] >= receipt['completed_at'] for r in receipt['transactions'])
    assert receipt['completed_at'] < min(ctl.wheel_feedback_deadline(),ctl._pending_command.valid_until)
    assert not any(k=='attue_transition_stop' for k,_ in ctl.log.rows)
    assert receipt['completed_at']-before < .05

@pytest.mark.parametrize('change',['withdrawn','offset','expired','foreign_scope','opposing','short_pivot'])
def test_braking_tail_requires_a_live_successor_that_covers_measured_motion(monkeypatch, change):
    ctl, _, clock, _ = recorded(monkeypatch,1161)
    original = ctl.state.routes.latest()
    if change == 'withdrawn':
        altered = replace(original, restriction_revision=original.revision)
    elif change == 'offset':
        altered = replace(original, start=Pose(1,1,1))
    elif change == 'expired':
        altered = replace(original, valid_until=clock()+.05)
    elif change == 'foreign_scope':
        altered = replace(original, epoch=(1,3))
    elif change == 'opposing':
        ctl._pending_command = replace(ctl._pending_command, left_rpm=-13)
        altered = original
    else:
        altered = replace(original, segments=(Segment(0.,-.001),))
    ctl.state.routes.latest = lambda: altered
    assert ctl._deceleration_window(ctl.follower.route,clock()) is None


def test_paced_handoff_wakes_single_writer_and_recomputes(monkeypatch):
    from attue.live_board import clocked_loop
    from test_attue_known_partial_recovery import MotionWriteCancelled
    from continuous_follow.hardware import MotorFeedbackRecovering

    ctl, _, clock, first = recorded(monkeypatch,154)
    trigger, boundary = clock(), ctl.speed_pair_not_before
    samples, attempts = [], []
    def feedback():
        samples.append(clock())  # first entry already supplied the recorded sample
    ctl.feedback = feedback
    ctl.motor.set_gesture_paused = lambda _: None
    ctl.stop = SimpleNamespace(is_set=lambda: any(k=='attue_write' for k,_ in ctl.log.rows), wait=clock.sleep)
    real_tick = ctl.tick
    def tick(**kw):
        attempts.append(clock())
        if len(attempts) == 1:
            first()
            ctl._pending_command = None
            ctl.follower._last_tick = trigger
        else:
            real_tick(**kw)
    ctl.tick = tick
    sensors = SimpleNamespace(done=SimpleNamespace(is_set=lambda:False),
                              hub=SimpleNamespace(gesture_paused=lambda:False))
    clocked_loop(ctl,sensors,ctl.stop,SimpleNamespace(cancel=MotionWriteCancelled,feedback=MotorFeedbackRecovering),
                 ctl.log,duration=.15,clock=clock)
    assert len(attempts)==2 and attempts[1] == boundary
    assert len(samples)==1
    receipt = next(r for k,r in ctl.log.rows if k=='attue_write')
    assert receipt['receipt']['kind']=='speed' and receipt['receipt']['acknowledged']
    # A 22 ms follower step recomputes a smaller change than the old 50 ms step.
    assert 10 <= receipt['left_rpm'] < 12 and 0 < receipt['right_rpm'] <= 9


@pytest.mark.parametrize('restricted', [False, True])
def test_braking_support_checked_again_before_companion(monkeypatch, restricted):
    from test_attue_known_partial_recovery import MotionIntent, MotionWriteCancelled

    ctl, _, clock, _ = recorded(monkeypatch,1161)
    successor = ctl.state.routes.latest()
    ctl._reserve_feedback_for_pair(clock())
    assert ctl._deceleration_support is successor
    revision = successor.revision+1
    renewed = replace(successor, revision=revision,
                      restriction_revision=revision if restricted else successor.restriction_revision)
    ctl.state.routes.latest = lambda: renewed
    cmd = ctl._pending_command
    intent = MotionIntent(ctl.sequence,'FOLLOW',1,cmd.left_rpm,cmd.right_rpm,clock(),clock()+.30,
                          cmd.reason,capture_id=ctl.follower.route.source_cap)
    if restricted:
        with pytest.raises(MotionWriteCancelled):
            ctl.guard(intent)
    else:
        ctl.guard(intent)


@pytest.mark.parametrize("latest_reads_s,kind", [
    ((.029049, .037309), "speed"),
    ((.054132, .037309), "stop"),
    ((.029049, .054132), "stop"),
])
def test_cap1082_reducing_pivot_before_encoder_slot(monkeypatch, latest_reads_s, kind):
    from test_attue_known_partial_recovery import packet

    ctl, _, serial, clock = board(monkeypatch)
    now, stamp = 92067.567279, 92067.488110
    route = replace(ctl.follower.route, revision=115, mode="align", source_cap=1082,
                    start=Pose(4.766821, .273186, .961381), segments=(Segment(0., .181790),),
                    valid_until=92068.182258)
    successor = replace(route, revision=116, mode="follow", source_cap=1087,
                        start=Pose(4.768404, .275481, .972587),
                        segments=(Segment(.338969, .447265),))
    ctl.state.routes.latest = lambda: successor
    ctl.state.world.pose_at = lambda t: (4.779725, .263314, .990772)
    ctl.follower.tick(route, session_id=route.session_id, epoch=route.epoch,
                      measured_pair=(0., 0.), pose=route.start, now=now-.1)
    ctl._acknowledged_leg = ctl.follower.execution_leg(0)
    ctl._acknowledged_route = route
    ctl.last_pair = (-5, 5)
    ctl._last_command = WheelCommand(-5, 5, "tracking", 115, route.session_id, route.epoch, route.valid_until)
    ctl._pending_command = replace(ctl._last_command, left_rpm=-3, right_rpm=3, reason="wheel_transition")
    ctl.last_write = 92067.522587
    ctl.last_speed_pair_duration_s = ctl.last_write-92067.492432
    ctl.last_pair_wire_s = (.015166+.014338)
    ctl._recent_speed_span = (ctl.last_write, ctl.last_speed_pair_duration_s)
    ctl.speed_pair_not_before = 92067.548561
    ctl.history.clear()
    ctl.history.append((stamp, -1., 1., True))
    ctl._recent_reads.clear()
    ctl._recent_reads.extend(((92067.228470, .054132), (92067.317861, .043093),
                              (92067.412664, latest_reads_s[0]), (stamp, latest_reads_s[1])))
    ctl.last_feedback_read = ctl._recent_reads[-1]
    ctl.feedback_slot_at = 92067.551129
    clock.now = now
    serial.responses.clear()
    send = serial.write
    def respond(request):
        serial.responses.append(packet(request[:6]) if request[1] == 16 else request)
        return send(request)
    serial.write = respond
    ticket = SimpleNamespace(execution_id=115, expires_at=route.valid_until)
    plan = SimpleNamespace(cap=1082, map_stamp=stamp, target_id=(1,), action="global_route")
    result = ctl._write_transition((-3, 3), now, ticket, route, dict(plan=plan, reserve_feedback=True,
        deferred=False, previous_hazard="", force_hold_reason=None))
    receipt = next(r["receipt"] for k,r in ctl.log.rows if k=="attue_write")
    assert receipt["acknowledged"] and receipt["kind"] == kind
    assert result == ctl.last_pair == ((-3, 3) if kind == "speed" else (0, 0))
    if kind == "speed":
        assert all(t["speed_ack_deadline"] == pytest.approx(stamp+.15-max(latest_reads_s), abs=2e-6, rel=0)
                   for t in receipt["transactions"])
        assert receipt["completed_at"] < stamp+.15-max(latest_reads_s)
