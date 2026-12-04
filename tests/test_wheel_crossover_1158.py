"""Recorded pivots and arcs from the 11:58 run; only the RTU transport is simulated."""
from dataclasses import replace

import pytest

from attue.planner import Pose, Segment
from attue.unified_execution import WheelCommand
from test_bounded_start_2125 import board


# Decision timestamp, previous tick and yaw, ACK, measured, pose, departing
# and entering finite geometry, their remaining leases and the wire budget.
CASES = {
    238: (86956.026604, .075949, .346480, (-4, 4), (-3, 1), (.432413, -.110900, .359924),
          (.430660, -.099393, .319556), (0., .159300), (.428641, -.103139, .346480),
          (.521723, .398533), .514020, .514020, .001675, .074130, .061084),
    249: (86956.965654, .093633, .455075, (-2, 2), (-2, 2), (.407634, -.138985, .470409),
          (.428548, -.123810, .395028), (0., .159086), (.407634, -.138985, .452844),
          (.625224, .332878), .309046, .309210, .000649, .064356, .056509),
    551: (86967.118625, .072361, 2.152445, (3, -3), (3, -3), (1.985542, .793144, 2.144589),
          (2.021679, .796989, 2.159765), (0., -.265499), (2.004973, .799672, 2.160362),
          (.750949, -.193064), .376112, .376112, .003106, .060146, .044022),
    900: (86978.665427, .087632, .281519, (4, 5), (5, 8), (.705461, .042371, .288711),
          (.603966, .015470, .226712), (.182423, .147655), (.689451, .037700, .279121),
          (0., .097578), .532876, .648213, .000449, .052015, .075),
}


def field_board(monkeypatch, cap):
    ctl, guard, serial, clock = board(monkeypatch)
    (now, dt, previous_yaw, ack, measured, pose, old_start, old_arc, new_start,
     new_arc, old_lease, new_lease, feedback_age, next_feedback, guard_s) = CASES[cap]
    old = replace(ctl.follower.route, start=Pose(*old_start), segments=(Segment(*old_arc),),
                  valid_until=now+old_lease)
    offered = replace(old, revision=old.revision+1, start=Pose(*new_start),
                      segments=(Segment(*new_arc),), valid_until=now+new_lease)
    ctl.state.routes.latest = lambda: offered
    ctl.state.world.pose_at = lambda t: pose
    ctl.follower.tick(old, session_id=old.session_id, epoch=old.epoch, pose=old.start,
                      measured_pair=(0, 0), now=now-.3)
    ctl.follower.sync_acknowledged_pair(ack)
    ctl.follower._last_tick = now-dt
    ctl.follower._pose_sample = (now-dt, previous_yaw)
    ctl._acknowledged_leg = ctl.follower.execution_leg(0)
    ctl._acknowledged_route = old
    ctl._last_command = WheelCommand(*ack, 'tracking', old.revision, old.session_id, old.epoch, old.valid_until)
    ctl.last_pair, ctl.last_write = ack, now-.052
    ctl.history.append((now-feedback_age, *measured, True))
    ctl._recent_speed_span = (ctl.last_write, guard_s)
    ctl.feedback_slot_at = now+next_feedback
    clock.now = now
    return ctl, guard, serial, clock, offered


@pytest.mark.parametrize('cap, pair', [(238,(0,4)), (249,(0,2)), (551,(3,0))])
def test_recorded_same_turn_crossover_keeps_outer_wheel_through_both_acks(monkeypatch, cap, pair):
    ctl, _, serial, _, _ = field_board(monkeypatch, cap)
    ctl.tick(reserve_feedback=True)
    assert ctl.last_pair == pair
    assert ctl._last_command.reason == 'wheel_crossover'
    assert [w[1] for w in serial.writes] == [16, 16]
    receipts = [row['receipt'] for name,row in ctl.log.rows if name == 'attue_write']
    assert len(receipts) == 1 and receipts[0]['acknowledged'] and receipts[0]['kind']=='speed'


def test_recorded_busy_feedback_slot_keeps_moving_and_does_not_send_stop(monkeypatch):
    ctl, _, serial, _, _ = field_board(monkeypatch, 900)
    with pytest.raises(ctl.cancel_error) as caught:
        ctl.tick(reserve_feedback=True)
    assert caught.value.feedback_refresh_required and not caught.value.partial
    assert not serial.writes and ctl.last_pair == (4, 5)


@pytest.mark.parametrize('reason', ['opposite_yaw','reverse','obstacle','withdrawn','short','far','owner','stale'])
def test_noncompatible_or_restricted_turn_cannot_use_crossover(monkeypatch, reason):
    ctl, _, _, clock, offered = field_board(monkeypatch, 238)
    arc = offered.segments[0]
    changed = {'opposite_yaw': dict(segments=(Segment(arc.distance,-arc.angle),)),
               'reverse': dict(segments=(Segment(-arc.distance,arc.angle),)),
               'obstacle': dict(restriction_revision=offered.revision), 'withdrawn': dict(segments=()),
               'short': dict(segments=(Segment(.001,.0002),)),
               'far': dict(start=Pose(4,1,.3)), 'owner': dict(target_session=offered.target_session+1),
               'stale': dict(valid_until=clock()+.03)}[reason]
    offered = replace(offered, **changed)
    f = ctl.follower
    command = f.tick(offered, session_id=offered.session_id, epoch=offered.epoch,
                     pose=Pose(*ctl.state.world.pose_at(clock())), measured_pair=ctl.history[-1][1:3], now=clock(),
                     acknowledged_route=ctl._acknowledged_route, acknowledged_pair=ctl.last_pair)
    assert command.reason != 'wheel_crossover'


def test_changed_wheel_needs_a_new_measurement_after_the_neutral_ack(monkeypatch):
    ctl, _, serial, clock, _ = field_board(monkeypatch, 238)
    ctl.tick(reserve_feedback=True)
    assert ctl.last_pair == (0, 4)
    # Even a zero reported before the last ACK cannot release a new sign.
    ctl.history.append((ctl.last_write-.001, 0, 3, True))
    clock.now = ctl.last_write+.055
    ctl.speed_pair_not_before = clock()-.001
    ctl.feedback_slot_at = clock()+.1
    with pytest.raises(ctl.cancel_error) as wait:
        ctl.tick(reserve_feedback=True)
    assert wait.value.feedback_refresh_required and not wait.value.partial
    assert len(serial.writes)==2 and ctl.last_pair==(0,4)
    clock.sleep(.025)
    ctl.history.append((clock(),0,3,True))
    ctl.last_feedback_read=(clock(),.020)
    ctl.feedback_slot_at=clock()+.1
    from test_motor_rtu import RIGHT_ACK, LEFT_ACK
    serial.responses.extend((RIGHT_ACK, LEFT_ACK))
    ctl.tick(reserve_feedback=True)
    assert min(ctl.last_pair)>0 and len(serial.writes)==4


def test_measured_inner_wheel_still_coasting_keeps_its_old_sign_fenced(monkeypatch):
    ctl, _, serial, clock, _ = field_board(monkeypatch, 238)
    ctl.tick(reserve_feedback=True)
    clock.sleep(.055)
    ctl.history.append((clock(), -3, 4, True))
    ctl.last_feedback_read=(clock(),.020)
    ctl.feedback_slot_at=clock()+.1
    ctl.tick(reserve_feedback=True)
    assert ctl.last_pair == (0,4) and len(serial.writes) == 2


def test_new_obstacle_between_sides_preserves_known_partial_recovery(monkeypatch):
    ctl, _, serial, _, offered = field_board(monkeypatch, 238)
    write = serial.write
    from test_attue_known_partial_recovery import packet
    serial.responses.clear()
    def update(request):
        serial.responses.append(packet(request[:6]) if request[1] == 16 else request)
        length = write(request)
        ctl.state.routes.latest=lambda: replace(offered, segments=(), restriction_revision=offered.revision)
        return length
    serial.write = update
    with pytest.raises(ctl.cancel_error) as fault:
        ctl.tick(reserve_feedback=True)
    assert fault.value.partial and ctl.last_pair == (-4,4)
    assert serial.writes[0][1:4] == bytes((16, 0, 0x41))
    assert any(serial.writes[0][7:11])
    assert all(request[1] == 6 or not any(request[7:11]) for request in serial.writes[1:])
