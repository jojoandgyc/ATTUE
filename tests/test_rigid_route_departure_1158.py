"""The same checked route poses and wheel observations used by the 11:58 field tracker."""
import math
from dataclasses import replace

import pytest

from attue.planner import Pose, Segment
from attue.swept_geometry import MEASURED_BODY
from attue.unified_execution import WheelCommand, _Leg, _corner_displacement, segment_join
from test_attue_known_partial_recovery import packet
from test_bounded_start_2125 import board


def test_identity_pure_translation_and_pure_rotation_have_exact_displacement():
    leg = _Leg(Pose(1., 2., 0.), Segment(1., 0.))
    assert leg.project(leg.start)[0] == 0.
    assert leg.project(Pose(1., 2.5, 0.))[0] == pytest.approx(.5)
    assert leg.project(Pose(1., 2., .2))[0] == pytest.approx(2*MEASURED_BODY.radius*math.sin(.1))


@pytest.mark.parametrize('heading', [0., 1.2, -2.56])
def test_rigid_pose_error_is_invariant_under_a_shared_world_transform(heading):
    def world(x, y, yaw):
        c,s=math.cos(heading),math.sin(heading)
        return Pose(c*x-s*y+3.,s*x+c*y-1.,yaw+heading)
    actual, nominal=world(.4,-.05,.12),world(0.,0.,0.)
    err = _Leg(nominal,Segment(1.0,0.)).project(actual)
    reference=err[-1]
    # Independently transform all corners to world coordinates.
    def corner(p,x,y):
        return (p.x+x*math.cos(p.yaw)-y*math.sin(p.yaw),p.y+x*math.sin(p.yaw)+y*math.cos(p.yaw))
    exact=max(math.dist(corner(actual,x,y),corner(reference,x,y))
              for x in (-MEASURED_BODY.rear, MEASURED_BODY.front)
              for y in (-MEASURED_BODY.width/2, MEASURED_BODY.width/2))
    assert err[1] == pytest.approx(.4)
    assert err[0] == pytest.approx(exact)
    assert err[0] < _corner_displacement(err[2],err[3])


def test_separate_uncertainties_still_add_and_a_real_departure_still_exceeds_clearance():
    nominal=Pose(0.,0.,0.)
    arc=Segment(1.,0.)
    assert segment_join(nominal,arc,Pose(.4,.099,0.))[0] < .1
    assert segment_join(nominal,arc,Pose(.4,.101,0.))[0] > .1
    # Independent wheel-gap translation and yaw uncertainty have no known cancellation.
    assert _corner_displacement(.06,.06) > .1


# (CAP, source axle, checked arc, measured axle, prior yaw, tick delta,
#  last accepted wheels, feedback, remaining authority, previous progress,
#  age of last ACK, reserved serial span, next feedback slot, expected output).
FIELD = (
    (302, (.544966,-.093268,.590274), (.668698,.165721), (.712220,-.024334,.692404),
     .669406,.046449,(20,24),(17.,23.),.660942,.224482,.152350,.051645,.064011,(20,24)),
    (414, (1.396355,.403635,1.013963), (.487968,.120974), (1.480938,.440786,1.080675),
     1.063251,.108343,(20,24),(20.,26.),.785029,.072370,.247137,.075,.055768,(19,24)),
    (1361,(.597748,1.345961,1.891346), (.3,.055959), (.541631,1.591714,2.018544),
     1.997836,.131852,(4,5),(1.,4.),.048722,.817325,.208801,.075,.058320,(0,0)),
)


@pytest.mark.parametrize('case',FIELD,ids=['CAP302','CAP414','CAP1361'])
def test_field_tick_still_honours_route_time_and_feedback_after_corner_check(monkeypatch, case):
    (cap,start,arc,pose,prev_yaw,dt,ack,wheels,lease,fraction,ack_age,span,read_due,expected)=case
    ctl, _, serial, clock=board(monkeypatch)
    now=clock()
    route=replace(ctl.follower.route,start=Pose(*start),segments=(Segment(*arc),),source_cap=cap,valid_until=now+lease)
    ctl.state.routes.latest=lambda:route
    ctl.state.world.pose_at=lambda _:pose
    f=ctl.follower
    f.tick(route,session_id=route.session_id,epoch=route.epoch,pose=route.start,
           measured_pair=(0,0),now=now-.4)
    f._fraction=fraction
    f.sync_acknowledged_pair(ack)
    f._last_tick=now-dt
    f._pose_sample=(now-dt,prev_yaw)
    ctl._acknowledged_route=route
    ctl._acknowledged_leg=f.execution_leg(0)
    ctl._last_command=WheelCommand(*ack,'tracking',route.revision,route.session_id,route.epoch,route.valid_until)
    ctl.last_pair,ctl.last_write=ack,now-ack_age
    ctl._recent_speed_span=(ctl.last_write,span)
    ctl.history.append((now-.004,*wheels,True))
    ctl.feedback_slot_at=now+read_due
    # Both speed writes and a genuine STOP get their native acknowledgments.
    send=serial.write
    serial.responses.clear()
    def respond(request):
        serial.responses.append(packet(request[:6]) if request[1]==16 else request)
        return send(request)
    serial.write=respond
    if cap==414:
        with pytest.raises(ctl.cancel_error) as deferred:
            ctl.tick(reserve_feedback=True)
        assert deferred.value.feedback_refresh_required and not deferred.value.partial
    else:
        ctl.tick(reserve_feedback=True)
    row=[row for name,row in ctl.log.rows if name=='attue_route_tracking'][-1]
    assert row['requested_pair']==expected
    assert row['reason']==('braking_for_expiry' if cap==1361 else 'tracking')
    assert ctl.last_pair==((0,0) if cap==1361 else ack)
    assert len(serial.writes)==(2 if cap==1361 else 0)
