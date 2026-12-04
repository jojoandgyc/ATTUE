import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from attue.live_sensor import IMUSample, LossSearch, Person, VisibleBearing
from attue.spatial_frames import BASE, GYRO, RigidEdge, TransformTree
from attue.unified_world import UnifiedWorld


OWNER = (1, 2, 3)


class WheelModel:
    def motion(self, left, right):
        return (left+right)/2, (right-left)/2


def subject(stamp=0., xy=(3.,0.), cap=1, generation=1, owner=OWNER):
    return Person(cap,generation,stamp,stamp,owner,xy,'measured',(),stamp,None)


def loss(stamp, *, anchor=0., direction=1, seen=True):
    return LossSearch(1,OWNER,1,anchor,direction,2+round(stamp*100),stamp,stamp,observed=seen)


def wheel(stamp, left=0., right=0.):
    return stamp,left,right,True


def make(*wheels):
    world = UnifiedWorld(WheelModel())
    world.set_generation(1)
    world.update_wheels(wheels)
    return world


def test_turning_after_capture_does_not_move_observed_person():
    w = make(wheel(0.,-1.,1.),wheel(.1,-1.,1.),wheel(.2))
    # Delivered after the camera has turned through 0.2 rad.
    assert w.observe(replace(subject(),published_s=.2))
    g = w.goal(.2,owner=OWNER)
    assert g.target_xy == pytest.approx((3.,0.))
    assert g.pose == pytest.approx((0.,0.,.2))
    assert g.epoch == (1,0)
    assert g.valid_until == pytest.approx(1.2)
    w.update_wheels((wheel(.3),))
    assert w.goal(.3,owner=OWNER).valid_until == g.valid_until


@pytest.mark.parametrize('speed', [0., .8, -.5])
def test_moving_course_is_measured_in_world_not_from_vehicle_range_rate(speed):
    w = UnifiedWorld(WheelModel(), moving_follow=True)
    w.set_generation(1)
    w.update_wheels(tuple(wheel(i*.1, .45, .45) for i in range(10)))
    for cap, t in enumerate((.1,.25,.4),1):
        assert w.observe(subject(t, (2.4+(speed-.45)*t, 0.), cap=cap))
    result = w.goal(.42, owner=OWNER)
    assert result.target_xy == pytest.approx((2.4+.4*speed, 0.))
    if speed > 0:
        assert result.course_velocity == pytest.approx((speed, 0.))
        assert result.station_xy[0] - result.measured_station_xy[0] == pytest.approx(.76)
        assert result.follow_distance_m == 1.4
    else:
        assert result.course_velocity is None and result.measured_station_xy is None
    assert w.goal(.86, owner=OWNER).course_velocity is None


def test_course_does_not_cross_owner_or_continue_through_unreliable_acceleration():
    w = UnifiedWorld(WheelModel(), moving_follow=True)
    w.set_generation(1)
    w.update_wheels(tuple(wheel(i*.1) for i in range(10)))
    for cap, (stamp, x) in enumerate(((.1,2.5), (.25,2.62), (.4,2.74), (.55,2.62)),1):
        assert w.observe(subject(stamp, (x,0.), cap=cap))
    assert w.goal(.55, owner=OWNER).course_velocity is None
    owner = (1,2,4)
    assert w.observe(subject(.6, (3.1,0.), cap=5, owner=owner))
    assert w.goal(.6, owner=owner).course_velocity is None


def test_station_is_camera_follow_distance_at_final_heading():
    w = UnifiedWorld(WheelModel(),follow_distance=1.4,camera_xy=(1.,.2))
    w.set_generation(1)
    w.update_wheels([wheel(0.)])
    assert w.observe(subject(xy=(2.4,.2)))
    g = w.goal(0.,owner=OWNER)
    assert g.station_xy == pytest.approx((0.,0.))
    assert g.heading == pytest.approx(0.)


def test_rejected_feedback_or_gap_breaks_coordinate_scope():
    w = make(wheel(0.,1.,1.),wheel(.1))
    w.observe(subject())
    w.update_wheels((wheel(.1),wheel(.5),wheel(.6)))
    assert w.epoch == (1,1)
    assert w.pose_at(.1) is None and w.goal(.6,owner=OWNER) is None
    assert not w.observe(subject())   # pre-gap exposure has no pose in new scope
    assert w.observe(subject(.5))
    w.update_wheels([(.61,2.,2.,False)])
    assert w.epoch == (1,2) and w.goal(.61,owner=OWNER) is None
    w.invalidate_motion(.8)
    w.update_wheels([wheel(.7),wheel(.9)])
    assert w.pose_at(.7) is None
    old = w.epoch
    w.set_generation(2)
    w.update_wheels([wheel(1.)])
    assert w.epoch != old and not w.observe(subject(1.,generation=1))


def test_pause_drops_target_and_cannot_restore_duplicate():
    w = make(wheel(1.))
    assert w.observe(subject(1.))
    w.clear_target()
    assert not w.observe(subject(1.))
    assert w.goal(1.,owner=OWNER) is None
    assert w.observe(subject(1.05,cap=2))


def test_visual_reset_realigns_at_exposure_without_coordinate_jump():
    w = make(wheel(0.,1.,1.),wheel(.1,1.,1.),wheel(.2,1.,1.))
    def vision(stamp, epoch, xyh):
        return SimpleNamespace(quality='tracking',camera_generation=1,epoch=epoch,
                               color_pose=xyh,color_exposure_s=stamp)
    # Visual frame starts arbitrarily 23 m from its own origin.
    assert w.update_visual(vision(.05,10,(23.,0.,0.)))
    assert w.pose_at(.2) == pytest.approx((.2,0.,0.))
    assert w.update_visual(vision(.1,10,(23.06,0.,0.)))
    before = w.pose_at(.2)
    assert before[0] > .2
    assert w.pose_at(.05)[0] == pytest.approx(.05)
    assert w.update_visual(vision(.2,11,(-5.,8.,-1.)))
    assert w.pose_at(.2) == pytest.approx(before)
    assert not w.update_visual(vision(.1,10,(23.06,0.,0.)))
    assert w.epoch == (1,0)


def test_calibrated_gyro_applies_to_wheel_interval_and_time_gaps_fall_back():
    w = make(wheel(0.,1.,1.))
    tf = TransformTree(1, BASE, (RigidEdge(BASE,GYRO,np.eye(3),(0.,0.,0.)),))
    gyro = [IMUSample('gyro',1,1,i*10000+1,i/100,i/100,(0.,0.,1.)) for i in range(11)]
    w.update_imu(gyro,tf)
    w.update_wheels([wheel(.1,1.,1.),wheel(.2,1.,1.)])
    assert w.pose_at(.1)[2] == pytest.approx(.1)
    assert w.pose_at(.15)[2] == pytest.approx(.1)
    assert w.pose_at(.2)[2] == pytest.approx(.1)
    assert w.pose_at(.36) is None


def test_negative_detections_switch_to_exploration_after_monitored_ten_seconds_and_reacquire():
    w = make(wheel(0.))
    assert w.observe(subject())
    for i in range(1,102):
        stamp = i/10
        w.update_wheels([wheel(stamp)])
        if i == 1:
            assert w.goal(stamp,owner=None,loss=loss(stamp,seen=False)) is None
        g = w.goal(stamp,owner=None,loss=loss(stamp,direction=-1))
        assert g.mode == ('explore' if i >= 100 else 'search')
        if i < 100:
            assert g.heading == pytest.approx(-LossSearch.max_turn)
        assert g.seen_at == 0.
    assert w.observe(subject(10.1,xy=(2.3,.1),cap=1500))
    assert w.goal(10.1,owner=OWNER).mode == 'follow'
    assert w.goal(10.1,owner=None,loss=loss(10.1)) is None


def test_missing_camera_frames_do_not_contribute_ten_seconds_of_search():
    w = make(wheel(0.))
    w.observe(subject())
    w.goal(.1,owner=None,loss=loss(.1))
    for i in range(1,120):
        w.update_wheels([wheel(i/10)])
    assert w.goal(11.9,owner=None,loss=loss(.1)) is None
    assert w.goal(11.9,owner=None,loss=loss(11.9)).mode == 'search'
    assert w.goal(11.9,owner=None,loss=loss(11.8)) is None
    assert w.goal(11.9,owner=OWNER) is None


def test_rolling_detector_miss_uses_fixed_measured_station_until_range_expires():
    w = make(wheel(0., .2, .2))
    assert w.observe(subject(xy=(3.5, .1)))
    initial = w.goal(0., owner=OWNER)
    for i in range(1, 14):
        now = i / 10
        w.update_wheels([wheel(now, .2, .2)])
        current = w.goal(now, owner=None, loss=loss(now))
        if now < initial.valid_until:
            assert current.evidence_kind == 'last_metric_course'
            assert current.mode == 'follow' and current.station_xy == initial.station_xy
            assert (current.cap, current.evidence_at, current.valid_until) == (
                initial.cap, initial.evidence_at, initial.valid_until)
            assert current.pose[0] > initial.pose[0]
        else:
            assert current.mode == 'search'


def test_miss_at_station_or_while_reversing_does_not_create_forward_travel():
    for speed, xy in ((.2, (2.4, 0.)), (-.2, (3.5, 0.))):
        w = make(wheel(0., speed, speed), wheel(.1, speed, speed))
        assert w.observe(subject(xy=xy))
        assert w.goal(.1, owner=None, loss=loss(.1)).mode == 'search'


def test_visible_trial_time_precedes_loss_and_later_trials_do_not_restart_exploration_clock():
    w = make(wheel(0.))
    assert w.observe(subject())
    last_ray = None
    for i in range(1,231):
        stamp = i/10
        w.update_wheels([wheel(stamp)])
        observed = loss(stamp)
        # A continuous visible trial lasts 12 seconds. A new candidate also
        # appears during loss and once more after exploration becomes eligible.
        pending = i<=120 or i in (180,225)
        if pending:
            last_ray = VisibleBearing(observed.loss_cap,1,OWNER,stamp,stamp,-.2)
        evidence = replace(observed,search_bearing=last_ray,
                           evidence_kind='candidate_pending' if pending else 'detector_miss')
        g = w.goal(stamp,owner=None,loss=evidence)
        assert g.mode==('explore' if i>=220 and not pending else 'search')
        if pending:
            assert g.station_xy==g.pose[:2] and g.heading==pytest.approx(math.radians(12.))
        assert g.seen_at==0. and g.identity==OWNER


def test_rgb_and_depth_stamps_and_late_bearing_are_separate():
    w = make(wheel(0.),wheel(.1),wheel(.2))
    metric = subject(.10, cap=5)
    w.observe(metric,seen_at=.0999)
    w.note_sighting(VisibleBearing(7,1,OWNER,.2,.2,.40))
    assert w.goal(.2,owner=OWNER).evidence_at == .10
    assert w.goal(.2,owner=OWNER).seen_at == .2
    outdated = replace(loss(.23,anchor=.0999),anchor_cap=5)
    assert w.goal(.23,owner=None,loss=outdated) is None
    event = replace(loss(.23,anchor=.2,direction=-1),anchor_cap=7)
    assert w.goal(.23,owner=None,loss=event).heading < 0.


def test_scan_hands_off_to_next_segment_only_on_new_negative_and_measured_turn():
    w = make(wheel(0., -1., 1.))
    w.observe(subject())
    first = w.goal(.05,owner=None,loss=loss(.05))
    for i in range(1,11):
        w.update_wheels((wheel(i/10,-1.,1.),))
    assert w.goal(1.,owner=None,loss=loss(.05)).heading == first.heading
    following = w.goal(1.,owner=None,loss=loss(1.))
    assert following.mode == 'search' and following.heading > first.heading
    assert w.goal(1.,owner=None,loss=loss(1.)).heading == following.heading


def test_visible_edge_is_newer_than_last_depth_anchor_and_is_not_time_lost():
    w = make(wheel(0.),wheel(.1),wheel(.2))
    w.observe(subject())
    w.note_sighting(VisibleBearing(4,1,OWNER,.2,.2,-.4))
    visible = replace(loss(.2),edge_only=True,bearing_s=.2,loss_cap=4)
    turn = w.goal(.2,owner=None,loss=visible)
    assert turn is not None and turn.seen_at == .2 and turn.mode == 'search'
    gone = replace(loss(.3),edge_only=True,bearing_s=.2,loss_cap=5)
    assert w.goal(.3,owner=None,loss=gone).seen_at == .2


def test_edge_alignment_without_a_metric_is_a_bounded_capture_time_heading():
    w = make(wheel(0.,1.,-1.), wheel(.1,1.,-1.), wheel(.2))
    bearing = VisibleBearing(4,1,OWNER,.1,.2,.4,continuous_edge=True)
    align = w.goal(.2,owner=None,bearing=bearing)
    assert align.mode == 'align' and align.direction == -1 and align.target_xy is None
    assert align.station_xy == align.pose[:2]
    assert align.heading == pytest.approx(-.1-math.radians(12.))
    assert align.heading-align.pose[2] == pytest.approx(.1-math.radians(12.))
    assert align.valid_until == pytest.approx(.65)
    assert w.goal(.2,owner=(1,3,4),bearing=bearing) is None
    assert w.goal(.2,owner=None,bearing=replace(bearing,continuous_edge=False)) is None
    w.update_wheels((wheel(.3),wheel(.4),wheel(.5)))
    assert w.goal(.5,owner=None,bearing=bearing) is None


def test_late_gyro_refines_already_published_wheel_turn_and_its_target_once():
    w = make(wheel(0.,1.,1.), wheel(.1,1.,1.), wheel(.2,1.,1.))
    assert w.pose_at(.2)[2] == 0.
    w.observe(subject(.1,xy=(2.,0.)))
    tf = TransformTree(1, BASE, (RigidEdge(BASE,GYRO,np.eye(3),(0.,0.,0.)),))
    samples = [IMUSample('gyro',1,1,i+1,i/100,i/100+.1,(0.,0.,1.)) for i in range(11)]
    w.update_imu(samples,tf)
    first=w.pose_at(.2)
    assert first[2] == pytest.approx(.1)
    assert w.goal(.2,owner=OWNER).target_xy[1] > .19
    w.update_imu(samples,tf)
    assert w.pose_at(.2) == first
