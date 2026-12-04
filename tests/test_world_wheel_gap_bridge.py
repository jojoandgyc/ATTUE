"""Field-style wheel jitter and independent odometry evidence on the unified timeline."""
import math
from types import SimpleNamespace

import pytest

from attue.unified_world import UnifiedWorld
from test_unified_execution import Axle
from test_unified_world import OWNER, subject


def stable_world(pair=(21.,23.)):
    w = UnifiedWorld(Axle())
    w.set_generation(1)
    w.update_wheels([(t,*pair,True) for t in (1.,1.1,1.2)])
    return w


def test_measured_return_preserves_map_target_and_actual_sampling_times():
    w = stable_world()
    start, dt = 1.2, .308763
    original = w.pose_at(start)
    assert w.observe(subject(stamp=1.15))
    goal = w.goal(start, owner=OWNER)
    assert not w.has_pose_at(1.4,w.epoch) and w.pose_at(1.4) is None
    w.update_wheels([(start+dt,17,6,True)],return_latest_pose=True)
    gap, = w.drain_wheel_gap_decisions()
    assert gap.retained and gap.epoch == w.epoch == (1,0)
    assert gap.start_s == start and gap.end_s == start+dt
    assert not gap.visual_used and not gap.gyro_used
    assert 0.10 < gap.corner_error_m < .20
    assert w.recent_wheel_bridges(w.epoch,1.,1.6) == (gap,)
    assert w.recent_wheel_bridges(w.epoch,1.51,1.6) == ()
    assert w.goal(start+dt,owner=OWNER).target_xy == pytest.approx(goal.target_xy)
    assert w.goal(start+dt,owner=OWNER).evidence_at == goal.evidence_at
    assert w.has_pose_at(start+dt/2,w.epoch)
    a,b=w.model.motion(21,23),w.model.motion(17,6)
    assert w.pose_at(start+dt)[2] == pytest.approx(original[2]+(a[1]+b[1])*dt/2)
    assert w.pose_at(start+dt*.5)[2] == pytest.approx(original[2]+(a[1]+b[1])*dt/4)
    assert w.gap_pose_error(w.epoch,start,start+dt) == pytest.approx(gap.corner_error_m)
    assert w.gap_pose_error(w.epoch,start+dt,start+dt+.02) == 0.
    assert w.gap_pose_error((2,0),start,start+dt) == math.inf
    w.update_wheels([(start+dt,17,6,True)])
    assert not w.drain_wheel_gap_decisions()


@pytest.mark.parametrize('pair, next_pair, dt, reason', [
    ((21,23), (21,23), .65, 'gap_too_long'),
    ((21,23), (-10,-9), .35, 'wheel_reversal'),
    ((150,150), (150,150), .35, 'large_unobserved_motion'),
    ((-22,22), (-22,22), .4, 'large_unobserved_motion'),
])
def test_unresolved_transition_starts_a_new_origin(pair,next_pair,dt,reason):
    w=stable_world(pair)
    w.observe(subject(stamp=1.1))
    w.update_wheels([(1.2+dt,*next_pair,True)])
    assert w.epoch==(1,1) and w.wheel_gap_decision.reason==reason
    assert w.goal(1.2+dt,owner=OWNER) is None
    assert w.pose_at(1.2+dt) == (0.,0.,0.)
    assert not w.recent_wheel_bridges(w.epoch,1.)


def test_retained_errors_add_for_older_evidence_and_travel_propagates_yaw_error():
    w=stable_world((10,10))
    epoch=w.epoch
    for t in (1.55,1.65,2.0):
        w.update_wheels([(t,10,10,True)])
    a,b=w.drain_wheel_gap_decisions()
    assert a.retained and b.retained and a.epoch==b.epoch
    old_err=w.gap_map_error(epoch,1.,2.0)
    assert old_err[0]>a.distance_error_m+b.distance_error_m
    assert old_err[1]==pytest.approx(a.yaw_error_rad+b.yaw_error_rad)
    assert w.gap_pose_error(epoch,a.end_s,2.0)==pytest.approx(b.corner_error_m)
    assert w.gap_pose_error(epoch,2.0)==0.
    w.invalidate_motion(2.12)
    assert w.epoch!=epoch and w.gap_pose_error(epoch,2.1)==math.inf


def test_known_stationary_samples_do_not_bridge_a_rejected_feedback_or_new_camera():
    w=stable_world((0,0))
    w.update_wheels([(1.54,0,0,False)])
    assert w.wheel_gap_decision.reason=='feedback_rejected'
    assert w.epoch==(1,1) and w.pose_at(1.54) is None
    w.update_wheels([(1.55,0,0,True)])
    w.set_generation(2)
    assert w.epoch==(2,0) and w.pose_at(1.55) is None


@pytest.mark.parametrize('same_epoch,relative_x',[(True, .04),(True,.60),(False,.60)])
@pytest.mark.parametrize('source', ['registered_rgbd_pnp', 'registered_rgbd_pnp_visual_only'])
def test_across_gap_rgbd_compares_relative_motion_only_with_a_common_visual_frame(same_epoch,relative_x, source):
    w=stable_world((10,10))
    def sample(t, x, epoch):
        return SimpleNamespace(quality='tracking',color_pose=(x,1.,0.),epoch=epoch,
                               camera_generation=1,color_exposure_s=t,source=source)
    assert w.update_visual(sample(1.2,4.,7))
    # Recovering RGB-D has already arrived; no wheel or motor timestamp is synthesized.
    assert w.remember_gap_visual(sample(1.55,4.+relative_x,7 if same_epoch else 8))
    assert w.pose_at(1.55) is None
    w.update_wheels([(1.55,10,10,True)])
    decision=w.wheel_gap_decision
    assert decision.visual_used is same_epoch
    assert decision.retained is (not same_epoch or relative_x < .1)
    if same_epoch and decision.retained:
        assert decision.distance_error_m<.04


def test_gyro_is_not_a_translation_observation():
    w=stable_world((16,16))
    for i in range(121,157):
        if i==121:
            w._gyro.append((1.19,0.))
        w._gyro.append((i/100,0.))
    w.update_wheels([(1.55,16,16,True)])
    decision=w.wheel_gap_decision
    assert decision.retained and decision.gyro_used and not decision.visual_used
    assert decision.distance_error_m >= .35*w.model.motion(16,16)[0]

def test_navigation_consumes_visual_correction_once_after_same_batch_wheel_history(tmp_path):
    from unittest.mock import patch
    from attue.live_sensor import LiveSensorHub, SensorBatch
    from attue.unified_session import UnifiedNavigation
    from test_perception import MOUNT

    now = [1.2]
    clock = lambda: now[0]
    hub = LiveSensorHub(MOUNT, clock, ir_stop_enabled=False)
    hub._epoch(1)
    hub.operator(None)
    nav = UnifiedNavigation(hub, MOUNT, SimpleNamespace(emit=lambda *a, **k: None),
                            tmp_path, wheel_model=Axle(), scene_archive=False, clock=clock)
    baseline = UnifiedWorld(Axle())
    baseline.set_generation(1)
    for wheels, x in [([(1.,0,0,True),(1.1,0,0,True),(1.2,0,0,True)], 4.),
                      ([(1.24,70,70,True),(1.30,70,70,True)], 4.035)]:
        now[0] = wheels[-1][0]
        visual = SimpleNamespace(quality='tracking',color_pose=(x,0.,0.),epoch=7,
                                 camera_generation=1,color_exposure_s=now[0],source='registered_rgbd_pnp_visual_only')
        batch = SensorBatch((),(),(),wheels)
        with patch.object(nav.frontend, 'poll', return_value=batch), \
             patch.object(nav.mapper, 'latest', return_value=visual):
            nav.step()
        baseline.update_wheels(wheels)
        assert baseline.update_visual(visual)
        assert nav.world.pose_at(now[0]) == pytest.approx(baseline.pose_at(now[0]))
        assert not nav.world.update_visual(visual)


@pytest.mark.parametrize('condition,expected', [
    ('still', True), ('visual_gap', False), ('changed_visual_frame', False),
    ('out_and_back', False), ('turn_and_return', False), ('turning_gyro', False),
    ('no_anchor', False), ('driver_fault', False), ('creep_before_stop', False),
])
def test_stopped_wheel_gap_requires_measured_continuous_stillness(condition, expected):
    w = stable_world((0,0))
    if condition == 'creep_before_stop':
        w = UnifiedWorld(Axle())
        w.set_generation(1)
        w.update_wheels([(1.,8,8,True),(1.1,4,4,True),(1.2,0,0,True)])
    original = w.epoch
    for i in range(9):
        t = 1.20 + .10*i
        if condition == 'visual_gap' and 2 <= i <= 5:
            continue
        visual = SimpleNamespace(
            quality='tracking', source='registered_rgbd_pnp_visual_only',
            camera_generation=1, color_exposure_s=t, epoch=3 + int(condition == 'changed_visual_frame' and i >= 4),
            color_pose=(1. + (.04 if condition == 'out_and_back' and i == 4 else 0.),
                        2., .06 if condition == 'turn_and_return' and i == 4 else 0.))
        if i == 0 and condition != 'no_anchor':
            assert w.update_visual(visual)
        elif i:
            w.remember_gap_visual(visual)
    if condition == 'turning_gyro':
        # Both end headings match. Rotation actually went out and returned.
        for i in range(119, 202):
            w._gyro.append((i/100, .5 if i < 160 else -.5))
    if condition == 'driver_fault':
        w.invalidate_motion(1.8)
    assert w.pose_at(1.70) is None
    w.update_wheels([(2.,0.,0.,True)])
    if condition == 'driver_fault':
        assert w.epoch != original and not w.drain_wheel_gap_decisions()
    else:
        decision, = w.drain_wheel_gap_decisions()
        assert decision.retained is expected
        assert (w.epoch == original) == expected
        if expected:
            assert decision.reason == 'stationary_visual_bridge' and decision.visual_used
            assert w.pose_at(1.70) == (0.,0.,0.)
            assert 0. < w.gap_pose_error(original, 1.2, 2.) < .10


def test_producer_publishes_background_evidence_before_fast_feedback_without_navigation_tick(tmp_path):
    import cv2
    import numpy as np
    from attue.live_sensor import LiveSensorHub
    from attue.unified_session import UnifiedNavigation
    from test_live_mapping import frame, H, W, MOUNT

    now = [1.2]
    clock = lambda: now[0]
    hub = LiveSensorHub(MOUNT, clock, ir_stop_enabled=False)
    hub._epoch(1)
    hub.operator(None)
    nav = UnifiedNavigation(hub, MOUNT, SimpleNamespace(emit=lambda *a, **k: None),
                            tmp_path, wheel_model=Axle(), scene_archive=False, clock=clock)
    nav.world.set_generation(1)
    nav.world.update_wheels([(1.,0,0,True),(1.1,0,0,True),(1.2,0,0,True)])
    texture = cv2.GaussianBlur(np.random.default_rng(23).integers(0,256,(H,W),dtype=np.uint8),(3,3),.7)
    depth = np.full((H,W),2000,np.uint16)
    nav.mapper.start()
    try:
        for cap in range(1,10):
            pkt = frame(cap,texture,depth)
            now[0] = pkt.color_exposure_s
            nav.frontend.updated.clear()
            assert nav.mapper.submit(pkt)
            assert nav.frontend.updated.wait(3.)
            visual = nav.mapper.latest()
            assert visual.cap == cap
            if cap >= 2:
                assert visual.quality == 'tracking'
            if cap == 2:
                assert nav.world.update_visual(visual)
        # No navigation tick has consumed vision since CAP2. The motor
        # callback immediately sees the mapper's fresh end-of-gap evidence.
        assert nav.world._visual_stamp == pytest.approx(1.2)
        nav.feedback(dict(timestamp=now[0],left_rpm=0.,right_rpm=0.))
        gap = nav.world.wheel_gap_decision
        assert gap.retained and gap.visual_used and gap.reason == 'stationary_visual_bridge'
        assert nav.world.update_visual(visual)
        assert not nav.world.update_visual(visual)
    finally:
        nav.mapper.close()
