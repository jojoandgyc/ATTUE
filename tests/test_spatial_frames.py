"""Coordinate ownership, exposure scope and decoupled board decisions, no hardware."""
from dataclasses import replace
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from attue.live_control import Route
from attue.live_mapping import LocalMapper, MappingResult
from attue.live_sensor import LiveSensorHub, SensorBatch
from attue.live_session import Navigation
from attue.perception import _mount_parameters, to_base
from attue.route_handoff import refresh_route
from attue.spatial_frames import (ACCEL, BASE, COLOR, GYRO, NATIVE_DEPTH, RigidEdge, TransformTree,
    apply_planar, camera_mount_edge, compose_planar, inverse_planar, odom_frame_id,
    route_frame_matches, sensor_tree, validate_wheel_axes)
from test_live_mapping import H, W, MOUNT, BINDING, frame


def calibration():
    native=dict(calibration_valid=True,device=BINDING['device'],depth_to_color_extrinsics={
        'rotation':np.eye(3).tolist(),'translation_mm':[10.,0.,0.]},
        color_intrinsics=BINDING['intrinsics'],color_distortion=BINDING['distortion'])
    binding=dict(BINDING,native_depth_binding=native)
    imu=dict(valid=True,serial=BINDING['device']['serial'],rotation_order='row_major_3x3',
        translation_unit='mm',gyro_unit='rad/s',accel_unit='m/s^2',
        direction='source_IMU_profile_to_target_active_COLOR_profile',
        sensors={key:dict(valid=True,rotation=np.eye(3).tolist(),translation_mm=[0.,20.,0.])
                 for key in ('gyro','accel')})
    return binding,imu


class SpatialFramesTest(unittest.TestCase):
    def test_metric_chain_matches_optical_projection_and_yaw(self):
        edge=camera_mount_edge(_mount_parameters(MOUNT))
        binding,imu=calibration()
        static=sensor_tree(edge,1,binding,imu)
        self.assertEqual(set(e.child for e in static.edges),{COLOR,NATIVE_DEPTH,GYRO,ACCEL})
        optical=(.1,.2,1.)
        xyz=static.lookup(BASE,COLOR)@np.r_[optical,1.]
        np.testing.assert_allclose(xyz[:3],to_base(optical,MOUNT))
        np.testing.assert_allclose(static.lookup(BASE,COLOR)[:3,:3]@np.array([0,0,1]),[1,0,0])
        np.testing.assert_allclose(static.lookup(BASE,COLOR)[:3,:3]@np.array([1,0,0]),[0,-1,0])
        np.testing.assert_allclose(static.lookup(COLOR,GYRO)[:3,3],[0,.02,0])
        np.testing.assert_allclose(static.lookup(COLOR,NATIVE_DEPTH)[:3,3],[.01,0,0])
        tf=static.at_odometry('session',(1,9),41,12.,(2.,3.,math.pi/2))
        scope=dict(session_id='session',epoch=(1,9),exposure_s=12.)
        target=tf.lookup(tf.root,COLOR,**scope)@np.r_[optical,1.]
        np.testing.assert_allclose(target[:2],apply_planar((2.,3.,math.pi/2),xyz[:2]))
        np.testing.assert_allclose(tf.lookup(COLOR,tf.root,**scope)@target,np.r_[optical,1.])
        np.testing.assert_allclose(compose_planar((2.,3.,.7),inverse_planar((2.,3.,.7))),[0,0,0],atol=1e-14)
        for changed in (dict(epoch=(1,10)),dict(session_id='other'),dict(exposure_s=12.01)):
            with self.assertRaises(ValueError):
                tf.lookup(tf.root,BASE,**dict(scope,**changed))

    def test_invalid_and_missing_edges_never_fall_back_to_identity(self):
        edge=camera_mount_edge(_mount_parameters(MOUNT))
        with self.assertRaises(ValueError):
            RigidEdge(BASE,COLOR,np.diag([1,1,-1]),(0,0,0))
        with self.assertRaises(ValueError):
            TransformTree(1,BASE,(edge,edge))
        with self.assertRaises(ValueError):
            TransformTree(1,BASE,(RigidEdge(GYRO,ACCEL,np.eye(3),(0,0,0)),))
        binding,imu=calibration()
        tf=sensor_tree(edge,1,binding,dict(imu,serial='wrong'))
        self.assertIsNone(tf.edge(GYRO))
        with self.assertRaises(ValueError):
            tf.lookup(BASE,GYRO)
        with self.assertRaises(ValueError):
            validate_wheel_axes(SimpleNamespace(motion=lambda l,r:(l+r,l-r)))
        validate_wheel_axes(SimpleNamespace(motion=lambda l,r:(l+r,r-l)))

    def test_camera_generation_rebind_removes_old_imu_until_requalified(self):
        hub=LiveSensorHub(MOUNT)
        binding,imu=calibration()
        hub.configure_spatial_frames()
        self.assertTrue(hub.bind_camera(1,binding,lambda:1))
        old=hub.bind_imu_calibration(imu,generation=1)
        self.assertIsNotNone(old.edge(GYRO))
        self.assertTrue(hub.bind_camera(2,binding,lambda:2))
        self.assertIsNone(hub.sensor_tf.edge(GYRO))
        self.assertIsNone(hub.bind_imu_calibration(imu,generation=1))
        self.assertEqual(hub.sensor_tf.generation,2)
        self.assertIsNotNone(hub.bind_imu_calibration(imu,generation=2).edge(GYRO))

    def test_mapper_checks_gyro_only_within_one_calibrated_provider_generation(self):
        binding,imu=calibration()
        tf=sensor_tree(camera_mount_edge(_mount_parameters(MOUNT)),1,binding,imu)
        mapper=LocalMapper(MOUNT,visual_only=True)
        image=np.zeros((H,W),np.uint8)
        depth=np.full((H,W),1500,np.uint16)
        def packet(cap,provider):
            return replace(frame(cap,image,depth),binding=binding,sensor_tf=tf,imu_generation=provider)
        step=dict(status='estimated',R_reference_from_next=np.eye(3),next_center_in_reference_m=(0.,0.,0.))
        with patch('attue.live_mapping._step',return_value=step), \
                patch('attue.live_mapping._imu_difference',side_effect=lambda *v:0. if v[3] is not None else None):
            self.assertFalse(mapper.process(packet(1,1)).imu_check_applied)
            self.assertTrue(mapper.process(packet(2,1)).imu_check_applied)
            self.assertFalse(mapper.process(packet(3,2)).imu_check_applied)
            self.assertTrue(mapper.process(packet(4,2)).imu_check_applied)

    def test_route_scope_is_checked_at_publication_and_while_active(self):
        nav=Navigation(Mock(execution_interlock=Mock(return_value=None)),MOUNT,Mock(),Path('/'),clock=lambda:12.1,require_scoped_tf=True,
                       route_decision_period_s=.1)
        nav.epoch=(1,2)
        obs=SimpleNamespace(camera_generation=1,epoch=2,cap=5,depth_exposure_s=12.,pose=(0.,0.,0.))
        static=sensor_tree(camera_mount_edge(_mount_parameters(MOUNT)),1,BINDING)
        plan=SimpleNamespace(cap=5,epoch=(1,2),frame_id=odom_frame_id((1,2)),map_stamp=12.,target_stamp=12.,
                             valid_until=12.25,action='straight',reason='fixture',target_id=(1,2,3))
        # Valid candidates with actual LocalPlan have other metadata; an invalid
        # tree must be refused before the ordinary publication/commit machinery.
        good=static.at_odometry(nav.local_odometry.session_id,nav.epoch,5,12.,obs.pose)
        route=Route(plan,obs,np.zeros((1,1),np.int8),tf=good)
        self.assertTrue(route_frame_matches(route,nav.local_odometry.session_id,nav.epoch))
        foreign=replace(route,tf=static.at_odometry('foreign',nav.epoch,5,12.,obs.pose))
        self.assertEqual(nav.active_route_interlock(foreign),'frame_scope_mismatch')
        self.assertEqual(nav._publish(foreign)[1],'frame_scope_mismatch')
        self.assertIsNone(nav._execution_candidate)
        self.assertIsNone(nav.route)
        self.assertIsNone(nav.active_route_interlock(route))
        nav.epoch=(1,3)
        self.assertEqual(nav.active_route_interlock(route),'localization_restarting')
        self.assertTrue(nav._route_decision_due(12.))
        nav._last_plan_started=12.
        self.assertFalse(nav._route_decision_due(12.05))
        self.assertTrue(nav._route_decision_due(12.10))

    def test_navigation_rate_limit_does_not_replace_an_accepted_route(self):
        now=[12.01]
        state={}
        hub=SimpleNamespace(authority=lambda:(1,(1,2,3)),
                            interlock=lambda now:None,
                            poll=lambda:SensorBatch((state['packet'],),(state['person'],),(),()))
        mapper=SimpleNamespace(latest=lambda:state['observation'])
        nav=Navigation(hub,MOUNT,Mock(),Path('/'),mapper=mapper,clock=lambda:now[0],
                       require_scoped_tf=True,route_decision_period_s=.1)
        grid=np.zeros((160,150),np.int8)
        people=np.zeros_like(grid,bool)
        depth=np.full((H,W),1500,np.uint16)
        sensors=sensor_tree(camera_mount_edge(_mount_parameters(MOUNT)),1,BINDING)
        def offer(cap,stamp):
            packet=frame(cap,np.zeros((H,W),np.uint8),depth)
            clock=round(stamp*1e6)
            state.update(packet=replace(packet,color_device_us=clock,depth_device_us=clock,
                color_exposure_s=stamp,depth_exposure_s=stamp,sensor_tf=sensors,
                prepared_layers=(grid,grid,people,np.empty((0,3)))),
                observation=MappingResult(cap,1,2,clock,clock,stamp,stamp,now[0],(0.,0.,0.),(0.,0.,0.),
                    'tracking','estimated',60,.1,None,grid,grid,people),
                person=SimpleNamespace(cap=cap,identity=(1,2,3),camera_generation=1,exposure_s=stamp,
                    published_s=now[0],xy=(2.5,0.),detector_received_s=stamp,range_received_s=stamp))
        offer(1,12.)
        mapper.submit=lambda packet:True
        nav.step()
        first=nav._execution_candidate
        self.assertIsNotNone(first)
        self.assertTrue(route_frame_matches(first,nav.local_odometry.session_id,(1,2)))
        now[0]=12.06
        offer(2,12.05)
        nav.step()
        self.assertIs(nav._execution_candidate,first)
        self.assertEqual(first.plan.map_stamp,12.)
        updated=refresh_route(first,state['packet'],None,(),None,
                              lambda *a,**k:((0.,0.,0.),(0.,0.)),now[0])
        self.assertIsNotNone(updated)
        self.assertEqual(updated.tf.exposure_s,12.05)
        self.assertTrue(route_frame_matches(updated,nav.local_odometry.session_id,(1,2)))
        now[0]=12.111
        offer(3,12.10)
        nav.step()
        self.assertEqual(nav._execution_candidate.plan.cap,3)