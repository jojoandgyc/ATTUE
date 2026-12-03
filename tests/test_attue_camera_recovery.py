"""Replay Gemini owner health transitions using a fake device, with no hardware access."""
from copy import deepcopy
from threading import Event, Lock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from attue.live_sensor import CameraRecovery, LiveSensorHub
from test_perception import MOUNT, binding, target


class CameraRecoveryTest(TestCase):
    def setUp(self):
        self.now = 1.
        self.hub = LiveSensorHub(MOUNT, lambda: self.now)
        self.cal = binding()
        self.device = object()
        self.inputs = SimpleNamespace(capture_generation=1, latest_registered_source=None,
                                      camera=SimpleNamespace(sdk_device=lambda: self.device),
                                      obstacle_preview_binding=lambda: deepcopy(self.cal))
        self.log = Mock()
        self.bind = CameraRecovery(self.inputs, self.hub, self.log)
        self.raw = {}
        self.diag = {}
        imu = SimpleNamespace(device=self.device, diagnostics=lambda: self.diag,
                              config=SimpleNamespace(max_age_sec=.18, startup_timeout_sec=2.),
                              raw_snapshot=lambda: self.raw)
        self.run = SimpleNamespace(stop_event=Event(), lock=Lock(), camera_imu=imu,
                                   _imu_camera_calibration=dict(valid=True, serial=self.cal['device']['serial']),
                                   _imu_optical_rotation=object(), gesture_gate=Mock(),
                                   _gesture_zone_blocked_at=.5, _gesture_identity_confirmed=True)

    def health(self, state='running'):
        self.bind.check(dict(state=state,generation=self.inputs.capture_generation), self.run)

    def break_stream(self):
        self.hub.operator(None)
        self.inputs.capture_generation = 2
        self.assertEqual(self.hub.interlock(), 'camera_rebinding')
        self.health('recovering')
        self.now += .05
        self.inputs.latest_registered_source = (2, self.now)

    def next_pair(self):
        self.now += .04
        self.inputs.latest_registered_source = (self.inputs.capture_generation, self.now)
        self.health()

    def test_recovered_stream_requires_new_pair_and_new_gesture(self):
        self.break_stream()
        self.raw.update(accel=dict(timestamp=self.now), gyro=dict(timestamp=.99))
        self.health()
        self.assertEqual(self.hub.interlock(), 'camera_rebinding')
        self.raw['gyro']['timestamp'] = self.now
        self.inputs.latest_registered_source = (1, self.now)
        self.health()
        self.assertEqual(self.bind.generation,1)
        self.next_pair()
        self.assertEqual(self.bind.generation,2)
        self.assertTrue(self.bind.use_imu)
        self.assertFalse(self.run._gesture_identity_confirmed)
        self.run.gesture_gate.reject_start.assert_called_once()
        self.assertEqual(self.hub.interlock(), 'camera_rebound_requires_new_gesture')
        event = dict(accepted=True,reason='start_gesture_confirmed',owner=[1,3,5],captured_at=self.now,capture_id=19)
        self.hub.confirm_rebound_gesture(event)
        self.assertEqual(self.hub.interlock(), 'camera_rebound_requires_new_gesture')
        self.now += .1
        self.hub.image(20,self.now,2,object())
        row = target(20,self.now)
        self.hub.target(row['target'],row['candidates'])
        self.hub.confirm_rebound_gesture(dict(event,captured_at=self.now,capture_id=20,owner=[1,3,7]))
        self.assertEqual(self.hub.interlock(), 'camera_rebound_requires_new_gesture')
        self.hub.confirm_rebound_gesture(dict(event,captured_at=self.now,capture_id=19))
        self.assertEqual(self.hub.interlock(), 'camera_rebound_requires_new_gesture')
        self.hub.confirm_rebound_gesture(dict(event,captured_at=self.now,capture_id=20))
        self.assertEqual(self.hub.interlock(), 'gesture_identity_unconfirmed')
        self.hub.operator(None)
        self.assertEqual(self.hub.interlock(), 'ir_stale')  # other interlocks still apply

    def test_imu_degradation_only_does_not_terminate_running_camera(self):
        self.diag.update(disabled_reason='runtime_no_accel_sample',cleanup_error='property 2020')
        self.health()
        self.run.gesture_gate.reject_start.assert_not_called()
        self.assertEqual(self.hub.interlock(), 'sensor_starting')
        self.log.emit.assert_not_called()

    def test_exhausted_or_unretired_handles_report_actionable_end(self):
        self.break_stream()
        with self.assertRaisesRegex(RuntimeError,'程序退出'):
            self.bind.check(dict(state='exhausted', generation=2, last_error='property 42'),self.run)
        self.assertEqual(self.hub.interlock(),'camera_recovery_exhausted')
        self.assertEqual(self.log.emit.call_args.kwargs['detail'], 'property 42')

    def test_rebound_with_cleanly_disabled_imu_uses_visual_and_wheels(self):
        self.break_stream()
        self.diag.update(disabled_reason="runtime_no_accel_sample", cleanup_pending=False)
        self.health()
        self.next_pair()
        self.assertFalse(self.bind.use_imu)
        self.assertFalse(self.run._camera_imu_controls_heading)
        self.assertEqual(self.bind.generation, 2)
        self.assertFalse(self.log.emit.call_args.kwargs['paired_imu'])
        self.assertEqual(self.hub.interlock(), 'camera_rebound_requires_new_gesture')

    def test_one_recovered_pair_then_dropout_cannot_resume(self):
        self.break_stream()
        self.health()
        self.now += 2.1
        with self.assertRaisesRegex(RuntimeError,'RGB-D'):
            self.health()
        self.assertEqual(self.hub.interlock(),'camera_rebind_data_timeout')

    def test_rebound_without_imu_provider_is_allowed(self):
        self.break_stream()
        self.run.camera_imu = None
        self.health()
        self.next_pair()
        self.assertFalse(self.bind.use_imu)
        self.assertEqual(self.bind.generation, 2)

    def test_missing_fresh_gyro_only_disables_imu(self):
        self.break_stream()
        self.raw.update(accel=dict(timestamp=self.now), gyro=dict(timestamp=.8))
        self.health()
        self.next_pair()
        self.assertFalse(self.bind.use_imu)
        self.assertEqual(self.bind.generation, 2)

    def test_replaced_device_or_changed_calibration_cannot_reuse_old_binding(self):
        self.break_stream()
        self.raw.update(accel=dict(timestamp=self.now), gyro=dict(timestamp=self.now))
        self.health()
        self.cal['device']['serial']='new'
        with self.assertRaisesRegex(RuntimeError,'calibration|binding'):
            self.next_pair()
        self.assertEqual(self.hub.interlock(),'camera_calibration_changed')

    def test_restarted_stream_with_unclean_imu_handles_closes(self):
        self.break_stream()
        self.diag.update(disabled_reason='runtime_no_accel_sample',cleanup_error='property 2020')
        with self.assertRaisesRegex(RuntimeError,'2020'):
            self.health()
        self.assertEqual(self.hub.interlock(),'camera_imu_handles_retained')
