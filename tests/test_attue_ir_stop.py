"""Exercise actual ATTUE input wiring and the memory-backed wheel writer."""
import os
import sys
from queue import Queue
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from attue.live_board import LEGACY, preflight
from attue.live_sensor import LiveSensorHub, SensorSession
import test_fast_control_handoff2124 as fixtures
from test_live_pipeline import Trace
from test_perception import H, MOUNT, W, binding


class MemoryCamera:
    """Small camera seam keeping the real RGB-D owner and calibration checks."""

    capture_generation = 1
    _alignment_used = "software"
    device_summary = {"vid": 0x2bc5, "pid": 0x0800, "serial": "test-camera"}

    def __init__(self, *_args, **_kwargs):
        self._started = False

    def start(self):
        self._started = True

    def close(self):
        self._started = False

    def enable_early_rgb(self):
        return True

    def read_visual_with_timestamp(self, **_kwargs):
        raise AssertionError("the fixture must not read the RGB-D device")

    def sdk_device(self):
        return self

    def calibration_snapshot(self):
        registered = binding()
        native = registered["native_depth_binding"]
        return dict(native, schema="gemini335.native_depth.v1", model="gemini335",
                    coordinate_space="native_depth_optical", orientation_deg=0, width=W, height=H,
                    device=dict(self.device_summary), distortion=registered["distortion"],
                    depth_to_color_extrinsics=dict(rotation=[1.,0.,0.,0.,1.,0.,0.,0.,1.],
                                                   translation_mm=[0.,0.,0.]))


def confirm_gesture(gate, label, first_cap, start):
    hand = dict(label=label, score=.95, wrist=(.50,.35), palm=(.50,.30))
    if label == "Thumb_Up":
        hand["thumb_up_pose"] = dict(valid=True, reason="confirmed", finger_tip_ratios=[.5]*4,
                                    thumb_up_ratio=.5, thumb_ip_angle_deg=170.)
    for offset in range(5):
        stamp = start + offset*.125
        gate.observe(label, stamp, first_cap+offset, (1,3,5), stamp, .95, hands=[hand])


@unittest.skipUnless((LEGACY / "continuous_follow/runtime.py").is_file(),
                     "requires shared runtime source, with devices mocked")
class AttueIrStopTest(unittest.TestCase):
    def configuration(self, enabled):
        cwd = os.getcwd()
        try:
            with (
                patch.dict(os.environ),
                patch.object(sys,"path",list(sys.path)),
                patch("rknnlite.api.RKNNLite",side_effect=AssertionError("unexpected NPU model startup")),
            ):
                config = preflight(LEGACY, ir_stop_enabled=enabled)
        finally:
            os.chdir(cwd)
        for section in ("camera", "astra_depth"):
            config.parser.set(section,"width",str(W))
            config.parser.set(section,"height",str(H))
        return config

    def boot(self, config, hub, peripheral, exercise=lambda runtime: None):
        """Patch the legacy model/worker loop around its actual Inputs owner."""
        def run(runtime):
            try:
                runtime.inputs.open()
                runtime.events.emit("startup")
                exercise(runtime)
            finally:
                runtime.inputs.close()

        session = SensorSession(LEGACY, config.parser, Trace(), hub, session_lock_held=True)
        with patch.object(sys,"path",[str(LEGACY),*sys.path]):
            from car_control_modular import gemini335_rgbd
            from continuous_follow.runtime import ContinuousRuntime

            with (
                patch.dict(sys.modules,{"ir_hal":peripheral}),
                patch.object(gemini335_rgbd,"Gemini335Runtime",side_effect=MemoryCamera) as camera,
                patch.object(ContinuousRuntime,"run",run),
                patch.object(ContinuousRuntime,"_open",
                             side_effect=AssertionError("unexpected model/owner startup")),
                patch("rknnlite.api.RKNNLite",side_effect=AssertionError("unexpected NPU model startup")),
            ):
                session._run()
        self.assertTrue(session.done.is_set())
        return session,camera

    @staticmethod
    def ir_hal():
        peripheral = SimpleNamespace(IDX_0=0, IDX_1=1, IDX_2=2,
                                     init=Mock(return_value=0), is_triggered=Mock(return_value=False),
                                     deinit=Mock())
        return SimpleNamespace(IR=peripheral,IR_BACKEND="iio")

    def test_default_rejects_failed_init_and_missing_module(self):
        config = self.configuration(True)
        broken = self.ir_hal()
        broken.IR.init.return_value = -1
        for peripheral, detail in ((broken,"IR传感器初始化失败"),(None,"ir_hal")):
            with self.subTest(detail=detail):
                hub = LiveSensorHub(MOUNT,fixtures.Clock())
                session,camera = self.boot(config,hub,peripheral)
                camera.assert_called_once()
                self.assertFalse(session.ready.is_set())
                self.assertIsNotNone(session.error)
                self.assertIn(detail,str(session.error))
        broken.IR.init.assert_called_once()
        broken.IR.is_triggered.assert_not_called()

    def test_mismatched_input_and_hub_configuration_refuses_before_camera(self):
        config = self.configuration(True)
        hub = LiveSensorHub(MOUNT,fixtures.Clock(),ir_stop_enabled=False)
        peripheral = self.ir_hal()
        session,camera = self.boot(config,hub,peripheral)
        camera.assert_not_called()
        peripheral.IR.init.assert_not_called()
        self.assertFalse(session.ready.is_set())
        self.assertIsInstance(session.error,RuntimeError)

    def test_disabled_skips_missing_ir_and_reports_open_palm_in_the_real_inputs_owner(self):
        config = self.configuration(False)
        clock = fixtures.Clock()
        hub = LiveSensorHub(MOUNT,clock,ir_stop_enabled=False)

        def exercise(runtime):
            self.assertFalse(runtime.inputs.sensors.config.ir_enable)
            self.assertIsNone(runtime.inputs.sensors.ir)
            self.assertIsNone(runtime.inputs.obstacle_reason())
            self.assertEqual(hub.interlock(),"gesture_waiting")
            confirm_gesture(runtime.gesture_gate,"Thumb_Up",1,1.)
            runtime._gesture_identity_confirmed = True
            self.assertEqual(runtime.gesture_gate.state,"RUNNING")
            self.assertIsNone(runtime.inputs.obstacle_reason())
            self.assertEqual(hub.interlock(),"identity_unconfirmed")
            confirm_gesture(runtime.gesture_gate,"Open_Palm",6,2.)
            self.assertEqual(runtime.gesture_gate.state,"PAUSED")
            self.assertIsNone(runtime.inputs.obstacle_reason())
            self.assertEqual(hub.interlock(),"gesture_paused")
            self.assertTrue(hub.gesture_paused())

        with patch.object(hub,"infrared",wraps=hub.infrared) as sample:
            session,camera = self.boot(config,hub,None,exercise)
        camera.assert_called_once()
        sample.assert_not_called()
        self.assertIsNone(session.error,str(session.error))
        self.assertTrue(session.ready.is_set())

    def test_default_keeps_front_side_and_stale_sample_reasons(self):
        config = self.configuration(True)
        clock = fixtures.Clock()
        hub = LiveSensorHub(MOUNT,clock)
        peripheral = self.ir_hal()
        samples = Queue()
        active = [1]
        blocked, entered, release = Event(), Event(), Event()

        def read(index):
            if blocked.is_set():
                entered.set()
                if not release.wait(1.):
                    raise RuntimeError("fixture did not release infrared read")
            return index == active[0]

        peripheral.IR.is_triggered.side_effect = read
        infrared = hub.infrared

        def record(reason, stamp):
            infrared(reason, stamp)
            samples.put(reason)

        def exercise(runtime):
            self.assertTrue(runtime.inputs.sensors.config.ir_enable)
            confirm_gesture(runtime.gesture_gate,"Thumb_Up",1,1.)
            runtime._gesture_identity_confirmed = True
            self.assertEqual(samples.get(timeout=1.),"front_ir")
            self.assertEqual(runtime.inputs.obstacle_reason(),"front_ir")
            self.assertEqual(hub.interlock(),"front_ir")
            clock.advance()
            active[0] = 2
            while samples.get(timeout=1.) == "front_ir":
                pass
            self.assertEqual(runtime.inputs.obstacle_reason(),"side_ir")
            self.assertEqual(hub.interlock(),"side_ir")
            blocked.set()
            try:
                self.assertTrue(entered.wait(1.))
                clock.now += .16
                reads = peripheral.IR.is_triggered.call_count
                self.assertEqual(runtime.inputs.obstacle_reason(),"ir_stale")
                self.assertEqual(hub.interlock(),"ir_stale")
                self.assertEqual(peripheral.IR.is_triggered.call_count,reads)
            finally:
                release.set()

        with patch.object(hub,"infrared",side_effect=record):
            session,camera = self.boot(config,hub,peripheral,exercise)
        self.assertIsNone(session.error,str(session.error))
        camera.assert_called_once()
        peripheral.IR.init.assert_called_once()
        peripheral.IR.deinit.assert_called_once()

    def test_iio_read_failure_has_no_success_stamp_and_recovers_on_real_clear(self):
        config = self.configuration(True)
        clock = fixtures.Clock()
        hub = LiveSensorHub(MOUNT,clock)
        peripheral = self.ir_hal()
        fail = Event()
        fail.set()
        peripheral.IR_TRIGGER_VALUE = 0
        peripheral._IDX_TO_IIO_PATH = {0:"right",1:"front",2:"left"}

        def raw(path):
            if fail.is_set() and path == "front":
                raise OSError("simulated IIO read failure")
            return 1

        peripheral._read_iio_value = Mock(side_effect=raw)
        samples = Queue()
        infrared = hub.infrared

        def record(reason, stamp):
            infrared(reason, stamp)
            samples.put(reason)

        def exercise(runtime):
            sampler = runtime.inputs.ir_sampler
            self.assertEqual(samples.get(timeout=1.),"ir_unavailable")
            self.assertEqual(hub.infrared_interlock(),"ir_unavailable")
            self.assertIsNone(sampler.last_sample)
            clock.advance()
            fail.clear()
            while samples.get(timeout=1.) == "ir_unavailable":
                pass
            self.assertEqual(sampler.last_sample,clock())
            self.assertIsNone(hub.infrared_interlock())

        with patch.object(hub,"infrared",side_effect=record):
            session,_camera = self.boot(config,hub,peripheral,exercise)
        self.assertIsNone(session.error,str(session.error))
        logs = [row for event,row in session.events.rows if event == "attue_ir_sample"]
        self.assertEqual([row["result"] for row in logs],["ir_unavailable","clear"])
        self.assertIsNone(logs[0]["sampled_at"])
        self.assertIn("simulated IIO read failure",logs[0]["error"])
        self.assertEqual(logs[1]["sampled_at"],clock())
        peripheral.IR.is_triggered.assert_not_called()

    def test_http_cached_response_cannot_refresh_the_last_clear_reading(self):
        config = self.configuration(True)
        clock = fixtures.Clock()
        hub = LiveSensorHub(MOUNT,clock)
        peripheral = self.ir_hal()
        peripheral.IR_BACKEND = "http"
        peripheral._last_read_ts = 0.
        peripheral._mapped_triggered = lambda status: status
        attempts = Queue()
        events = Queue()
        status = dict(front=False,left=False,right=False)

        def read(*, force):
            self.assertTrue(force)
            if peripheral._last_read_ts == 0.:
                peripheral._last_read_ts = clock()
            return status

        peripheral._read_status = Mock(side_effect=read)

        def exercise(runtime):
            self.assertEqual(events.get(timeout=1.)["result"],"clear")
            clock.now += .16
            cached = events.get(timeout=1.)
            self.assertEqual(cached["result"],"ir_unavailable")
            self.assertIsNone(cached["sampled_at"])
            self.assertEqual(cached["last_sample_at"],10.)
            self.assertEqual(attempts.get(timeout=1.),(None,10.))
            self.assertTrue(attempts.empty())
            self.assertEqual(runtime.inputs.obstacle_reason(),"ir_stale")

        infrared = hub.infrared
        emit = Trace.emit

        def record(reason, stamp):
            infrared(reason, stamp)
            attempts.put((reason,stamp))

        def trace(writer, event, **values):
            emit(writer,event,**values)
            if event == "attue_ir_sample":
                events.put(values)

        with patch.object(hub,"infrared",side_effect=record), patch.object(Trace,"emit",trace):
            session,_camera = self.boot(config,hub,peripheral,exercise)
        self.assertIsNone(session.error,str(session.error))
        peripheral.IR.is_triggered.assert_not_called()

    def test_disabled_valid_target_moves_then_obstacle_or_palm_stops_the_real_writer(self):
        config = self.configuration(False)

        def without_ir(mount, clock):
            return LiveSensorHub(mount,clock,ir_stop_enabled=config.ir_stop_enabled)

        for protection in ("obstacle","gesture"):
            with self.subTest(protection=protection):
                fixture = fixtures.FastControlHandoffTest()
                self.addCleanup(fixture.doCleanups)
                with patch.object(fixtures,"LiveSensorHub",without_ir):
                    fixture.setUp()
                self.assertIsNone(fixture.hub._ir)
                self.assertGreater(min(fixture.tick()),0)
                if protection=="obstacle":
                    cells = fixture.grid.copy()
                    cells[78:82,32:36] = 1
                    pair = fixture.tick(metric=False,cells=cells)
                else:
                    fixture.hub.operator("gesture_paused")
                    pair = fixture.tick()
                self.assertEqual(pair,(0,0))
                self.assertTrue(fixture.motor.commands[-1].stop)
                self.assertIsNone(fixture.hub._ir)


if __name__ == "__main__":
    unittest.main()
