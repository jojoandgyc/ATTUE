"""Dummy clocks and motor only. No camera/serial imports or device construction."""
from collections import deque
from contextlib import nullcontext, redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
import json
import os
import sys
import time
import unittest

from attue.live_board import clocked_loop, prune_run_logs, shutdown_motor


class Clock:
    def __init__(self):
        self.t=2.
        self.stopped=False
    def __call__(self): return self.t
    def wait(self,seconds): self.t+=seconds
    def is_set(self): return self.stopped


class Log:
    def __init__(self): self.events=[]
    def emit(self,event,**values): self.events.append((event,values))


class Recovering(RuntimeError):
    pass


class Cancel(RuntimeError):
    pass


def intent(seq,*fields,stop):
    return SimpleNamespace(sequence=seq,reason=fields[-1],stop=stop)


class Motor:
    def __init__(self,clock,pairs=()):
        self.clock=clock
        self.pairs=deque(pairs)
        self.writes=[]
        self.ack=True
        self.feedback_recovery_active=False
        self.communication_fault=None
    def write(self,cmd):
        self.writes.append(cmd)
        return {"dispatched":True,"acknowledged":self.ack}
    def feedback(self):
        self.clock.wait(.005)
        entry=self.pairs.popleft() if self.pairs else (0,0)
        if isinstance(entry,Exception): raise entry
        return dict(timestamp=self.clock(),left_rpm=entry[0],right_rpm=entry[1])
    def set_gesture_paused(self,state):
        self.paused=state


class BoardTest(unittest.TestCase):
    def test_log_retention_keeps_three_and_excludes_unrelated_entries(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            paths=[root/f"run_20260101_00000{i}_aabbccdd" for i in range(5)]
            for path in paths:
                path.mkdir()
            (root/"imported_notes").mkdir()
            (root/"run_20270101_000000_aabbccdd").symlink_to(paths[0],target_is_directory=True)
            (root/"run_20270101_000000_eeff0011").touch()
            with patch("attue.live_board.subprocess.run") as trash:
                prune_run_logs(root)
                trash.assert_called_once_with(["gio","trash","--",str(paths[1]),str(paths[0])],
                                              check=True,timeout=10.)
                trash.reset_mock()
                # A just-created run must survive even if the wall clock changed.
                prune_run_logs(root,current=paths[0])
                trash.assert_called_once_with(["gio","trash","--",str(paths[2]),str(paths[1])],
                                              check=True,timeout=10.)

    @unittest.skipUnless(Path("/home/topeet/Desktop/rk_car_runtime_module").is_dir(),"board configuration")
    def test_field_gesture_starts_and_resumes_on_thumb_up(self):
        from attue.live_board import LEGACY, preflight
        self.addCleanup(os.chdir,os.getcwd())
        with patch.dict(os.environ), patch.object(sys,"path",list(sys.path)):
            board=preflight(LEGACY)
            from continuous_follow.config import gesture_config, sensor_config
            from continuous_follow.gesture import GestureGate, THUMB_UP, CLOSED_FIST, OPEN_PALM
            cfg=gesture_config(board.parser)
            self.assertEqual(cfg.resume_gesture,THUMB_UP)
            self.assertTrue(cfg.thumb_rotation_normalize)
            self.assertFalse(cfg.fist_classifier_path)
            self.assertTrue(board.ir_stop_enabled)
            self.assertIs(board.info["body_follow_enabled"],False)
            self.assertEqual(board.info["navigation_mode"],"unified")
            self.assertTrue(sensor_config(board.parser,execute=True).ir_enable)
            gate=GestureGate(cfg)
            for i,(label,state) in enumerate(((CLOSED_FIST,"WAITING"),(THUMB_UP,"RUNNING"),
                                              (OPEN_PALM,"PAUSED"),(CLOSED_FIST,"PAUSED"),
                                              (THUMB_UP,"RUNNING"))):
                hand=dict(label=label,score=.95,wrist=(.50,.35),palm=(.50,.30))
                if label==THUMB_UP:
                    hand["thumb_up_pose"]=dict(valid=True,reason="confirmed",finger_tip_ratios=[.5]*4,
                                              thumb_up_ratio=.5,thumb_ip_angle_deg=170.)
                for j in range(5):
                    t=1.+i+j*.125
                    gate.observe(label,t,1+5*i+j,(1,1,7),t,.95,hands=[hand])
                self.assertEqual(gate.state,state,label)

    def test_shutdown_distinguishes_stop_ack_and_two_distinct_after_ack_samples(self):
        clock=Clock()
        motor=Motor(clock,[(0,0),(1,0),(0,0),(0,0)])
        log=Log()
        result=shutdown_motor(motor,intent,7,log,Recovering,clock=clock,sleep=clock.wait)
        self.assertEqual(motor.writes[0].reason,"shutdown")
        self.assertTrue(result["stop_acknowledged"])
        self.assertEqual([d["consecutive_zero"] for k,d in log.events if k=="attue_stop_feedback"],[1,0,1,2])

    def test_shutdown_never_confirms_stale_readings_and_preserves_ack(self):
        clock=Clock()
        motor=Motor(clock)
        motor.feedback=lambda: dict(timestamp=2.,left_rpm=0,right_rpm=0)
        status={"stop_acknowledged":False}
        with self.assertRaisesRegex(RuntimeError,"unconfirmed"):
            shutdown_motor(motor,intent,1,Log(),Recovering,clock=clock,sleep=clock.wait,outcome=status)
        self.assertTrue(status["stop_acknowledged"])
        motor.ack=False
        with self.assertRaisesRegex(RuntimeError,"not acknowledged"):
            shutdown_motor(motor,intent,2,Log(),Recovering,clock=clock,sleep=clock.wait)

    def test_period_and_feedback_quarantine(self):
        clock=Clock()
        motor=Motor(clock)
        feedback_times=[]
        ticks=[]
        history=[1]
        def feedback():
            ts=clock()
            feedback_times.append(ts)
            clock.wait(.025)
            if len(feedback_times)==2:
                motor.feedback_recovery_active=True
                raise Recovering("active")
            motor.feedback_recovery_active=False
        def tick():
            self.assertFalse(motor.feedback_recovery_active)
            ticks.append(clock())
        barriers=[]
        exe=SimpleNamespace(motor=motor,state=SimpleNamespace(error=None,invalidate_wheels=barriers.append),tick=tick,feedback=feedback,
                            history=history,last_pair=(5,5),not_before=0.)
        sensors=SimpleNamespace(done=SimpleNamespace(is_set=lambda:False),hub=SimpleNamespace(gesture_paused=lambda:True))
        clocked_loop(exe,sensors,clock,SimpleNamespace(feedback=Recovering,cancel=Cancel),Log(),
                     duration=.62,clock=clock)
        self.assertGreaterEqual(len(ticks),8)
        self.assertGreaterEqual(len(feedback_times),6)
        self.assertLess(max(b-a for a,b in zip(feedback_times,feedback_times[1:])),.149)
        self.assertTrue(motor.paused)
        self.assertEqual(history,[])
        self.assertTrue(barriers)

    def test_navigation_failure_propagates(self):
        clock=Clock()
        exe=SimpleNamespace(motor=Motor(clock),state=SimpleNamespace(error="bad frame"))
        sensor=SimpleNamespace(done=SimpleNamespace(is_set=lambda:False))
        with self.assertRaisesRegex(RuntimeError,"navigation worker failed"):
            clocked_loop(exe,sensor,clock,None,Log(),clock=clock)

    def test_cli_selects_ir_once_for_check_and_drive(self):
        import attue.live_board as board

        def configuration(_root, *, ir_stop_enabled):
            return SimpleNamespace(info=dict(ir_stop_enabled=ir_stop_enabled))

        with patch.object(board,"preflight",side_effect=configuration) as preflight, \
                patch.object(board,"run_board",return_value=0) as drive:
            for mode in ("--check","--drive"):
                for options, expected_ir in (((),True),(("--no-ir-stop",),False),((),True)):
                    for exploration in (False,True):
                        with self.subTest(mode=mode, options=options, exploration=exploration):
                            arguments = [mode,*options,*(("--exploration",) if exploration else ())]
                            drive.reset_mock()
                            with redirect_stdout(io.StringIO()) as output:
                                self.assertEqual(board.main(arguments),0)
                            preflight.assert_called_with(board.LEGACY,ir_stop_enabled=expected_ir)
                            if mode == "--check":
                                info=json.loads(output.getvalue())
                                self.assertIs(info["ir_stop_enabled"],expected_ir)
                                self.assertIs(info.get("exploration_candidate",False),exploration)
                                drive.assert_not_called()
                            else:
                                self.assertIs(drive.call_args.args[1].info["ir_stop_enabled"],expected_ir)
                                self.assertIs(drive.call_args.kwargs.get("exploration",False),exploration)

    def test_follow_shadow_flag_is_diagnostic_only(self):
        import attue.live_board as board

        with patch.object(board,"preflight",side_effect=lambda *a,**kw:SimpleNamespace(info={})), \
                patch.object(board,"run_board",return_value=0) as drive, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(board.main(["--check","--follow-shadow"]),0)
            cfg=json.loads(out.getvalue())
            self.assertIs(cfg["follow_shadow_enabled"],True)
            self.assertIs(cfg["follow_shadow_actuation"],False)
            drive.assert_not_called()
            self.assertEqual(board.main(["--drive","--follow-shadow"]),0)
            info = drive.call_args.args[1].info
            self.assertEqual(info["navigation_mode"], "legacy")
            self.assertTrue(info["follow_shadow_enabled"])
            self.assertFalse(info["follow_shadow_actuation"])

    def test_unified_default_and_explicit_body_comparisons(self):
        import attue.live_board as board

        cfg = SimpleNamespace(info={"body_follow_enabled":True})
        with patch.object(board,"preflight",return_value=cfg), \
                patch.object(board,"run_board",return_value=0) as drive:
            for flags, enabled in (([],False),(["--no-body-follow"],False),(["--body-follow"],True)):
                with self.subTest(flags=flags):
                    self.assertEqual(board.main(["--drive",*flags]),0)
                    self.assertIs(drive.call_args.args[1].info["body_follow_enabled"],enabled)
                    self.assertEqual(drive.call_args.args[1].info["navigation_mode"], "legacy" if flags else "unified")

    def test_archive_and_trace_flags_do_not_change_ir_or_gesture_configuration(self):
        import attue.live_board as board

        parser=Mock()
        cfg=SimpleNamespace(info={"ir_stop_enabled":True,"gesture_resume":"thumb_up"},parser=parser)
        with patch.object(board,"preflight",return_value=cfg) as preflight, \
                patch.object(board,"run_board") as drive, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(board.main(["--check","--trace-visual","--no-pointcloud",
                                         "--no-scene-archive","--no-vio-archive"]),0)
        preflight.assert_called_once_with(board.LEGACY,ir_stop_enabled=True)
        drive.assert_not_called()
        parser.set.assert_called_once_with("continuous_follow","gemini_vio_record","false")
        info=json.loads(out.getvalue())
        self.assertIs(info["visual_trace"],True)
        self.assertEqual(info["gesture_resume"],"thumb_up")
        for key in ("coarse_pointcloud_enabled","scene_archive_enabled","vio_archive_enabled"):
            self.assertIs(info[key],False)

    @unittest.skipUnless(Path("/home/topeet/Desktop/rk_car_runtime_module").is_dir(),"board configuration")
    def test_actual_preflight_applies_switch_when_modules_section_is_absent(self):
        from attue.live_board import LEGACY, preflight

        self.addCleanup(os.chdir,os.getcwd())
        with patch.dict(os.environ), patch.object(sys,"path",[str(LEGACY),*sys.path]):
            from continuous_follow import config
            original=config.read_config

            def without_modules(*args):
                parsed=original(*args)
                parsed.remove_section("modules")
                return parsed

            with patch.object(config,"read_config",side_effect=without_modules):
                disabled=preflight(LEGACY,ir_stop_enabled=False)
                self.assertFalse(config.sensor_config(disabled.parser,execute=True).ir_enable)
                self.assertFalse(disabled.info["ir_stop_enabled"])
                default=preflight(LEGACY)
                self.assertTrue(config.sensor_config(default.parser,execute=True).ir_enable)
                self.assertTrue(default.info["ir_stop_enabled"])

    def test_pre_side_plan_withdrawal_retains_only_trusted_feedback(self):
        from car_control_modular.mssd_motor import MotionWriteCancelled
        from attue.pair_withdrawal import GuardedPairWithdrawal
        for condition in ("healthy","uncertain","unverified","stale"):
            with self.subTest(condition=condition):
                clock,log=Clock(),Log()
                motor=Motor(clock)
                motor.diagnostics=lambda:dict(rx_uncertain=condition=="uncertain",first_fault=None,
                                             motion_write_fault=None,parking_release_fault=None)
                history=[(clock()-(.2 if condition=="stale" else 0),7.,24.,True)]
                invalidations=[]
                exe=SimpleNamespace(motor=motor,sequence=5,state=SimpleNamespace(
                    error=None,invalidate_wheels=invalidations.append),feedback=lambda:None,
                    history=history,last_pair=(7,24),not_before=clock(),intent_type=intent)
                def veto():
                    exe.tick=lambda:None
                    if condition=="unverified":
                        raise MotionWriteCancelled("execution_pair_preview_braking")
                    raise GuardedPairWithdrawal("execution_pair_preview_braking",None,None,clock(),
                                                 before_first_speed=True)
                exe.tick=veto
                sensors=SimpleNamespace(done=SimpleNamespace(is_set=lambda:False),
                                        hub=SimpleNamespace(gesture_paused=lambda:False))
                clocked_loop(exe,sensors,clock,SimpleNamespace(feedback=Recovering,cancel=MotionWriteCancelled),
                             log,duration=.06,clock=clock)
                retained=condition=="healthy"
                self.assertEqual(bool(history),retained)
                self.assertEqual(bool(invalidations),not retained)
                self.assertEqual([w.reason for w in motor.writes],["attue_pair_withdrawn"])
                records=[row for kind,row in log.events if kind=="attue_pair_withdrawn"]
                self.assertEqual(len(records),1)
                self.assertEqual(records[0]["feedback_history_retained"],retained)

    @unittest.skipUnless(Path("/home/topeet/Desktop/rk_car_runtime_module").is_dir(),
                         "board module layout required for fake end-to-end wiring")
    def test_complete_board_owner_stops_before_any_worker_closes(self):
        import attue.live_board as board
        sys.path.insert(0,str(board.LEGACY))
        imports=[]
        class FakeMotor:
            communication_fault=None
            feedback_recovery_active=False
            def __init__(self,*a): pass
            def open(self): imports.append("motor_open")
            def close(self): imports.append("motor_close")
            def set_gesture_paused(self,p): pass
            def write(self,cmd):
                imports.append(cmd.reason)
                return dict(acknowledged=True,dispatched=True)
            def feedback(self):
                return dict(timestamp=time.monotonic(),left_rpm=0,right_rpm=0)
        class Sensors:
            error=None
            def __init__(self,root,parser,log,hub,**kw):
                self.hub=hub
                imports.append(("ir_stop_enabled",hub.ir_stop_enabled))
                self.done=SimpleNamespace(is_set=lambda:False)
                self.ready=SimpleNamespace(wait=lambda timeout:True)
            def start(self): imports.append("sensors_open")
            def close(self): imports.append("sensors_close")
        class Navigation:
            error=None
            def __init__(self,hub,mount,log,out,*,start_clear_m,wheel_model,motion_since,visible_alignment,pointcloud):
                self.clear=start_clear_m
                self.alignment=visible_alignment
            def start(self): imports.append(("nav_open",self.clear,self.alignment))
            def close(self): imports.append("nav_close")
            def read(self,now): return None,"gesture_waiting"
            def feedback(self,row): pass
            def motion_attempted(self): pass
        config=SimpleNamespace(controller=SimpleNamespace(max_rpm=60),model=SimpleNamespace(max_rpm=60),
                               motor=SimpleNamespace(port="fake"),parser=None,mount={},
                               info={"ir_stop_enabled":False,"navigation_mode":"legacy"},ir_stop_enabled=False)
        with TemporaryDirectory() as tmp, patch.object(board,"ROOT",Path(tmp)), \
                patch.object(board,"shared_owners",lambda port:nullcontext()), \
                patch("continuous_follow.hardware.BoardMotor",FakeMotor), \
                patch("attue.live_sensor.SensorSession",Sensors), patch("attue.live_session.Navigation",Navigation), \
                patch.object(board,"prune_run_logs") as prune:
            result=board.run_board(board.LEGACY,config,.06,1.0)
            run=next(Path(tmp).glob("runs/run_*"))
            prune.assert_called_once_with(run.parent,current=run)
            outcome=json.loads((run/"terminal.json").read_text())
            events=[json.loads(line) for line in (run/"events.jsonl").read_text().splitlines()]
        self.assertEqual(result,0)
        self.assertTrue(outcome["stop_acknowledged"])
        self.assertEqual(outcome['exit_reason'],'duration_elapsed')
        self.assertIn(("nav_open",1.,True),imports)
        self.assertIn(("ir_stop_enabled",False),imports)
        configured=next(row for row in events if row["event"]=="attue_session_config")
        self.assertIs(configured["config"]["ir_stop_enabled"],False)
        timed=next(row for row in events if row["event"]=="attue_session_stop")
        self.assertEqual((timed["reason"],timed["requested_duration_s"]),("duration_elapsed",.06))
        self.assertLess(imports.index("shutdown"),imports.index("motor_close"))
        self.assertLess(imports.index("motor_close"),imports.index("sensors_close"))

    def test_pointcloud_report_runs_after_session_release_and_respects_recording_flags(self):
        import attue.live_board as board
        from contextlib import contextmanager, redirect_stderr
        sys.path.insert(0,str(board.LEGACY))

        for enabled, fail in ((True, False), (True, True), (False, False)):
            with self.subTest(enabled=enabled, export_failure=fail):
                closed = []
                @contextmanager
                def owner(port):
                    try:
                        yield
                    finally:
                        closed.append("owner")

                def export(run, **kwargs):
                    closed.append(("export", (run/"terminal.json").is_file(),
                                   (run/"events.jsonl").is_file()))
                    if fail:
                        raise OSError("report storage unavailable")
                    return run/"pointcloud/whole-run-3d.html"

                config = SimpleNamespace(controller=SimpleNamespace(), model=SimpleNamespace(),
                    motor=SimpleNamespace(port="fake"), parser=None, mount={"height_m": .93},
                    info={"navigation_mode": "unified", "scene_archive_enabled": False,
                          "coarse_pointcloud_enabled": enabled, "body_m": {"width": .65}},
                    ir_stop_enabled=False)
                with TemporaryDirectory() as tmp, patch.object(board, "ROOT", Path(tmp)), \
                        patch.object(board, "shared_owners", owner), patch.object(board, "StopFlag") as stop, \
                        patch("attue.unified_session.UnifiedNavigation") as nav, \
                        patch("attue.live_sensor.SensorSession") as sensors, \
                        patch("attue.pointcloud_report.generate_report", side_effect=export) as report, \
                        redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                    # End during sensor startup. The motor is never opened.
                    stop.return_value.is_set.return_value = True
                    stop.return_value.signal_number = None
                    sensors.return_value.error = None
                    sensors.return_value.close.side_effect = lambda: closed.append("sensors")
                    nav.return_value.close.side_effect = lambda: closed.append("navigation")
                    self.assertEqual(board.run_board(board.LEGACY, config, 0), 0)
                    run, = Path(tmp).glob("runs/run_*")
                    if enabled:
                        report.assert_called_once_with(run, mount=config.mount, body=config.info["body_m"],
                                                       wheel_model=config.model)
                        self.assertEqual(closed, ["sensors","navigation","owner",("export",True,True)])
                        if fail:
                            self.assertIn("report storage unavailable", err.getvalue())
                        else:
                            self.assertIn(str(run/"pointcloud/whole-run-3d.html"), out.getvalue())
                    else:
                        report.assert_not_called()
                        self.assertEqual(closed, ["sensors","navigation","owner"])

    def test_initial_motor_timeout_snapshot_survives_stop_and_close(self):
        import attue.live_board as board
        sys.path.insert(0,str(board.LEGACY))
        trace=[]
        class FakeMotor:
            def __init__(self, parser):
                self.last=dict(seq=1210,register="0x0012",stage="read",rx_length=2)
            def open(self):
                pass
            def diagnostics(self):
                trace.append("snapshot")
                return dict(first_fault="first RTU timeout",last_transaction=self.last,
                            recent_wire=[self.last],rx_uncertain=True)
            def write(self, intent):
                trace.append("stop")
                self.last.update(seq=1212,stage="complete")
                return dict(acknowledged=True,dispatched=True)
            def feedback(self):
                raise RuntimeError("cannot verify stop on uncertain link")
            def close(self):
                trace.append("close")
        config=SimpleNamespace(controller=SimpleNamespace(max_rpm=60),model=SimpleNamespace(max_rpm=60),
            motor=SimpleNamespace(port="fake"),parser=None,mount={},info={"navigation_mode":"legacy"},ir_stop_enabled=True)
        with TemporaryDirectory() as tmp, patch.object(board,"ROOT",Path(tmp)), \
                patch.object(board,"shared_owners",lambda port:nullcontext()), \
                patch("continuous_follow.hardware.BoardMotor",FakeMotor), \
                patch("attue.live_sensor.SensorSession") as sensors, patch("attue.live_session.Navigation"), \
                patch.object(board,"clocked_loop",side_effect=TimeoutError("motor RTU deadline")):
            sensors.return_value.ready.wait.return_value=True
            sensors.return_value.error=None
            self.assertEqual(board.run_board(board.LEGACY,config,.10),1)
            run=next(Path(tmp).glob("runs/run_*"))
            terminal=json.loads((run/"terminal.json").read_text())
            events=[json.loads(s) for s in (run/"events.jsonl").read_text().splitlines()]
        self.assertEqual(trace,["snapshot","stop","close"])
        self.assertTrue(terminal["stop_acknowledged"])
        self.assertEqual(terminal['exit_reason'],'fault')
        self.assertEqual(terminal["mechanical_stillness"],"unknown")
        first=terminal["motor_fault_snapshot"]["diagnostics"]
        self.assertEqual(first["last_transaction"]["seq"],1210)
        self.assertEqual(first["last_transaction"]["rx_length"],2)
        names=[event["event"] for event in events]
        self.assertLess(names.index("attue_motor_fault_snapshot"),names.index("attue_shutdown_stop"))

    def test_diagnostics_exception_does_not_replace_original_timeout(self):
        from attue.live_board import motor_failure_snapshot
        def broken():
            raise RuntimeError("snapshot unavailable")
        row=motor_failure_snapshot(SimpleNamespace(diagnostics=broken),TimeoutError("original"),"control")
        self.assertEqual(row["error"],"TimeoutError: original")
        self.assertEqual(row["snapshot_error"],"RuntimeError: snapshot unavailable")


if __name__=="__main__":
    unittest.main()

