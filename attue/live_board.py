"""Manual board entrance for ATTUE. Static checks and sensor/drive startup are separate."""
import argparse
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import importlib
import json
import math
import os
from pathlib import Path
from queue import SimpleQueue
import re
import signal
import subprocess
import sys
import threading
import time
from uuid import uuid4

from .legacy_runtime import prepare_runtime, selected_root, shared_session_lock
from .live_control import CONTROL_PERIOD_S
from .contact_trace import POLICY as CONTACT_TRACE_POLICY
from .map_depth_filter import (POLICY as MAP_NEAR_POLICY, NEAR_MM, MIN_PEERS, PEER_DELTA_MM,
                               MIN_REPEAT_SPAN_S, REPEAT_WINDOW_S)
from .perception import floor_witness_heights
from .spatial_frames import POLICY as SPATIAL_POLICY, camera_mount_edge, validate_wheel_axes
from .live_recovery import (POLICY as RESILIENCE_POLICY, LINK_RECOVERY_S, FEEDBACK_RETRY_S,
                            LINK_RECOVERY_RATE_WINDOW_S, MAX_LINK_RECOVERIES, LinkRecovery)

ROOT = Path(__file__).resolve().parents[1]
LEGACY = selected_root(ROOT)
_RUN_LOG_NAME = re.compile(r"run_[0-9]{8}_[0-9]{6}_[0-9a-f]{8}")
_RUN_LOGS_TO_KEEP = 3
WHEEL_FEEDBACK_PERIOD_S = .10
PARKED_FEEDBACK_PERIOD_S = .15
_TERMINAL_FEEDBACK_RECOVERY_S = LINK_RECOVERY_S


def prune_run_logs(root, *, current=None):
    """Move old native run directories to the desktop trash under the owner locks."""
    previous = [path for path in root.iterdir() if path != current
                and _RUN_LOG_NAME.fullmatch(path.name) and not path.is_symlink() and path.is_dir()]
    previous.sort(key=lambda path: (path.name[4:19], path.stat().st_mtime_ns, path.name), reverse=True)
    slots = _RUN_LOGS_TO_KEEP - (current is not None)
    expired = previous[slots:]
    if expired:
        subprocess.run(["gio", "trash", "--", *map(str, expired)], check=True, timeout=10.)


def _terminal_line(message):
    # The terminal thread owns this write. Avoid retaining the interpreter's
    # shared buffered stdout lock when the remote terminal stops consuming.
    os.write(sys.stdout.fileno(), (message+"\n").encode(sys.stdout.encoding or "utf-8", "replace"))


class OperatorEvents:
    """Keep the full event log and asynchronously print two operator milestones."""
    def __init__(self, events, output=_terminal_line):
        self._events = events
        self._output = output
        self._messages = SimpleQueue()
        self._lock = threading.Lock()
        self._thumb = self._identity = None
        self._announced = self._moving = False
        self._writer = threading.Thread(target=self._write, name="attue-terminal", daemon=True)
        self._writer.start()

    def __getattr__(self, name):
        return getattr(self._events, name)

    def emit(self, event, **values):
        self._events.emit(event, **values)
        if event == "attue_camera_recovery":
            with self._lock:
                if values.get("state") == "rebound":
                    self._thumb = self._identity = None
                    self._announced = self._moving = False
                self._messages.put(values["operator_message"])
            return
        if event not in ("gesture_command", "gesture_identity_confirmation", "attue_write"):
            return
        with self._lock:
            if event == "attue_write":
                receipt = values.get("receipt") or {}
                left, right = values.get("left_rpm"), values.get("right_rpm")
                if (not self._moving and receipt.get("kind") == "speed"
                        and receipt.get("dispatched") is True and receipt.get("acknowledged") is True
                        and left is not None and right is not None and (left or right)):
                    self._moving = True
                    self._messages.put(f"首条运动指令已获双轮回执：左 {left}、右 {right} RPM。")
                return
            if self._announced:
                return
            cap, owner = values.get("capture_id"), values.get("owner")
            if not isinstance(cap, int) or not owner:
                return
            key = (cap, tuple(owner))
            if event == "gesture_command":
                if values.get("action") == "resume" and values.get("gesture") == "Thumb_Up":
                    self._thumb = key
            elif values.get("accepted") is True and values.get("reason") == "start_gesture_confirmed":
                self._identity = key
            if key == self._thumb == self._identity:
                self._announced = True
                suffix = "" if self._moving else "正在等待可执行路线。"
                self._messages.put(f"CAP{cap} 点赞已接受，跟随目标身份已确认。{suffix}")

    def _write(self):
        while True:
            message = self._messages.get()
            if message is None:
                return
            try:
                self._output(message)
            except (OSError, ValueError):
                return

    def close(self):
        self._messages.put(None)
        try:
            self._events.close()
        finally:
            self._writer.join(timeout=.1)


@dataclass
class BoardConfig:
    parser: object
    controller: object
    motor: object
    model: object
    mount: dict
    info: dict
    ir_stop_enabled: bool


def navigation_settings(mode, *, forward_cruise_rpm=None):
    if mode == "unified":
        from .unified_execution import FORWARD_CRUISE_STAGES
        from .unified_routes import DETOUR_BUDGET_S, HISTORY_FUSION_INTERVAL_S, MAP_VALID_S

        cruise = FORWARD_CRUISE_STAGES[0] if forward_cruise_rpm is None else forward_cruise_rpm
        return dict(navigation_mode=mode, global_route_only=True, body_follow_enabled=False,
                    forward_cruise_rpm=cruise, moving_follow_enabled=cruise > FORWARD_CRUISE_STAGES[0],
                    forward_follow_accel_scale=1.25,
                    rollback_history_policy="verified_coast_for_coordinates_v2",
                    navigation_frame="unified_odometry", route_decision_policy="map_global_route",
                    unknown_grid_policy="traversable_unless_occupied",
                    motion_handoff_policy="versioned_route_progress", motion_continuity_policy="follow_remaining_geometry",
                    exploration_after_loss_s=10., route_search_enabled=True,
                    contact_recovery_policy="map_route_restriction", collision_handoff_policy="route_prefix",
                    current_view_route_refresh=False, local_curve_role="global_solver_hint",
                    first_leg_publisher="global_planner", person_delivery_policy="newest_first",
                    history_fusion_interval_ms=round(HISTORY_FUSION_INTERVAL_S*1000),
                    history_map_max_age_ms=round(MAP_VALID_S*1000),
                    detour_budget_ms=round(DETOUR_BUDGET_S*1000),
                    motion_admission_min_window_ms=None)
    from .live_control import CONTINUITY_POLICY, PAIR_ADMISSION_WINDOW_S
    return dict(navigation_mode=mode, global_route_only=False, body_follow_enabled=True,
                forward_cruise_rpm=None, moving_follow_enabled=False, forward_follow_accel_scale=1.,
                rollback_history_policy="verified_coast_for_depth_only_v1",
                navigation_frame="local_odometry", route_decision_policy="on_new_evidence",
                motion_handoff_policy="checked_window_and_clean_cancel_v2", motion_continuity_policy=CONTINUITY_POLICY,
                exploration_after_loss_s=None, route_search_enabled=False,
                contact_recovery_policy="event_fenced_body_alignment_v1", collision_handoff_policy="measured_sweep_evidence_v2",
                motion_admission_min_window_ms=round(PAIR_ADMISSION_WINDOW_S*1000))


def preflight(root, *, ir_stop_enabled=True):
    """Read configuration, verify files, import libraries. Open no device or output log."""
    from .live_planner import MEASURED_BODY
    root = root.resolve()
    prepare_runtime(root)
    from continuous_follow.config import read_config, validate_config, gesture_config, sensor_config
    from continuous_follow.navigation_runtime import WheelModel
    from continuous_follow.gesture import THUMB_UP
    from continuous_follow.gemini_ground import load_gemini_mount
    from dataclasses import asdict

    parser = read_config(root/"car_control_modular/config/reid_runtime.ini", "gemini335",
                         root/"continuous_follow/baseline.ini")
    if not ir_stop_enabled:
        parser.read_dict({"modules":{"ir":"false"}})
    parser.set("continuous_follow","gesture_enabled","true")
    parser.set("continuous_follow","gesture_resume_gesture",THUMB_UP)
    parser.set("continuous_follow","gesture_thumb_rotation_normalize","true")
    parser.set("continuous_follow","gesture_fist_classifier_path","")
    parser.set("continuous_follow","gemini_vio_record","true")
    cfg,motor,_,detector,reid = validate_config(parser)
    sensor = sensor_config(parser,execute=True)
    gesture = gesture_config(parser,check_files=True)
    if (not gesture.enabled or sensor.ir_enable != ir_stop_enabled
            or sensor.depth_camera_backend!="orbbec_sdk_v2"):
        raise RuntimeError("real IR, operator gestures and Gemini RGB-D are required")
    sys.path.insert(0,str(sensor.gemini335_sdk_python_path))
    for name in ("cv2","numpy","pyorbbecsdk","rknnlite.api","serial"):
        importlib.import_module(name)
    from .live_mapping import MappingWorker
    from .perception import _mount_parameters
    from .live_pointcloud import MAX_ENVIRONMENT_HEIGHT_M
    from .live_session import Navigation
    from .live_control import SPEED_PAIR_MIN_INTERVAL_S
    from .electronic_parking import MAX_PARKING_HOLD_S, PARKING_CURRENT_A, PARK_STOP_REASONS, TIMED_PARK_REASON
    model=WheelModel(cfg.wheel_circumference_m,
                     parser.getfloat("steering_pid","left_body_deg_per_encoder_deg"),
                     parser.getfloat("steering_pid","right_body_deg_per_encoder_deg"),cfg.max_rpm)
    mount = asdict(load_gemini_mount(root/"calibration/gemini335_mount.json"))
    mount.update(map_near_filter=True,secondary_floor_witness_m=.12)
    validate_wheel_axes(model)
    camera_mount_edge(_mount_parameters(mount))
    info = dict(status="configuration_ready",hardware_opened=False,legacy_root=str(root),live_calibration="read on first opened Gemini owner",
                wheel_model=asdict(model),body_m=asdict(MEASURED_BODY),mount=mount,
                camera_profile="gemini335",sensor_size=[sensor.rgb_camera_width,sensor.rgb_camera_height],
                motor_port=motor.port,gesture_resume=gesture.resume_gesture,gesture_pause="Open_Palm",
                electronic_parking=dict(startup_current_a=motor.parking_current_a,
                                        ordinary_current_a=PARKING_CURRENT_A,
                                        hold_target_ms=round(MAX_PARKING_HOLD_S*1000),
                                        reasons=[*PARK_STOP_REASONS,TIMED_PARK_REASON],
                                        requires_acknowledged_motion=True,stop_mode="emergency"),
                ir_stop_enabled=sensor.ir_enable,
                models=[detector.model_path,reid.model_path,gesture.model_path],control_hz=1./CONTROL_PERIOD_S,pilot_max_rpm=24,
                acceleration_rpm_s=cfg.acceleration_rpm_s, deceleration_rpm_s=cfg.deceleration_rpm_s,
                spatial_frame_policy=SPATIAL_POLICY,route_decision_max_hz=None,
                resilience_policy=RESILIENCE_POLICY,motor_link_recovery_deadline_s=LINK_RECOVERY_S,
                motor_link_recovery_max_in_window=MAX_LINK_RECOVERIES,
                motor_link_recovery_rate_window_s=LINK_RECOVERY_RATE_WINDOW_S,
                driver_feedback_recovery_window_s=cfg.motor_feedback_recovery_window_sec,
                speed_pair_min_interval_ms=round(SPEED_PAIR_MIN_INTERVAL_S*1000),
                map_near_filter_policy=MAP_NEAR_POLICY,map_near_filter_z_mm=NEAR_MM,
                map_near_filter_min_peers=MIN_PEERS,map_near_filter_peer_delta_mm=PEER_DELTA_MM,
                map_near_min_repeat_s=MIN_REPEAT_SPAN_S,map_near_repeat_window_s=REPEAT_WINDOW_S,
                floor_witness_heights_m=floor_witness_heights(mount,mount['max_ground_height_m']),
                follow_shadow_enabled=False,follow_shadow_actuation=False,
                visual_trace=False,contact_trace=False,contact_trace_policy=CONTACT_TRACE_POLICY,
                coarse_pointcloud_enabled=True,coarse_pointcloud_max_environment_height_m=MAX_ENVIRONMENT_HEIGHT_M,
                scene_archive_enabled=True,
                vio_archive_enabled=parser.getboolean("continuous_follow","gemini_vio_record"),
                wheel_feedback_schedule="independent_deadline",wheel_feedback_period_ms=round(WHEEL_FEEDBACK_PERIOD_S*1000),
                output_root=str(ROOT/"runs"),
                graph_backend_enabled=False,global_map_recording=False,
                coarse_pointcloud_path="pointcloud/global.ply",
                coarse_pointcloud_status="pointcloud/status.json")
    info.update(navigation_settings("unified"))
    return BoardConfig(parser,cfg,motor,model,mount,info,sensor.ir_enable)


@contextmanager
def shared_owners(port):
    from app_follow_bridge import motor_ownership
    from continuous_follow.hardware import ROOT as native_root, session_lock
    sys.path.insert(0, "/home/topeet/lianzhan/scripts")
    from app_joystick_bridge import reject_conflicting_processes, reject_other_serial_owners
    with motor_ownership(), shared_session_lock(native_root, motor_ownership), session_lock():
        reject_conflicting_processes()
        if not Path(port).exists():
            raise RuntimeError(f"motor port missing: {port}")
        reject_other_serial_owners(port)
        for entry in Path("/sys/bus/usb/devices").iterdir():
            try:
                if (entry.joinpath("idVendor").read_text().strip().lower(),
                        entry.joinpath("idProduct").read_text().strip().lower()) != ("2bc5","0800"):
                    continue
                bus = int(entry.joinpath("busnum").read_text())
                dev = int(entry.joinpath("devnum").read_text())
            except FileNotFoundError:
                continue
            reject_other_serial_owners(f"/dev/bus/usb/{bus:03d}/{dev:03d}")
        yield


def clocked_loop(executor, sensors, stop, errors, log, *, duration=0., clock=time.monotonic):
    """One wire owner, with independent wakeups for control and wheel feedback."""
    from .live_control import FEEDBACK_SLOT_GUARD_S, WheelFeedbackRejected
    motor=executor.motor
    start=clock()
    due=feedback_due=start
    parked_read_started = None
    steady_stop = getattr(executor, "steady_stop_for_polling", None)
    read_start_by = getattr(executor, "feedback_read_start_by", None)
    read_with_deadline = getattr(executor, "feedback_until", None)
    recovering=False
    link=None
    fence_recovery=getattr(executor,'fence_motor_recovery',None)
    service_parking=getattr(motor,'service_parking',None)
    rejected_feedback=0
    deferred_feedback=None
    early_start_read_used=False
    recoveries=deque()
    def begin_link(report=None):
        now=clock()
        while recoveries and now-recoveries[0]>=LINK_RECOVERY_RATE_WINDOW_S:
            recoveries.popleft()
        if len(recoveries)>=MAX_LINK_RECOVERIES:
            log.emit('attue_recovery',phase='rate_exhausted',t=now,previous_episodes=list(recoveries))
            raise RuntimeError('repeated motor link faults; recovery rate limit exceeded')
        recoveries.append(now)
        return LinkRecovery(executor,log,clock=clock,report=report)
    while not stop.is_set() and (duration==0 or clock()-start<duration):
        if sensors.done.is_set():
            raise RuntimeError(f"perception worker exited: {sensors.error or 'ended'}")
        if getattr(executor.state, "error", None):
            raise RuntimeError(f"navigation worker failed: {executor.state.error}")
        motor.set_gesture_paused(sensors.hub.gesture_paused())
        now=clock()
        if motor.communication_fault:
            raise RuntimeError(f"motor communication failed: {motor.communication_fault}")
        if link is not None:
            link.require_time()
        elif callable(fence_recovery) and motor.feedback_recovery_active:
            link=begin_link()
        if link is not None and motor.feedback_recovery_active:
            link.pending_link()
        if service_parking and link is None and not recovering and not motor.feedback_recovery_active:
            service_parking()
        priority_stopped=False
        read_hold = None
        read_rejection = None
        ran_control=False
        reacquire_ended_search=False
        urgent=getattr(executor,"urgent_stop_reason",None)
        deadline=getattr(executor,'wheel_feedback_deadline',None)
        refresh=getattr(executor,"feedback_refresh_needed",None)
        if callable(read_start_by):
            latest_read_start = read_start_by(clock(), deferred=deferred_feedback is not None)
            if latest_read_start is not None:
                feedback_due = min(feedback_due, latest_read_start)
        if (not recovering and not motor.feedback_recovery_active and callable(urgent)
                and executor.last_pair and any(executor.last_pair)):
            reason=urgent(clock())
            if not reason and callable(deadline):
                feedback_expires=deadline()
                if feedback_expires is not None and clock()>feedback_expires+1e-9:
                    evaluate = getattr(executor, "delayed_feedback_deadline", None)
                    finish_by = evaluate(clock()) if callable(evaluate) else -math.inf
                    if clock() < finish_by:
                        read_hold = (executor.history[-1][0], finish_by)
                    else:
                        reason='wheel_history_gap'
                        if callable(evaluate):
                            read_rejection = getattr(executor, "delayed_feedback_rejection", None) or "window_elapsed"
            checked=clock()
            if (reason=="loss_search_ended" and callable(deadline) and callable(refresh)
                    and not refresh(checked) and checked>=math.nextafter(executor.speed_pair_not_before,-math.inf)
                    and checked+executor.feedback_slot_guard_s<feedback_due):
                # Re-read the actual visible candidate immediately in the normal
                # guarded writer. The old search may never issue another pair.
                reacquire_ended_search=True
                due=min(due,checked)
            elif reason:
                # A STOP needs no wheel prediction. This pass is forced to zero
                # even if another worker resumes before tick; it cannot use the
                # priority path to issue motion with unrefreshed feedback.
                executor.tick(force_hold_reason=reason)
                priority_stopped=True
                ran_control=now+1e-9>=due
                log.emit("attue_priority_hold", reason=reason, t=clock(), feedback_read_rejected=read_rejection)
        regular_poll = (link is None and not recovering and not motor.feedback_recovery_active
                        and read_hold is None and deferred_feedback is None and not rejected_feedback and not priority_stopped
                        and callable(steady_stop))
        parked = regular_poll and steady_stop(clock()) is True
        if parked_read_started is not None and not parked:
            feedback_due = min(feedback_due, parked_read_started + WHEEL_FEEDBACK_PERIOD_S)
            parked_read_started = None
        reserve_read=callable(refresh) and not parked and refresh(clock())
        if (not reacquire_ended_search and
                (read_hold is not None or clock()+1e-9>=feedback_due or motor.feedback_recovery_active or reserve_read or link is not None)):
            if read_hold is not None:
                stamp, until = read_hold
                veto = urgent(clock())
                if veto or clock() >= until:
                    reason = veto or "wheel_history_gap"
                    executor.tick(force_hold_reason=reason)
                    priority_stopped = True
                    ran_control = now+1e-9 >= due
                    read_hold = None
                    log.emit("attue_priority_hold", reason=reason, t=clock(),
                             feedback_read_rejected="scope_or_route_changed" if veto else "window_elapsed")
            request,deferred_feedback=deferred_feedback,None
            if request is not None and request[5] and not priority_stopped:
                reason = urgent(clock())
                if reason:
                    executor.tick(force_hold_reason=reason)
                    priority_stopped = True
                    ran_control = clock()+1e-9 >= due
                    log.emit("attue_priority_hold", reason=reason, t=clock(), transition_retry=True)
            feedback_started=clock()
            read_attempts = 0
            try:
                if read_hold is None or not callable(read_with_deadline):
                    executor.feedback()
                else:
                    stamp, until = read_hold
                    # Keep at most one retry inside the original window. An
                    # invalid sample does not create any new wheel authority.
                    for read_attempts in (1, 2):
                        attempt_started = clock()
                        try:
                            read_with_deadline(until)
                            break
                        except WheelFeedbackRejected:
                            retry_at = clock()
                            if read_attempts == 2 or urgent(retry_at):
                                raise
                            until = min(until, executor.delayed_feedback_deadline(retry_at))
                            if clock() + (retry_at - attempt_started) >= until:
                                raise
                            read_hold = stamp, until
            except WheelFeedbackRejected as exc:
                if read_hold is not None:
                    reason = urgent(clock()) or "wheel_history_gap"
                    executor.tick(force_hold_reason=reason)
                    log.emit("attue_feedback_read_hold", previous_sample_at=read_hold[0],
                             finish_by=read_hold[1], started_at=feedback_started,
                             completed_at=clock(), outcome="invalid_sample", reason=reason,
                             read_attempts=read_attempts)
                if link is not None:
                    link.rejected()
                rejected_feedback+=1
                # A clock error contributes no wheel sample. Re-enter through
                # the priority hazard check; it still stops on true staleness.
                if rejected_feedback==1 or rejected_feedback%10==0:
                    log.emit('attue_feedback_rejected',reason=str(exc),started_at=feedback_started,t=clock(),
                             consecutive_rejected=rejected_feedback,
                             last_valid_sample=executor.history[-1][0] if executor.history else None)
                feedback_due=clock()+FEEDBACK_RETRY_S
                expires=deadline() if callable(deadline) and executor.last_pair and any(executor.last_pair) else None
                stop.wait(FEEDBACK_RETRY_S if expires is None else
                          min(FEEDBACK_RETRY_S,max(0.,expires+2e-9-clock())))
                continue
            except errors.feedback as exc:
                if read_hold is not None:
                    log.emit("attue_feedback_read_hold", previous_sample_at=read_hold[0],
                             finish_by=read_hold[1], started_at=feedback_started, completed_at=clock(),
                             outcome="link_error", reason=str(exc), read_attempts=read_attempts)
                if not motor.feedback_recovery_active or motor.communication_fault:
                    raise
                if callable(fence_recovery):
                    if link is None:
                        link=begin_link()
                    link.pending_link()
                    stop.wait(FEEDBACK_RETRY_S)
                    continue
                if not recovering:
                    log.emit("attue_recovery",phase="begin",error=str(exc))
                    executor.history.clear()
                    executor.last_pair=None
                    executor.not_before=clock()
                    executor.state.invalidate_wheels(executor.not_before)
                recovering=True
                stop.wait(.02)
                continue
            # A preflight read satisfies the next feedback slot. Schedule from
            # its start, not from completion or the scheduled (later) slot.
            # Otherwise a read pulled earlier by the write guard can be
            # followed by nearly two periods with no planned read.
            feedback_due=feedback_started+WHEEL_FEEDBACK_PERIOD_S
            completed=clock()
            read_elapsed=completed-feedback_started
            if read_hold is not None:
                stamp, until = read_hold
                reason = executor.delayed_feedback_stop_reason(until, stamp, completed)
                if reason:
                    executor.tick(force_hold_reason=reason)
                    priority_stopped = True
                else:
                    due = min(due, completed)
                log.emit("attue_feedback_read_hold", previous_sample_at=stamp, finish_by=until,
                         started_at=feedback_started, completed_at=completed, reason=reason,
                         sampled_at=executor.history[-1][0] if executor.history else None,
                         feedback_read_rejected=getattr(executor, "delayed_feedback_rejection", None),
                         outcome="stop" if reason else "feedback_restored", read_attempts=read_attempts)
            parked_read_started = None
            if regular_poll and steady_stop(completed) is True:
                # Leave time for the read itself so world-pose publication can
                # stay current. A new motion offer cancels this relaxed schedule.
                pose_due = executor.wheel_feedback_deadline() - read_elapsed
                feedback_due = max(feedback_due, min(feedback_started + PARKED_FEEDBACK_PERIOD_S, pose_due))
                parked_read_started = feedback_started
            # An 80 ms read on a 100 ms schedule would leave only 20 ms
            # after *every* sample. When a real pair needs that bus, allow
            # one control slot, only where the measured read cost still fits
            # before the original 150 ms wheel deadline.
            restart_pending = request is not None and request[4]
            transition_pending = request is not None and request[5]
            if transition_pending:
                # Recompute on the returned feedback; observe the actual wire pacing boundary.
                due = max(completed, executor.speed_pair_not_before)
            if restart_pending:
                # This read was requested by a deferred SPEED. Re-evaluate the
                # current route on its result, including when the sample was early.
                due = min(due, completed)
            needs_slot=request is not None and (request[3] is not None or restart_pending or transition_pending)
            pair_budget=getattr(executor,"feedback_slot_guard_s",FEEDBACK_SLOT_GUARD_S)
            moving_with_short_slot=(getattr(executor,"last_pair",None) and any(executor.last_pair)
                                    and feedback_due-completed<=pair_budget)
            if (needs_slot or moving_with_short_slot) and callable(deadline):
                expires=deadline()
                if expires is not None:
                    write_slot=max(CONTROL_PERIOD_S,pair_budget+FEEDBACK_SLOT_GUARD_S)
                    feedback_due=max(feedback_due,min(completed+write_slot,expires-read_elapsed))
            if rejected_feedback:
                log.emit('attue_feedback_clock_recovered',consecutive_rejected=rejected_feedback,t=clock())
                rejected_feedback=0
            if request is not None:
                sequence,requested_at,previous_sample,slot_at,_,_=request
                log.emit('attue_pair_feedback_refresh',sequence=sequence,requested_at=requested_at,
                         started_at=feedback_started,completed_at=completed,previous_sampled_at=previous_sample,
                         request_to_read_ms=(feedback_started-requested_at)*1000,
                         read_elapsed_ms=read_elapsed*1000,priority_stopped=priority_stopped,
                         reserved_slot_at=slot_at,next_read_at=feedback_due,transition_retry=transition_pending)
            if link is not None:
                if link.observe():
                    link=None
                    due=clock()
                else:
                    stop.wait(FEEDBACK_RETRY_S)
                # No normal command on any handshake or standstill read pass.
                continue
        if recovering:
            if motor.feedback_recovery_active:
                stop.wait(.02)
                continue
            # A new observation and wheel history must authorize a new move.
            executor.not_before=clock()
            executor.last_pair=None
            recovering=False
            log.emit("attue_recovery",phase="finished")
        if stop.is_set():
            break
        try:
            if not priority_stopped and clock()+1e-9>=due:
                ran_control=True
                if callable(deadline):
                    executor.feedback_slot_at=feedback_due
                    if reacquire_ended_search:
                        executor.tick(reserve_feedback=True,reacquire_ended_search=True)
                    else:
                        executor.tick(reserve_feedback=True)
                    feedback_due=min(feedback_due,executor.feedback_slot_at)
                    if executor.last_pair and any(executor.last_pair):
                        early_start_read_used=False
                else:
                    executor.tick()
        except errors.cancel as exc:
            before_feedback = (getattr(exc,"feedback_refresh_required",False) is True
                               and not getattr(exc,"partial",False))
            if before_feedback and not reacquire_ended_search:
                # The real pair guard ran before either SPEED side. Preserve
                # the finite action and prior acknowledged motion; schedule a
                # real read then recompute a new intent, never replay this one.
                requested_at=clock()
                slot_at=getattr(exc,'slot_at',None)
                stationary_start = getattr(exc, 'stationary_start_waiting', False)
                restart_waiting = stationary_start or getattr(exc, 'restart_after_stop_waiting', False)
                scheduled = slot_at is not None and slot_at>requested_at and not refresh(requested_at)
                # At most one pull-forward per standstill. Repeated slow
                # reads cannot turn a blocked startup into a tight poll loop.
                early = scheduled and restart_waiting and not early_start_read_used
                feedback_due=slot_at if scheduled and not early else requested_at
                if scheduled:
                    due=feedback_due
                if early:
                    early_start_read_used=True
                deferred_feedback=(executor.sequence,requested_at,getattr(exc,'feedback_at',None),slot_at,
                                   restart_waiting,getattr(exc,'transition_retry',False))
                log.emit("attue_pair_deferred",reason=str(exc),partial=False,
                    feedback_at=getattr(exc,"feedback_at",None),
                    feedback_age_s=getattr(exc,"feedback_age_s",None),
                    reserved_slot_at=slot_at,stationary_start_waiting=stationary_start,
                    restart_after_stop_waiting=restart_waiting,
                    start_read_pulled_forward=early,transition_retry=getattr(exc,'transition_retry',False),
                    wire_reserve_ms=getattr(executor,"feedback_slot_guard_s",FEEDBACK_SLOT_GUARD_S)*1000.,
                    sequence=executor.sequence,t=clock())
                continue
            if (not getattr(exc,'partial',False) and callable(fence_recovery)
                    and getattr(exc,'reason',None) in ('motor_write_recovering','motor_write_recovered')
                    and not motor.communication_fault):
                # BoardMotor's fenced recovery owns STOP/probes. Nor may a
                # synchronous recovered write be mistaken for a speed ACK.
                if (motor.feedback_recovery_active or getattr(exc,'reason',None)=='motor_write_recovered'):
                    report=(getattr(exc,'diagnostics',None) or {}) if exc.reason=='motor_write_recovered' else None
                    link=begin_link(report)
                    feedback_due=clock()
                    log.emit('attue_motor_write_quarantined',sequence=executor.sequence,t=clock(),reason=str(exc))
                    continue
            diagnostics=getattr(motor,"diagnostics",None)
            snapshot=None
            if callable(diagnostics):
                try:
                    snapshot=diagnostics()
                except Exception as diagnostic_error:
                    snapshot=dict(snapshot_error=f"{type(diagnostic_error).__name__}: {diagnostic_error}")
            reason,partial=str(exc),bool(getattr(exc,"partial",False))
            # A delayed rejoin preflight has sent neither side of the new
            # command. Stop the revoked search pair before the feedback read.
            keep_feedback=before_feedback and reacquire_ended_search
            if not keep_feedback and getattr(exc,"before_first_speed",False) is True:
                from .pair_withdrawal import keep_wheel_history
                keep_feedback=keep_wheel_history(motor,exc,snapshot,executor.history,clock())
            source=getattr(getattr(exc,"route",None),"plan",None)
            log.emit("attue_pair_withdrawn",reason=reason,partial=partial,
                stage="after_first_speed" if partial else (
                    "before_first_speed" if getattr(exc,"before_first_speed",False) is True else "unverified"),
                decision_detail=getattr(exc,"detail",None),
                sequence=executor.sequence,cap=getattr(source,"cap",None),
                map_exposure=getattr(source,"map_stamp",None),target_exposure=getattr(source,"target_stamp",None),
                feedback_history_retained=keep_feedback,motor_diagnostics=snapshot,t=clock())
            if partial:
                from .pair_withdrawal import recover_guarded_partial
                if recover_guarded_partial(executor,exc,sensors,stop,log,clock):
                    feedback_due=clock()+WHEEL_FEEDBACK_PERIOD_S
                    due=max(due+CONTROL_PERIOD_S,clock())
                    stop.wait(max(0.,min(due,feedback_due)-clock()))
                    continue
                # Any unverified or ambiguous half write remains terminal.
                executor.last_pair=None
                executor.history.clear()
                executor.not_before=clock()
                executor.state.invalidate_wheels(executor.not_before)
                raise
            executor.last_pair=None
            if not keep_feedback:
                executor.history.clear()
                executor.not_before=clock()
                executor.state.invalidate_wheels(executor.not_before)
            feedback_due=clock()
            if motor.feedback_recovery_active:
                recovering=True
                stop.wait(.02)
                continue
            # Previous non-zero drive may still be active after first-pair cancellation.
            executor.sequence+=1
            t=clock()
            hold=executor.intent_type(executor.sequence,"SEARCH",0,0,0,t,t+.3,"attue_pair_withdrawn",stop=True)
            receipt=motor.write(hold)
            log.emit("attue_cancel_stop",receipt=receipt)
            if not receipt or not receipt.get("acknowledged"):
                # A periodic duplicate receipt need not be a new STOP. Only
                # tolerate it when hardware reports an already held stop.
                if not receipt or receipt.get("dispatched") is not False:
                    raise RuntimeError("withdrawn pair has no STOP acknowledgement")
            executor.last_pair=(0,0)
            executor.last_write=clock()
        if ran_control:
            due=max(due+CONTROL_PERIOD_S,clock())
            retry_at = getattr(executor, "paced_transition_at", None)
            if retry_at is not None:
                due = min(due, retry_at)
        stop.wait(max(0.,min(due,feedback_due)-clock()))
    elapsed=clock()-start
    if not stop.is_set() and duration and elapsed>=duration:
        log.emit("attue_session_stop",reason="duration_elapsed",requested_duration_s=duration,elapsed_s=elapsed)
        return 'duration_elapsed'
    return 'stop_requested'


def shutdown_motor(motor,intent_type,sequence,log,feedback_error,*,clock=time.monotonic,sleep=time.sleep,
                   outcome=None,duration_park=False):
    """Complete any exclusive STOP handshake, then verify terminal STOP and zeros."""
    from .live_control import phase_current_fields
    start=clock()
    begin_park=(getattr(motor,"begin_duration_parking",None) if duration_park
                and not getattr(motor,"feedback_recovery_active",False) else None)
    if getattr(motor,'feedback_recovery_active',False) and not motor.communication_fault:
        # Avoid starting a second STOP transaction while a proven, exclusive
        # recovery owns the uncertain RTU stream. Its handshake sends STOP,
        # never SPEED. If it fails, still attempt the usual emergency STOP.
        deadline=start+_TERMINAL_FEEDBACK_RECOVERY_S
        report=getattr(motor,'feedback_recovery_diagnostics',None)
        report_deadline=report.get('deadline') if isinstance(report,dict) else None
        if isinstance(report_deadline,(int,float)) and math.isfinite(report_deadline):
            deadline=min(deadline,report_deadline)
        while motor.feedback_recovery_active and not motor.communication_fault and clock()<deadline:
            try:
                motor.feedback()
            except feedback_error:
                pass
            except Exception as exc:
                log.emit('attue_shutdown_recovery_failed',error=f'{type(exc).__name__}: {exc}')
                break
            if motor.feedback_recovery_active:
                sleep(FEEDBACK_RETRY_S)
    issued=clock()
    intent=intent_type(sequence,"SEARCH",0,0,0,issued,issued+.3,"shutdown",stop=True)
    receipt=motor.write(intent)
    log.emit("attue_shutdown_stop",receipt=receipt)
    if not receipt or receipt.get("dispatched") is not True or receipt.get("acknowledged") is not True:
        raise RuntimeError("terminal dual-wheel STOP not acknowledged")
    if outcome is not None:
        outcome["stop_acknowledged"] = True
    acknowledged=clock()
    last=acknowledged
    consecutive=0
    deadline=acknowledged+5.
    while clock()<deadline:
        try:
            row=motor.feedback()
        except feedback_error:
            begin_park=None
            if motor.communication_fault:
                raise RuntimeError(f"wheel feedback fault during STOP: {motor.communication_fault}")
            sleep(.025)
            continue
        t=clock()
        stamp,left,right=(float(row[k]) for k in ("timestamp","left_rpm","right_rpm"))
        if not all(map(math.isfinite,(stamp,left,right))) or not (last<stamp<=t and t-stamp<=.3 and t<=deadline):
            consecutive=0
        else:
            last=stamp
            consecutive=consecutive+1 if left==0 and right==0 else 0
            if begin_park is not None:
                # This first post-ACK sample must contain fresh fault-free
                # per-wheel status; a recovery snapshot cannot start a pulse.
                if (all(row.get("motor_status",{}).get(side,{}).get("error_code")==0
                        for side in ("left","right")) and begin_park()):
                    consecutive=0
                begin_park=None
        if getattr(motor,"parking_active",False) is True:
            motor.service_parking()
            # Two new wheel samples must still confirm rest after release.
            consecutive=0
        log.emit("attue_stop_feedback",sampled_at=stamp,left_rpm=left,right_rpm=right,
                 consecutive_zero=consecutive,**phase_current_fields(row))
        if consecutive==2:
            return dict(stop_acknowledged=True,mechanical_stillness="confirmed_two_post_ack_zero_samples",
                        elapsed_s=t-start)
        sleep(.05)
    raise RuntimeError("terminal STOP acknowledged; two post-ACK zero samples unconfirmed")


def motor_failure_snapshot(motor, error, phase):
    """Copy existing wire evidence before STOP/read/close can replace it. No I/O."""
    report=dict(phase=phase,error=f"{type(error).__name__}: {error}")
    try:
        snapshot=getattr(motor,"diagnostics",None)
        if not callable(snapshot):
            return report
        raw=snapshot()
        keys=("rx_uncertain","first_fault","last_transaction","recent_wire",
              "recent_transactions","motion_write_fault","parking_release_fault",
              "feedback_recovery_active","recovery","motion_recovery")
        # Detach driver-owned dictionaries before shutdown updates them.
        report["diagnostics"]=json.loads(json.dumps(
            {key:raw[key] for key in keys if key in raw},allow_nan=False))
    except Exception as exc:
        report["snapshot_error"]=f"{type(exc).__name__}: {exc}"
    return report


@contextmanager
def handle_signals(stop):
    old={}
    def request(number,frame):
        stop.signal_number=number
        stop.set()
    try:
        for name in ("SIGINT","SIGTERM","SIGHUP"):
            number=getattr(signal,name,None)
            if number is not None:
                old[number]=signal.signal(number,request)
        yield
    finally:
        for number,handler in old.items():
            signal.signal(number,handler)


class StopFlag:
    """Signals only assign a flag, including when interrupting a wait in the owner."""
    def __init__(self):
        self.requested = False
        self.signal_number=None

    def set(self):
        self.requested = True

    def is_set(self):
        return self.requested

    def wait(self, seconds):
        if not self.requested and seconds > 0:
            time.sleep(seconds)
        return self.requested


@contextmanager
def observation_thread_scheduling():
    """Bound interpreter handoff waits among the camera, metrics and route workers."""
    previous = sys.getswitchinterval()
    sys.setswitchinterval(.001)
    try:
        yield
    finally:
        sys.setswitchinterval(previous)


def run_board(root,config,duration,start_clear_m=0.,*,exploration=False):
    import cv2
    from types import SimpleNamespace
    from continuous_follow.hardware import BoardMotor, MotorFeedbackRecovering
    from continuous_follow.types import MotionIntent
    from continuous_follow.navigation_runtime import motion_since
    from continuous_follow.telemetry import EventLog
    from car_control_modular.mssd_motor import MotionWriteCancelled
    from .live_sensor import SensorSession, LiveSensorHub
    from .live_control import Executor
    from .live_session import Navigation
    from .pair_withdrawal import guarded_motion_check
    from .live_pointcloud import LivePointCloud
    cv2.setNumThreads(1)
    stop=StopFlag()
    with handle_signals(stop), shared_owners(config.motor.port), observation_thread_scheduling():
        now=datetime.now().strftime("%Y%m%d_%H%M%S")
        run=ROOT/"runs"/f"run_{now}_{uuid4().hex[:8]}"
        run.mkdir(parents=True)
        print(f"ATTUE run {run}",flush=True)
        log=OperatorEvents(EventLog(run/"events.jsonl"))
        log.emit("attue_thread_scheduling",switch_interval_ms=sys.getswitchinterval()*1000)
        sensors=nav=motor=executor=None
        opened=attempted=False
        faults=[]
        motor_fault=None
        exit_reason='stop_requested'
        outcome=dict(stop_acknowledged=False,mechanical_stillness="unknown")
        try:
            try:
                prune_run_logs(run.parent,current=run)
            except (OSError,subprocess.SubprocessError) as error:
                log.emit("attue_log_retention_failed",error=str(error))
            hub=LiveSensorHub(config.mount,ir_stop_enabled=config.ir_stop_enabled,
                             visual_trace=log.emit if config.info.get("visual_trace") is True else None)
            if config.info.get('spatial_frame_policy')==SPATIAL_POLICY:
                hub.configure_spatial_frames()
            sensors=SensorSession(root,config.parser,log,hub,record_dir=run,session_lock_held=True)
            pointcloud = (LivePointCloud(run/"pointcloud",config.mount,wheel_model=config.model)
                          if config.info.get("coarse_pointcloud_enabled",True) else None)
            if config.info.get("navigation_mode", "unified") == "unified":
                from .unified_session import UnifiedNavigation
                from .unified_motor import UnifiedExecutor
                nav = UnifiedNavigation(hub, config.mount, log, run, wheel_model=config.model,
                                        start_clear_m=start_clear_m, pointcloud=pointcloud,
                                        moving_follow=config.info.get("moving_follow_enabled", False),
                                        scene_archive=config.info.get("scene_archive_enabled",True),
                                        visual_trace=config.info.get("visual_trace",False),
                                        contact_trace=config.info.get("contact_trace",False))
                executor_type = UnifiedExecutor
                executor_options = dict(forward_cruise_rpm=config.info.get("forward_cruise_rpm"),
                                        forward_follow_accel_scale=config.info.get("forward_follow_accel_scale", 1.))
            else:
                executor_type = Executor
                executor_options = {}
                explorer=None
                if exploration:
                    from .exploration_runtime import ExplorationWorker
                    from .exploration_route import select_route
                    from .live_planner import MEASURED_BODY
                    explorer=ExplorationWorker(select_route,MEASURED_BODY)
                nav_options=dict(start_clear_m=start_clear_m,wheel_model=config.model,motion_since=motion_since,
                                 visible_alignment=True,pointcloud=pointcloud)
                if config.info.get('spatial_frame_policy')==SPATIAL_POLICY:
                    nav_options.update(require_scoped_tf=True)
                if not config.info.get("scene_archive_enabled",True):
                    nav_options["scene_archive"]=False
                if config.info.get("visual_trace") is True:
                    nav_options["visual_trace"]=True
                if config.info.get("contact_trace") is True:
                    nav_options["contact_trace"]=True
                if explorer is not None:
                    nav_options["explorer"]=explorer
                if config.info.get("follow_shadow_enabled") is True:
                    nav_options["follow_shadow_deceleration"]=config.controller.deceleration_rpm_s
                if config.info.get("body_follow_enabled") is True:
                    nav_options["body_follow"]=True
                nav=Navigation(hub,config.mount,log,run,**nav_options)
            log.emit("attue_session_config",config=config.info,operator_checked_start_clear_m=start_clear_m,
                     operator_checked_start_half_width_m=.5,requested_duration_s=duration)
            sensors.start()
            nav.start()
            startup_deadline=time.monotonic()+45.
            while not stop.is_set() and not sensors.ready.wait(.1):
                if sensors.done.is_set() or time.monotonic()>=startup_deadline:
                    raise RuntimeError(f"sensor startup failed: {sensors.error or 'no ready event before deadline'}")
            if not stop.is_set():
                if config.info.get("navigation_mode", "unified") == "unified":
                    from .electronic_parking import ParkingBoardMotor
                    motor=ParkingBoardMotor(config.parser,nav,
                                            lambda: stop.is_set() or sensors.done.is_set(),log)
                else:
                    motor=BoardMotor(config.parser)
                executor=executor_type(motor,config.model,config.controller,nav,log,stop,MotionIntent,motion_since,
                                  motion_attempted=nav.motion_attempted, **executor_options)
                executor.cancel_error=MotionWriteCancelled
                motor.motion_guard=lambda intent: guarded_motion_check(executor,intent)
                motor.motion_pair_guard=lambda intent: guarded_motion_check(executor,intent,pair_start=True)
                motor.stop_recovery_guard=lambda: not stop.is_set()
                attempted=True
                motor.open()
                opened=True
                # open() has already read the hardware ramp when diagnostics are enabled.
                # Capture that readback alongside the separate software slew settings.
                ramp = getattr(getattr(motor, "backend", None), "ramp_diagnostics", None)
                log.emit("attue_start", config=config.info,
                         driver_ramp_readback=dict(ramp) if isinstance(ramp, dict) else None)
                exit_reason=clocked_loop(executor,sensors,stop,SimpleNamespace(cancel=MotionWriteCancelled,
                             feedback=MotorFeedbackRecovering),log,duration=duration) or 'stop_requested'
        except BaseException as exc:
            exit_reason='fault'
            faults.append(f"{type(exc).__name__}: {exc}")
            if attempted:
                motor_fault=motor_failure_snapshot(motor,exc,"control" if opened else "open")
                log.emit("attue_motor_fault_snapshot",**motor_fault)
            log.emit("attue_failure",error=faults[-1])
        finally:
            duration_park=(exit_reason=="duration_elapsed" and not stop.is_set()
                           and callable(getattr(motor,"begin_duration_parking",None))
                           and not getattr(executor,"_motor_recovery_hold",False))
            # Preserve external signal detection while the sole owner verifies
            # the timed STOP. The control loop has already returned.
            if not duration_park:
                stop.set()
            if opened:
                try:
                    outcome=shutdown_motor(motor,MotionIntent,executor.sequence+1,log,MotorFeedbackRecovering,
                                           outcome=outcome,duration_park=duration_park)
                except BaseException as exc:
                    faults.append(f"terminal STOP: {exc}")
                    if motor_fault is None:
                        motor_fault=motor_failure_snapshot(motor,exc,"terminal_stop")
                        log.emit("attue_motor_fault_snapshot",**motor_fault)
            stop.set()
            if attempted:
                try:
                    motor.close()
                except BaseException as exc:
                    faults.append(f"motor close: {exc}")
                    if motor_fault is None:
                        motor_fault=motor_failure_snapshot(motor,exc,"motor_close")
                        log.emit("attue_motor_fault_snapshot",**motor_fault)
            for item in (sensors,nav):
                if item is not None:
                    try:
                        item.close()
                    except BaseException as exc:
                        faults.append(f"worker close: {exc}")
            if sensors and sensors.error and str(sensors.error) not in " ".join(faults):
                faults.append(f"sensor: {sensors.error}")
            if exit_reason in ('stop_requested','duration_elapsed') and stop.signal_number is not None:
                exit_reason=signal.Signals(stop.signal_number).name
            log.emit("attue_end",**outcome,exit_reason=exit_reason,faults=faults)
            try:
                log.close()
                if log.error:
                    faults.append(f"event log: {log.error}")
            except BaseException as exc:
                faults.append(f"event log: {exc}")
            terminal=dict(**outcome,exit_reason=exit_reason,faults=faults)
            if motor_fault is not None:
                terminal["motor_fault_snapshot"]=motor_fault
            (run/"terminal.json").write_text(json.dumps(terminal,indent=2)+"\n")
            print(json.dumps(dict(**outcome,exit_reason=exit_reason,faults=faults)))
    # Rendering can be expensive. All sensor and motor owners are released here.
    if config.info.get("coarse_pointcloud_enabled", True):
        try:
            from .pointcloud_report import generate_report
            webpage = generate_report(run, mount=config.mount, body=config.info.get("body_m"),
                                      wheel_model=config.model)
            print(f"ATTUE 3D 点云网页 {webpage}", flush=True)
        except Exception as exc:
            print(f"ATTUE 点云网页生成失败 ({run}): {exc}", file=sys.stderr)
    return int(bool(faults))


def main(argv=None):
    from .unified_execution import FORWARD_CRUISE_STAGES

    p=argparse.ArgumentParser(description=__doc__)
    choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--check",action="store_true",help="static board preflight only")
    choice.add_argument("--drive",action="store_true",help="operator starts the physical ATTUE session")
    p.add_argument("--duration",type=float,default=0.,help="optional driving-session limit in seconds")
    p.add_argument("--start-clear-m",type=float,default=0.,
                   help="operator-verified flat open metres from the nose, in a one-metre-wide strip (0–2, default 0)")
    p.add_argument("--navigation",choices=("unified","legacy"),
                   help="route source (default: unified map); legacy selects the comparison controller")
    p.add_argument("--forward-cruise-rpm", type=int, choices=FORWARD_CRUISE_STAGES,
                   help="test a verified forward speed ceiling in unified navigation (default: 24)")
    p.add_argument("--exploration",action="store_true",
                   help="enable the optional explorer on legacy navigation; unified navigation includes search")
    p.add_argument("--body-follow",action=argparse.BooleanOptionalAction,default=None,
                   help="select legacy navigation with or without body-frame following for comparison")
    p.add_argument("--follow-shadow",action="store_true",
                   help="log a body-frame comparison only; does not control motors")
    p.add_argument("--trace-visual",action="store_true",help="log per-source visual delivery and estimation")
    p.add_argument("--trace-contact",action="store_true",help="log bounded registered-depth and retained-contact evidence")
    p.add_argument("--no-pointcloud",action="store_true",help="disable diagnostic point cloud recording and its post-run 3D report")
    p.add_argument("--no-scene-archive",action="store_true",help="disable sparse navigation snapshots only")
    p.add_argument("--no-vio-archive",action="store_true",help="disable the legacy Gemini VIO archive only")
    p.add_argument("--no-ir-stop",action="store_true",
                   help="skip infrared initialization and stopping for this run only")
    args=p.parse_args(argv)
    if not math.isfinite(args.duration) or args.duration<0:
        p.error("duration must be finite and nonnegative")
    if not math.isfinite(args.start_clear_m) or not 0<=args.start_clear_m<=2:
        p.error("start-clear-m must be a finite measurement between 0 and 2 metres")
    try:
        cfg=preflight(LEGACY,ir_stop_enabled=not args.no_ir_stop)
        legacy_option = args.body_follow is not None or args.follow_shadow
        if legacy_option and args.navigation == "unified":
            p.error("--[no-]body-follow and --follow-shadow select the legacy comparison controller")
        mode = args.navigation or ("legacy" if legacy_option else "unified")
        if mode != "unified" and args.forward_cruise_rpm is not None:
            p.error("--forward-cruise-rpm requires unified navigation")
        cfg.info.update(navigation_settings(mode, forward_cruise_rpm=args.forward_cruise_rpm))
        if mode == "unified":
            # Include validation of the actual default runtime imports in --check.
            from .electronic_parking import check_status_fragment_support
            from .unified_motor import LATE_FEEDBACK_HOLD_S, UnifiedExecutor
            from .unified_session import UnifiedNavigation
            cfg.info["partial_status_recovery"] = check_status_fragment_support()
            cfg.info["wheel_feedback_hold_limit_ms"] = round(1000 * LATE_FEEDBACK_HOLD_S)
            cfg.info["parked_feedback_period_max_ms"] = round(1000 * PARKED_FEEDBACK_PERIOD_S)
        else:
            cfg.info.pop("electronic_parking",None)
        if args.body_follow is not None:
            cfg.info["body_follow_enabled"]=args.body_follow
        if args.follow_shadow:
            cfg.info.update(follow_shadow_enabled=True,follow_shadow_actuation=False)
        if args.trace_visual:
            cfg.info["visual_trace"]=True
        if args.trace_contact:
            cfg.info.update(contact_trace=True,contact_trace_policy=CONTACT_TRACE_POLICY)
        if args.no_pointcloud:
            cfg.info.update(coarse_pointcloud_enabled=False,coarse_pointcloud_max_environment_height_m=None,
                            coarse_pointcloud_path=None,coarse_pointcloud_status=None)
        if args.no_scene_archive:
            cfg.info["scene_archive_enabled"]=False
        if args.no_vio_archive:
            cfg.parser.set("continuous_follow","gemini_vio_record","false")
            cfg.info["vio_archive_enabled"]=False
        if args.exploration:
            cfg.info["exploration_candidate"]=True
        if args.check:
            print(json.dumps(dict(cfg.info,operator_checked_start_clear_m=args.start_clear_m),indent=2,ensure_ascii=False))
            return 0
        if args.exploration:
            return run_board(LEGACY,cfg,args.duration,args.start_clear_m,exploration=True)
        return run_board(LEGACY,cfg,args.duration,args.start_clear_m)
    except (OSError,RuntimeError,ValueError,ImportError) as exc:
        print(f"ATTUE: {exc}",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())

