"""Local-only Navigation entry and real RGB-D/control/wire integration.

No camera, NPU, motor port or graph is opened. Synthetic room surfaces enter
the production Hub, frontend and PnP; only the low-level motor driver is fake.
"""
from contextlib import contextmanager
import hashlib
import logging
import math
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from attue import perception as pc
from attue.exploration_route import select_route
from attue.exploration_runtime import ExplorationWorker
from attue.live_control import Executor
from attue.live_graph import LiveGraph
from attue.live_planner import MEASURED_BODY
from attue.live_sensor import LiveSensorHub,LossSearch
from attue.live_session import Navigation
from test_exploration_wire import ObservedBoardMotor
from test_pair_feedback_schedule import MssdMotorBackend,MssdMotorConfig,MotionWriteCancelled,WheelModel,MotionIntent
from continuous_follow.navigation_runtime import motion_since
from test_live_mapping import BINDING,H,W,MOUNT
from test_perception import target
from test_vio_independent_delivery import Trace,wait_until,row


ROOT=Path(__file__).resolve().parents[1]


def source_hashes():
    files=("attue/live_session.py","attue/local_odometry.py","attue/exploration_runtime.py",
           "attue/live_mapping.py","attue/live_frontend.py","attue/live_sensor.py")
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            for name in files if (ROOT/name).is_file()}


def forbidden_graph(*_args,**_kwargs):
    raise AssertionError("local Navigation invoked a LiveGraph operation")


class MemoryDriver:
    """Wire protocol effects only; status remains measured synthetic standstill."""
    def __init__(self):
        self.trace=[]
        self.after_right=None

    def record(self,operation,side,value):
        stamp=time.monotonic()
        self.trace.append(dict(operation=operation,side=side,value=value,started_at=stamp,completed_at=stamp))

    def set_right_speed(self,value):
        self.record("speed","right",value)
        if value and self.after_right:
            callback,self.after_right=self.after_right,None
            callback()

    def set_left_speed(self,value):
        self.record("speed","left",value)

    def stop(self,side,mode):
        self.record("stop",side,int(mode))

    def read_motor_status(self,side):
        self.record("status",side,None)
        return SimpleNamespace(speed_rpm=0.,error_code=0)


def room(mount):
    """Pinhole RGB/depth of physical floor, back wall and two side walls."""
    geom=pc.camera_geometry(BINDING,(H,W))
    vv,uu=np.mgrid[:H,:W]
    ray=pc.registered_ray(uu,vv,geom)
    optical=np.concatenate((ray,np.ones((H,W,1))),axis=2)
    direction=optical@pc._rotation(mount["pitch_down_deg"],mount["roll_indicator_deg"]).T
    dx,dy,dz=np.moveaxis(direction,-1,0)
    ox,oy,oz=(mount[k] for k in ("camera_x_m","camera_y_m","camera_height_m"))
    distance=np.full((H,W),np.inf)
    for axis,offset in ((dz,-oz),(dx,5.-ox),(dy,2.-oy),(dy,-2.-oy)):
        hit=np.divide(offset,axis,out=np.full_like(axis,np.inf),where=np.abs(axis)>1e-9)
        distance=np.minimum(distance,np.where(hit>.01,hit,np.inf))
    distance=np.minimum(distance,12.)
    world=np.stack((ox+dx*distance,oy+dy*distance,oz+dz*distance),axis=2)
    x,y,z=np.moveaxis(world,-1,0)
    gray=np.uint8(np.clip(120+32*np.sin(22*x+7*z)+28*np.cos(17*y-11*z)
                         +23*np.sin(39*y+15*x+21*z),0,255))
    return cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR),np.rint(distance*1000).astype(np.uint16)


class LocalNavigationRig:
    period=.05

    def __init__(self,folder,*,exploration=False,hold_selector=False):
        self.folder=Path(folder)
        self.mount=dict(MOUNT,pitch_down_deg=16.)
        self.hub=LiveSensorHub(self.mount)
        self.hub.calibration(dict(BINDING,depth_profile=dict(BINDING["depth_profile"],fps=30)))
        self.hub.operator(None)
        self.log=Trace()
        self.image,self.depth=room(self.mount)
        self.model=WheelModel(.816814,1.,1.,80)
        self.selector_entered=threading.Event()
        self.selector_release=threading.Event()
        if not hold_selector:
            self.selector_release.set()
        def actual_selector(*args,**kwargs):
            self.selector_entered.set()
            if not self.selector_release.wait(6.):
                raise RuntimeError("local integration selector gate not released")
            return select_route(*args,**kwargs)
        self.explorer=(ExplorationWorker(actual_selector,MEASURED_BODY).start()
                       if exploration else None)
        self.nav=Navigation(self.hub,self.mount,self.log,self.folder,
            wheel_model=self.model,motion_since=motion_since,explorer=self.explorer)
        config=MssdMotorConfig(port="unused-offline",slave_id=1,baudrate=115200,timeout=.15,
            lib_dir="unused-offline",max_target=80,percent_limit=100,left_sign=-1,right_sign=1,
            forward_target_sign=-1,m1_is_left_wheel=True,exit_parking_mode_on_arm=False,
            stop_mode="emergency",stop_zero_delay_sec=0.,startup_parking_enabled=False)
        backend=MssdMotorBackend(config,logger=logging.getLogger("attue-test-local-navigation"))
        backend.logger.disabled=True
        self.driver=MemoryDriver()
        backend.driver=self.driver
        self.backend=backend
        self.motor=ObservedBoardMotor.__new__(ObservedBoardMotor)
        for name,value in dict(config=config,backend=backend,_stopped=False,_gesture_paused=False,
            _stop_fault=None,_last_status={},_last_stop_write_at=None,_last_write_receipt=None,
            _feedback_recovery_active=False,_write_recovery_active=False,commands=[],pair=(0,0)).items():
            setattr(self.motor,name,value)
        cfg=SimpleNamespace(max_rpm=80,acceleration_rpm_s=80,deceleration_rpm_s=120)
        self.ctl=Executor(self.motor,self.model,cfg,self.nav,self.log,threading.Event(),
                          MotionIntent,motion_since)
        self.ctl.cancel_error=MotionWriteCancelled
        self.motor.executor=self.ctl
        self.guards=[]
        def guard(intent,pair_start=False):
            self.guards.append(dict(sequence=intent.sequence,phase="pair_start" if pair_start else "side"))
            return self.ctl.guard(intent,pair_start=pair_start)
        self.motor.motion_guard=guard
        self.motor.motion_pair_guard=lambda intent:guard(intent,pair_start=True)
        self.cap=0
        self.generation=1
        self.last_seen=None
        self.last_tick=None
        self.ticks=[]
        self.frames={}
        self.write_cancellations=[]
        self.close_wall_s=None
        self.live_workers_after_close=[]
        self.close_publication_cleared=False

    def start(self):
        self.nav.start()
        return self

    def frame(self,center=None,*,wall=False,late=False,distance=2.2):
        self.cap+=1
        stamp=time.monotonic()
        image=self.image.copy()
        depth=np.full_like(self.depth,250) if wall else self.depth.copy()
        box=[.42,.2,.58,.8] if center is None else [center-.08,.2,center+.08,.8]
        if center is not None:
            left,top,right,bottom=np.rint(np.asarray(box)*[W,H,W,H]).astype(int)
            image[top:bottom,left:right]=24
            if not wall:
                depth[top:bottom,left:right]=round(distance*1000)
        image.flags.writeable=False;depth.flags.writeable=False
        self.hub.image(self.cap,stamp,self.generation,image)
        event=target(self.cap,stamp)
        if center is None:
            event["target"].update(last_seen_at=self.last_seen,detected=False,status="searching",bbox=None,
                                   reason="no_real_detection")
            event["candidates"]=[]
        else:
            self.last_seen=stamp
            event["target"]["bbox"]=box
            event["candidates"][0]["bbox"]=box
        def detection():
            self.hub.target(event["target"],event["candidates"])
            if center is not None:
                self.hub.range(dict(capture_id=self.cap,session_id=1,binding=3,sampled_at=stamp,
                    roi_timestamp=stamp,source_bbox=box,longitudinal_qualified=True,distance_m=distance))
        if not late:
            detection()
        device=round(stamp*1e6)
        self.hub.depth(stamp,self.generation,depth,dict(capture_generation=self.generation,
            source_monotonic=stamp,color_capture_monotonic=stamp,depth_capture_monotonic=stamp+.0002,
            timestamp_source="color:global,depth:global",color_device_us=device,depth_device_us=device+200))
        self.hub.infrared(None,stamp)
        self.frames[self.generation,self.cap]=stamp
        if late:
            time.sleep(.015)
            detection()
        return stamp

    def cycle(self,center=None,*,wall=False,frame=True,late=False,distance=2.2):
        if self.last_tick is not None:
            time.sleep(max(0.,self.last_tick+self.period-time.monotonic()))
        self.ctl.feedback()
        if frame:
            self.frame(center,wall=wall,late=late,distance=distance)
            cap=self.cap
            wait_until(lambda:self.nav.mapper is not None and self.nav.mapper.latest() is not None
                and (self.nav.mapper.latest().camera_generation,self.nav.mapper.latest().cap)==(self.generation,cap),
                description="actual PnP mapping result")
            wait_until(lambda:self.nav.visual is not None and self.nav.visual.cap==cap,
                       description="navigation consumes visual completion")
            if self.nav.visual.pose is not None:
                wait_until(lambda:self.nav.observation is not None and self.nav.observation.cap==cap,
                           description="current depth view at real visual pose")
                # observation is committed before metric selection and planning;
                # let that actual plan publication finish before this tick reads.
                until=time.monotonic()+.12
                while (time.monotonic()<until and self.nav.error is None and
                       (self.nav.route is None or self.nav.route.plan.cap!=cap)):
                    time.sleep(.002)
        self.hub.infrared(None,time.monotonic())
        self.ctl.feedback()
        self.last_tick=time.monotonic()
        self.ticks.append(self.last_tick)
        try:
            self.ctl.tick()
        except MotionWriteCancelled as exc:
            # A concurrent newly completed route can withdraw a transaction.
            # Keep the actual guard result visible and continue observing.
            self.write_cancellations.append(dict(reason=str(exc),partial=bool(exc.partial)))
        return self.motor.pair

    def close(self):
        started=time.monotonic()
        self.selector_release.set()
        self.nav.close()
        self.close_wall_s=time.monotonic()-started
        workers={"navigation":self.nav.thread,"mapper":getattr(self.nav.mapper,"_thread",None),
                 "recorder":getattr(self.nav.recorder,"thread",None),
                 "exploration":getattr(self.explorer,"thread",None),
                 "continuation":getattr(self.nav._continuations,"thread",None)}
        workers.update({f"frontend_{i}":t for i,t in enumerate(self.nav.frontend.threads if self.nav.frontend else ())})
        self.live_workers_after_close=[name for name,thread in workers.items() if thread is not None and thread.is_alive()]
        self.close_publication_cleared=(self.nav.mapper is None or self.nav.mapper.publication()==(None,None,()))

    def negative_heartbeat(self):
        """New RGB/detector evidence with no new registered depth exposure."""
        self.cap+=1
        stamp=time.monotonic()
        self.hub.image(self.cap,stamp,self.generation,self.image)
        event=target(self.cap,stamp)
        event["target"].update(last_seen_at=self.last_seen,detected=False,status="searching",bbox=None,
                               reason="no_real_detection")
        self.hub.target(event["target"],[])


@contextmanager
def local_rig(*,exploration=False,hold_selector=False):
    threads=cv2.getNumThreads()
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix="local-navigation-") as folder:
        instance=LocalNavigationRig(folder,exploration=exploration,hold_selector=hold_selector)
        with patch.multiple(LiveGraph,__init__=forbidden_graph,start=forbidden_graph,
                            poll=forbidden_graph,submit=forbidden_graph,close=forbidden_graph):
            try:
                yield instance.start()
            finally:
                instance.close()
                cv2.setNumThreads(threads)


def wire_nonzero(commands):
    return [command for command in commands if not command["stop"] and any(command["pair"])]


def audit_startup():
    rows=[]
    for exploration in (False,True):
        with local_rig(exploration=exploration) as r:
            r.cycle(.5,late=True)
            r.cycle(.5)
            r.cycle(.5)
            snapshot=r.nav._snapshot()
            rows.append(dict(exploration=exploration,graph_disabled=r.nav.graph is False,
                slam_exists=(r.folder/"slam").exists(),artifacts=[p.name for p in r.folder.iterdir()],
                visual=row(r.nav.visual),mapper_bridge_enabled=r.nav.mapper.bridge_enabled,
                frontend=vars(r.nav.frontend.statistics()),snapshot_scope=snapshot.scope if snapshot else None,
                snapshot_empty_hints=(snapshot is not None and len(snapshot.static_points_map)==0),
                nonzero_commands=len(wire_nonzero(r.motor.commands)),navigation_error=repr(r.nav.error) if r.nav.error else None))
        rows[-1]["close_wall_s"]=r.close_wall_s
        rows[-1]["live_workers_after_close"]=r.live_workers_after_close
        rows[-1]["close_publication_cleared"]=r.close_publication_cleared
    return rows


def audit_local_flow():
    with local_rig(exploration=True,hold_selector=True) as r:
        for _ in range(4):
            r.cycle(.5)
        follow=wire_nonzero(r.motor.commands)
        # A real near-person depth/range ends the earlier FOLLOW segment.
        # The subsequent disappearance can then admit a scan of its own.
        for _ in range(3):
            r.cycle(.5,distance=1.4)
        # A new real sighting arrives between control reads after the STOP
        # barrier. It supplies the loss episode's fresh source authority.
        r.ctl.feedback()
        r.frame(.5,distance=1.4)
        wait_until(lambda:r.explorer.anchor is not None and r.explorer.anchor.cap==r.cap,
                   description="new real metric sighting after the completed STOP")
        last_seen=r.last_seen
        original_epoch=r.nav.epoch
        for _ in range(4):
            r.cycle()
        # Keep real observations and 20Hz feedback flowing through the original
        # three-second scan budget; no clock fields or policy limits change.
        while time.monotonic()-last_seen<3.12:
            r.cycle()
        scan=[c for c in wire_nonzero(r.motor.commands) if c["behavior"]=="SEARCH"
              and c["exploration_token"] is None]
        scan_expired=r.hub.loss_search(time.monotonic()) is None
        r.selector_release.set()
        deadline=time.monotonic()+3.
        while time.monotonic()<deadline and not any(c["exploration_token"] is not None
                                                    for c in wire_nonzero(r.motor.commands)):
            r.cycle()
        local=[c for c in wire_nonzero(r.motor.commands) if c["exploration_token"] is not None]
        result=r.explorer.latest()
        anchor=r.explorer.anchor
        snapshot=r.nav._snapshot()
        elapsed=time.monotonic()-last_seen
        wall_start=len(r.driver.trace)
        for _ in range(3):
            r.cycle(wall=True)
        wall_trace=r.driver.trace[wall_start:]
        wall_plan=r.nav.route.plan if r.nav.route else None
        return dict(source_hashes=source_hashes(),follow_commands=len(follow),scan_commands=len(scan),
            scan_expired_at_original_budget=scan_expired,loss_elapsed_s=elapsed,
            scan_duration_s=LossSearch.duration_s,scan_max_turn_deg=math.degrees(LossSearch.max_turn),
            exploration_max_episode_s=r.explorer.max_episode_s,pilot_rpm=r.ctl.limit,
            configured_control_period_s=r.period,tick_count=len(r.ticks),
            local_commands=len(local),local_kinds=sorted(set(c["behavior"] for c in local)),
            last_target_stamp=last_seen,local_target_stamps=[c["target_stamp"] for c in local],
            original_metric_stamp=last_seen+.0002,
            anchor_stamp=anchor.stamp if anchor else None,epoch=original_epoch,
            final_epoch=r.nav.epoch,route_kind=result.kind if result else None,
            snapshot_scope=snapshot.scope if snapshot else None,
            no_global_hints=(snapshot is not None and len(snapshot.static_points_map)==0),
            paired_wire_orders=[[x["side"] for x in c["wire"] if x["operation"]=="speed" and x["value"]]
                                for c in local],
            register_guard_phases=[[g["phase"] for g in r.guards if g["sequence"]==c["sequence"]] for c in local],
            wall_plan_reason=wall_plan.reason if wall_plan else r.nav.reason,
            wall_nonzero_writes=[x for x in wall_trace if x["operation"]=="speed" and x["value"]],
            wall_execution_cleared=r.ctl.execution is None,navigation_error=repr(r.nav.error) if r.nav.error else None,
            explorer_error=r.explorer.error,write_cancellations=list(r.write_cancellations))


def audit_pause_epoch_and_frozen_depth():
    report={}
    with local_rig(exploration=True) as r:
        for _ in range(4):r.cycle(.5)
        for _ in range(5):r.cycle()
        wait_until(lambda:r.explorer.latest() is not None,description="actual local exploration result")
        wait_until(lambda:r.nav.route is not None and r.nav.route.plan.exploration_token is not None,
                   description="nonempty local exploration route before pause")
        old_route=r.nav.route
        old_token=old_route.plan.exploration_token
        token_was_valid=r.explorer.valid(old_token,time.monotonic())
        if not token_was_valid:
            raise AssertionError("pause fixture needs a live exploration token")
        paused_at=len(r.driver.trace)
        r.hub.operator("gesture_paused")
        r.cycle()
        paused=dict(old_token=old_token,token_was_valid=token_was_valid,
                    anchor_cleared=r.explorer.anchor is None,result_cleared=r.explorer.latest() is None,
                    old_token_invalid=not r.explorer.valid(old_token,time.monotonic()),
                    pair=r.motor.pair)
        r.hub.operator(None)
        for _ in range(3):r.cycle()
        paused.update(resume_requires_sighting=r.explorer.anchor is None,
            no_nonzero_after_pause=not any(x["operation"]=="speed" and x["value"]
                                          for x in r.driver.trace[paused_at:]))
        report["pause"]=paused
        for _ in range(3):r.cycle(.5)
        for _ in range(3):r.cycle()
        old_snapshot=r.nav._snapshot()
        old_epoch=r.nav.epoch
        old_anchor=r.explorer.anchor
        old_loss=r.hub.exploration_support(time.monotonic())
        if old_snapshot is None or old_anchor is None or old_loss is None:
            raise AssertionError("epoch fixture needs an actual old map/anchor/loss")
        # A genuinely missing source interval produces a same-camera PnP epoch
        # break. Feedback/IR keep running; no timestamp is fast-forwarded.
        gap_start=time.monotonic()
        while time.monotonic()-gap_start<.38:r.cycle(frame=False)
        r.cycle()
        r.cycle()
        new_snapshot=r.nav._snapshot()
        if new_snapshot is None:
            raise AssertionError("epoch fixture needs a real recovered new local frame")
        stale_map_rejected=not r.explorer.submit(r.nav.observation,old_snapshot,old_loss)
        map_rows=[fields for name,fields in r.log.rows if name=="attue_map"]
        before_logs=[f for f in map_rows if f["epoch"]==old_epoch and f["pose"] is not None]
        after_logs=[f for f in map_rows if f["epoch"]==r.nav.epoch and f["pose"] is not None]
        no_pose_logs=[f for f in map_rows if f["pose"] is None]
        report["epoch"]=dict(old_epoch=old_epoch,new_epoch=r.nav.epoch,
            old_scope=old_snapshot.scope,new_scope=new_snapshot.scope if new_snapshot else None,
            old_anchor_stamp=old_anchor.stamp if old_anchor else None,
            active_anchor_cleared=r.explorer.anchor is None,
            stale_map_rejected=stale_map_rejected,
            old_snapshot_does_not_match=not old_snapshot.matches(r.nav.epoch[0],r.nav.epoch),
            mapper=row(r.nav.visual),navigation_error=repr(r.nav.error) if r.nav.error else None,
            trajectory_log_checks=dict(
                initial_epoch_is_session_relative=bool(before_logs) and all(f["odometry_pose_role"]=="session_relative" for f in before_logs),
                new_epoch_is_independent_unaligned=bool(after_logs) and all(f["odometry_pose_role"]=="independent_unaligned" for f in after_logs),
                stable_frame_within_epoch=len(set(f["odometry_frame_id"] for f in before_logs))==1 and len(set(f["odometry_frame_id"] for f in after_logs))==1,
                frame_changes_at_epoch=bool(before_logs and after_logs) and before_logs[-1]["odometry_frame_id"]!=after_logs[-1]["odometry_frame_id"],
                no_pose_has_no_frame=bool(no_pose_logs) and all(f["odometry_pose_role"] is None and f["odometry_frame_id"] is None and f["odometry_scope"] is None for f in no_pose_logs),
                no_forged_continuity=all(f["odometry_continuity_verified"] is False for f in map_rows)
                    and not new_snapshot.continuity_verified and new_snapshot.reference_scope is None,
                stable_session_and_run=len(set(f["odometry_session_id"] for f in map_rows))==1 and all(f["run_id"]==r.folder.name for f in map_rows),
                original_rgb_exposure=all(f["color_exposure"]==r.frames[f["epoch"][0],f["cap"]]
                    and f["capture_source"]==r.frames[f["epoch"][0],f["cap"]] for f in map_rows)),
            trajectory_before=before_logs[-1] if before_logs else None,
            trajectory_after=after_logs[-1] if after_logs else None)
    report["close_wall_s"]=r.close_wall_s
    report["live_workers_after_close"]=r.live_workers_after_close
    with local_rig(exploration=True) as r:
        for _ in range(4):r.cycle(.5)
        deadline=time.monotonic()+2.
        while time.monotonic()<deadline and not any(c["exploration_token"] is not None
                                                    for c in wire_nonzero(r.motor.commands)):
            r.cycle()
        active_local=[c for c in wire_nonzero(r.motor.commands) if c["exploration_token"] is not None]
        frozen=r.nav.mapper.latest()
        original_snapshot=r.nav._snapshot()
        accepted_before=r.nav.mapper.statistics().accepted
        started=time.monotonic()
        tick_start=len(r.ticks)
        while time.monotonic()-started<8.25:
            r.negative_heartbeat()
            r.cycle(frame=False)
        completed=time.monotonic()
        current=r.nav.mapper.latest()
        snapshot=r.nav._snapshot()
        admissions=[f for name,f in r.log.rows if name=="attue_execution_admitted"
                    and f["admitted_at"]>started+.30]
        final_nonzero=[x for x in r.driver.trace if x["operation"]=="speed" and x["value"]
                       and x["started_at"]>completed-.25]
        spacings=np.diff(r.ticks[tick_start:])
        report["frozen_depth"]=dict(actual_wait_s=completed-started,
            had_real_local_wire_ack=bool(active_local),new_negative_capture_count=r.cap-frozen.cap,
            original_map_cap=frozen.cap,current_map_cap=current.cap,
            original_map_stamp=frozen.depth_exposure_s,current_map_stamp=current.depth_exposure_s,
            original_snapshot_stamp=original_snapshot.source_stamp,current_snapshot_stamp=snapshot.source_stamp,
            mapper_admissions_unchanged=r.nav.mapper.statistics().accepted==accepted_before,
            no_new_execution_from_stale_depth=not admissions,final_nonzero_writes=final_nonzero,
            execution_cleared=r.ctl.execution is None,final_pair=r.motor.pair,
            observed_control_period_p50_s=float(np.median(spacings)),
            observed_control_period_p95_s=float(np.percentile(spacings,95)),
            navigation_error=repr(r.nav.error) if r.nav.error else None,
            write_cancellations=list(r.write_cancellations))
    report["frozen_close_wall_s"]=r.close_wall_s
    report["frozen_live_workers_after_close"]=r.live_workers_after_close
    return report


def startup_checks(reports):
    checks={}
    for report in reports:
        prefix="exploration" if report["exploration"] else "ordinary"
        checks.update({prefix+"_"+name:passed for name,passed in dict(
            graph_disabled=report["graph_disabled"],no_slam_or_global_map=report["artifacts"]==["scenes"],
            mapper_bridge_enabled=report["mapper_bridge_enabled"],
            real_pnp=report["visual"]["inliers"]>25,
            actual_late_visual=report["frontend"]["late_visual_dispatched"]>=1,
            actual_direct_dispatch=report["frontend"]["visual_dispatched"]>=3,
            empty_global_hints=report["snapshot_empty_hints"],
            navigation_healthy=report["navigation_error"] is None,
            bounded_close=report["close_wall_s"]<1.,
            workers_joined=not report["live_workers_after_close"],
            closed_publication_cleared=report["close_publication_cleared"]).items()})
    return checks


def flow_checks(report):
    return dict(actual_follow_wire=report["follow_commands"]>0,
        actual_scan_wire=report["scan_commands"]>0,
        original_scan_budget=report["scan_expired_at_original_budget"] and report["scan_duration_s"]==3.
            and report["scan_max_turn_deg"]==65.,
        original_episode_budget=report["exploration_max_episode_s"]==30.,
        original_control_settings=report["pilot_rpm"]==24 and report["configured_control_period_s"]==.05,
        local_waypoint_reaches_wire=report["local_commands"]>0,
        original_metric_source=report["anchor_stamp"]==report["original_metric_stamp"] and
            all(t==report["original_metric_stamp"] for t in report["local_target_stamps"]),
        right_then_left=bool(report["paired_wire_orders"]) and all(order==["right","left"] for order in report["paired_wire_orders"]),
        all_three_register_guards=bool(report["register_guard_phases"]) and all(phases==["side","pair_start","side"] for phases in report["register_guard_phases"]),
        no_global_hints=report["no_global_hints"],
        current_wall_revokes_nonzero=not report["wall_nonzero_writes"] and report["wall_execution_cleared"],
        navigation_healthy=report["navigation_error"] is None,
        exploration_healthy=report["explorer_error"] is None)


def barrier_checks(report):
    p=report["pause"];e=report["epoch"];f=report["frozen_depth"]
    checks=dict(pause_started_with_valid_token=p["old_token"] is not None and p["token_was_valid"],
        pause_clears_anchor_and_result=p["anchor_cleared"] and p["result_cleared"],
        pause_invalidates_old_token=p["old_token_invalid"],pause_stops_pair=tuple(p["pair"])==(0,0),
        resume_needs_new_real_sighting=p["resume_requires_sighting"],
        pause_has_no_nonzero_register=p["no_nonzero_after_pause"],
        real_source_gap_creates_new_epoch=e["old_epoch"]!=e["new_epoch"],
        epoch_break_creates_distinct_scope=e["old_scope"]!=e["new_scope"],
        old_anchor_not_carried_to_new_scope=e["active_anchor_cleared"],
        old_map_not_applied_to_new_epoch=e["stale_map_rejected"] and e["old_snapshot_does_not_match"],
        epoch_navigation_healthy=e["navigation_error"] is None,
        freeze_started_after_actual_local_wire=f["had_real_local_wire_ack"],
        freeze_waited_real_finite_budget=f["actual_wait_s"]>=8.,
        fresh_negative_heartbeats_continue=f["new_negative_capture_count"]>100,
        frozen_depth_source_preserved=f["original_map_cap"]==f["current_map_cap"] and
            f["original_map_stamp"]==f["current_map_stamp"] and
            f["original_snapshot_stamp"]==f["current_snapshot_stamp"],
        frozen_depth_no_mapper_replay=f["mapper_admissions_unchanged"],
        frozen_depth_no_new_executions=f["no_new_execution_from_stale_depth"],
        frozen_depth_stops_after_budget=f["execution_cleared"] and tuple(f["final_pair"])==(0,0)
            and not f["final_nonzero_writes"],
        real_twenty_hz_control=.045<f["observed_control_period_p50_s"]<.060,
        frozen_navigation_healthy=f["navigation_error"] is None,
        close_has_no_new_stall=report["close_wall_s"]<1. and report["frozen_close_wall_s"]<1.,
        close_joins_all_workers=not report["live_workers_after_close"] and not report["frozen_live_workers_after_close"])
    checks.update(e["trajectory_log_checks"])
    return checks


class LocalNavigationTests(unittest.TestCase):
    def test_ordinary_and_exploration_start_never_touch_live_graph(self):
        rows=audit_startup()
        for name,passed in startup_checks(rows).items():
            with self.subTest(check=name):
                self.assertTrue(passed,rows)

    def test_follow_loss_scan_local_route_reaches_production_dual_writer_and_wall_revokes(self):
        report=audit_local_flow()
        for name,passed in flow_checks(report).items():
            with self.subTest(check=name):
                self.assertTrue(passed,report)

    def test_pause_epoch_and_real_clock_frozen_depth_cannot_reuse_old_local_authority(self):
        report=audit_pause_epoch_and_frozen_depth()
        for name,passed in barrier_checks(report).items():
            with self.subTest(check=name):
                self.assertTrue(passed,report)


if __name__=="__main__":
    unittest.main()
