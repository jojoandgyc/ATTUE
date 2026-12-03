"""Exchange immutable, time-stamped observations between the board's independent workers."""
from collections import OrderedDict, deque
from dataclasses import dataclass, replace
import math
from pathlib import Path
import threading
import time

import numpy as np

from . import raster_native
from .action_execution import motion_from_feedback
from .angular_check import gyro_to_color
from .latest_raw import contact_source, contact_world_patch, evidence_for_packet
from .live_alignment import ALIGN_ACTION, ALIGN_CENTER, MOVING_CENTER, build_alignment
from .live_control import ALIGNMENT_PENDING, Route
from .live_handoff import CurrentView, pose_at
from .live_mapping import ExposureClockError, MappingWorker, ORIGIN, prepare_current, _validate_clock
from .local_odometry import LocalOdometryFrames
from .live_planner import LivePlanner
from .perception import RESOLUTION
from .live_record import SnapshotWriter
from .route_handoff import following_distance_hold
from .start_area import StartArea
from .stationary_start import stationary_view
from .spatial_frames import (BASE, apply_planar, inverse_planar, odom_frame_id,
                             route_frame_matches)


_CONTINUATION_BLOCKS = frozenset(("navigation_closing","navigation_failure","localization_failure","frame_scope_mismatch",
    "localization_restarting","wheel_vision_disagreement","wheel_history_gap"))
_WHEEL_FAULTS = ("wheel_vision_disagreement", "wheel_history_gap")
_NON_DECISIONS = frozenset(("stale_or_future_observation","older_map","no_bound_target",
                          "no_current_depth_evidence","epoch_mismatch"))
_PENDING_PUBLICATIONS = frozenset(('waiting_for_metric_target','waiting_for_visual_anchor',
                                   'waiting_for_current_depth','waiting_for_pose_transform'))
_ALIGNMENT_FALLBACKS = frozenset((None,"localization_restarting","edge_metric_unavailable",
                                "loss_search_ended","target_stale"))


@dataclass(frozen=True)
class FollowDistanceEvidence:
    cap: int
    exposure_s: float
    published_s: float
    distance_m: float
    remaining_m: float
    camera_offset_m: float


def _route_evidence_floor(plan):
    """Old bearing is descriptive; new search authorization must cross the fault."""
    stamp = plan.target_stamp
    if getattr(plan, "wheel_search_recovery", False):
        authority = getattr(plan, "authority_stamp", None)
        stamp = -math.inf if authority is None else authority
    return min(plan.map_stamp, stamp)


def at_exposure(samples, stamp):
    """Interpolate only measured axle poses in one uninterrupted epoch."""
    before = after = None
    for t, pose in samples:
        if abs(stamp-t) < .000001:
            return pose
        if t < stamp:
            before = t, pose
        elif t > stamp:
            after = t, pose
            break
    if before is None or after is None or after[0]-before[0] > .25:
        return None
    t, a = before
    u = (stamp-t)/(after[0]-t)
    b = after[1]
    yaw = math.remainder(b[2]-a[2], 2*math.pi)
    return (a[0]+u*(b[0]-a[0]), a[1]+u*(b[1]-a[1]), a[2]+u*yaw)


class Navigation:
    """One plan publisher. The executor only reads the last completed publication."""
    def __init__(self, hub, mount, log, run_dir, *, mapper=None, graph=None, clock=time.monotonic,
                 start_clear_m=0., wheel_model=None, motion_since=None, explorer=None,
                 visible_alignment=False, pointcloud=None, follow_shadow_deceleration=None,
                 scene_archive=True, visual_trace=False, contact_trace=False,
                 require_scoped_tf=False,route_decision_period_s=0.,body_follow=False):
        self.hub, self.mount, self.log = hub, mount, log
        self.run_dir, self.clock = Path(run_dir), clock
        # Retain the constructor argument for offline callers; live navigation
        # owns only local odometry and never adopts a graph backend.
        self.mapper, self.graph = mapper, False
        self.local_odometry=LocalOdometryFrames(clock=clock)
        self._session_first_pose_epoch = None
        self._mapper_init_lock = threading.Lock()
        self.explorer = explorer
        self.pointcloud = pointcloud
        self.scene_archive=scene_archive
        self.visual_trace=visual_trace
        self.contact_trace=contact_trace
        self.require_scoped_tf=require_scoped_tf
        self.route_decision_period_s=float(route_decision_period_s)
        if not math.isfinite(self.route_decision_period_s) or self.route_decision_period_s<0:
            raise ValueError('invalid route decision period')
        self._last_plan_started=-math.inf
        self._follow_shadow=None
        self._body_planner = (LivePlanner(camera_xy=(float(mount["camera_x_m"]),float(mount["camera_y_m"])))
                              if body_follow and wheel_model is not None and motion_since is not None else None)
        self._body_ready = threading.Event() if self._body_planner is not None else None
        self._body_thread = self._body_candidate = self._body_input = None
        self._body_depth_proposal = None
        self._body_search_side = None
        self._body_wait = None
        self._direction_replan_after = -math.inf
        self._exploration_logged = None
        self.planner = LivePlanner(camera_xy=(float(mount["camera_x_m"]),float(mount["camera_y_m"])))
        self.start_area = StartArea(start_clear_m,self.planner.body)
        self.static = None
        self.start_cells = 0
        self.route = None
        self.reason = "waiting_for_localization"
        self.lock = threading.Lock()
        self.quit = threading.Event()
        self.thread = None
        self.poses = deque(maxlen=24)
        self.visual_history = deque(maxlen=64)
        self._archived_control = None
        self.people = {}
        self.frames = OrderedDict()
        self.observation = self.epoch = self.last_decision = self.error = None
        self.current = CurrentView(mount,wheel_model,motion_since,clock) if motion_since is not None else None
        self.wheels = deque(maxlen=48)
        self.visual = self.view_key = None
        self.epoch_start = self.feedback_floor = -math.inf
        self.wheel_agrees = True
        self.frontend = None
        self.last_visual_submission = None
        self.left_start = threading.Event()
        self.start_packet = self.rebind_since = self.rebind_attempt = self.wheel_stamp = None
        self.search_reference = self.search_side = None
        self.recorder = None
        self.control_wheels = deque(maxlen=48)
        self._continuation = None
        self._stopped_following_hold = None
        self._publication = 0
        self._continuations = None
        self._logged_continuation = None
        self._execution_candidate = None
        self._execution_block = None
        self._localization_reset_epoch = None
        self._localization_reset_at = -math.inf
        self._wheel_fault_at = {}
        self._wheel_fault_source = {}
        self._wheel_recovered_at = {}
        self._wheel_wait = None
        self._wheel_comparison = self._wheel_comparison_sample = None
        self._execution_handoffs = OrderedDict()
        self.visible_alignment=visible_alignment
        self._alignment_lock=threading.Lock()
        self._alignment=None
        self._alignment_attempt=None
        self._alignment_rejection=None
        self._last_candidate_read=None
        self._search_arbitration=None
        self._plan_wait_at=None
        self._plan_wait_repeats=0
        if follow_shadow_deceleration is not None:
            from .live_follow_shadow import LiveFollowShadow
            if self.current is None:
                raise ValueError("follow shadow requires the board wheel model")
            self._follow_shadow=LiveFollowShadow(self.hub,self._follow_shadow_inputs,self.current.model,
                self.log,camera_xy=self.planner.camera_xy,follow_distance=self.planner.follow_distance,
                deceleration_rpm_s=follow_shadow_deceleration,clock=self.clock)

    def start(self):
        self.planner.warmup(ORIGIN, RESOLUTION)
        if self._body_planner is not None:
            self._body_planner.warmup(ORIGIN, RESOLUTION)
        if self.scene_archive:
            self.recorder = SnapshotWriter(self.run_dir/"scenes")
            self.recorder.start()
        if self.pointcloud is not None:
            try:
                self.pointcloud.start()
            except (OSError, RuntimeError) as exc:
                self.log.emit("attue_pointcloud_unavailable", error=str(exc))
                self.pointcloud = None
        self.log.emit("attue_navigation_mode",frame="local_odometry",
                      graph_backend=False,global_map_recording=False,
                      coarse_pointcloud=self.pointcloud is not None,scene_archive=self.scene_archive,
                      visual_trace=self.visual_trace)
        if self.mapper is not None:
            self.mapper.start()
        if self.current:
            from .live_frontend import LiveFrontend
            self.start_continuation()
            self.frontend = LiveFrontend(self.hub,self.mount,self.log,self.clock,
                on_ready=self._observations_ready,wheel_model=self.current.model,raw_fanout=True,
                on_visual=self._submit_raw_visual,visual_trace=self.visual_trace,
                contact_trace=self.contact_trace)
            self.frontend.start()
            if self._follow_shadow is not None:
                self._follow_shadow.start()
            if self._body_ready is not None:
                self._body_thread = threading.Thread(target=self._body_follow_loop,
                                                    name="attue-body-follow", daemon=True)
                self._body_thread.start()
        if self.frontend is not None and hasattr(self.mapper, "set_on_ready"):
            self.mapper.set_on_ready(self.frontend.updated.set)
        if self.explorer is not None:
            self.explorer.on_ready = self.frontend.updated.set if self.frontend else None
            self.explorer.start()
        self.thread = threading.Thread(target=self._run, name="attue-route-publisher", daemon=True)
        self.thread.start()
        return self

    def start_continuation(self):
        from .continuation_worker import ContinuationWorker
        if self._continuations is None:
            self._continuations = ContinuationWorker(clock=self.clock,on_error=self._continuation_error).start()
            self._continuations.invalidate(self._publication)
        return self._continuations

    def _continuation_error(self,job,result):
        # This is an optional proposal, not the accepted geometry or live
        # safety state. Log once per failed job on its producer thread.
        self.log.emit('attue_continuation_rejected',cap=job.packet.cap,revision=job.revision,
                      source_exposure=job.packet.depth_exposure_s,completed_at=result.completed_at,
                      error=f'{type(result.error).__name__}: {result.error}'[:300])

    def _commit_route(self, route, stamp):
        """Called under self.lock; duplicate work keeps its first handoff time."""
        from .action_execution import candidate_key
        key = candidate_key(route)
        first = self._execution_handoffs.get(key)
        stamp = stamp if first is None else min(first,stamp)
        self._execution_handoffs[key] = stamp
        self._execution_handoffs.move_to_end(key)
        while len(self._execution_handoffs)>512:
            self._execution_handoffs.popitem(last=False)
        return replace(route,accepted_at=stamp)

    @staticmethod
    def _direction_source_floor(plan):
        authority = getattr(plan,"authority_stamp",None)
        return min(plan.map_stamp,plan.target_stamp if authority is None else authority)

    def _publish(self, route, reason=None):
        wheel_ready = None
        with self.lock:
            now = self.clock()
            verdict=None
            plan_reason=getattr(route.plan,'reason',None) if route is not None else None
            if route is not None:
                if plan_reason in _NON_DECISIONS:
                    verdict=plan_reason
                elif self._direction_source_floor(route.plan)<self._direction_replan_after:
                    verdict='before_direction_replan'
                elif not self._route_frame_matches(route):
                    verdict='frame_scope_mismatch'
                elif not max(route.plan.map_stamp,route.plan.target_stamp) <= now < route.plan.valid_until:
                    verdict="plan_source_outside_window_at_publication"
                else:
                    verdict=self._wheel_route_fault(route)
            ready=route is not None and not verdict
            if verdict=='frame_scope_mismatch':
                # Rejected incoming TF says nothing about the accepted route's
                # immutable TF. The actual epoch/owner checks remain separate.
                route,reason=None,'waiting_for_pose_transform'
            if ready and isinstance(route,Route) and hasattr(route,"accepted_at"):
                # This is the actual plan handoff, not a new camera exposure.
                route = self._commit_route(route,now)
            self.route, self.reason = route, reason
            if reason in _CONTINUATION_BLOCKS:
                if reason == "localization_restarting" and (
                    self._execution_block != reason or self._localization_reset_epoch != self.epoch
                ):
                    # One actual reset episode, not each control poll of its
                    # latched status, invalidates older admission sources.
                    self._localization_reset_epoch = self.epoch
                    self._localization_reset_at = now
                if reason in _WHEEL_FAULTS and self._execution_block != reason:
                    if reason != "wheel_vision_disagreement" or self.wheel_agrees:
                        self._wheel_fault_at[reason] = now
                    else:
                        self._wheel_fault_at.setdefault(reason, now)
                self._execution_candidate = None
                self._execution_block = reason
            elif ready:
                if self._execution_block in _WHEEL_FAULTS:
                    wheel_ready = self._wheel_transition(self._execution_block, "route_ready",
                        cap=route.plan.cap,map_exposure=route.plan.map_stamp,
                        target_exposure=route.plan.target_stamp,
                        authority_exposure=getattr(route.plan,"authority_stamp",None))
                self._execution_candidate = route
                self._execution_block = None
            pending = ((route is None and reason in _PENDING_PUBLICATIONS)
                       or (route is not None and (verdict in _NON_DECISIONS or verdict=="before_direction_replan"
                            or verdict=='plan_source_outside_window_at_publication' and self._continuation is not None
                            or plan_reason=='no_viable_sweep' and getattr(route.plan,'blocker',None)
                            and route.plan.blocker[0]=='unknown')))
            if not pending:
                self._publication += 1
                self._logged_continuation = None
                self._stopped_following_hold = None
                self._continuation = (route if route is not None and
                    (route.plan.action in ("straight","reverse","arc_left","arc_right")
                     or ready and following_distance_hold(route.plan)) else None)
                if self._continuations is not None:
                    self._continuations.invalidate(self._publication)
        if wheel_ready is not None:
            self.log.emit("attue_wheel_state", **wheel_ready)
        self._queue_continuation()
        return now,verdict or ("offered_to_executor" if ready else reason)

    def _route_frame_matches(self,route):
        return (not self.require_scoped_tf or route.plan.action==ALIGN_ACTION
                or route_frame_matches(route,self.local_odometry.session_id,self.epoch))

    def feedback(self, row):
        self.hub.wheel(row, accepted=True)
        with self.lock:
            self.control_wheels.append((row["timestamp"],row["left_rpm"],row["right_rpm"],True))
        if self.frontend is not None and hasattr(self.frontend, "updated"):
            self.frontend.updated.set()
        if self._follow_shadow is not None:
            self._follow_shadow.notify()
        if self._body_ready is not None:
            self._body_ready.set()
        self._queue_continuation()

    def confirm_following_hold_stopped(self, route):
        with self.lock:
            if route is not self._continuation or route is self._stopped_following_hold:
                return
            self._stopped_following_hold = route
        self._queue_continuation()

    def request_direction_replan(self, route, event_at):
        """A physical transition consumed the prior geometry; require a new exposure."""
        with self.lock:
            self._direction_replan_after = max(self._direction_replan_after,event_at)
            for field in ("_execution_candidate", "_body_candidate", "_body_depth_proposal", "_continuation"):
                prior = getattr(self,field)
                if prior is not None and min(prior.plan.map_stamp,prior.plan.target_stamp)<event_at:
                    setattr(self,field,None)
            self._publication += 1
            self._logged_continuation = None
            if self._continuations is not None:
                self._continuations.invalidate(self._publication)
        if self._body_ready is not None:
            self._body_ready.set()
        if self.frontend is not None:
            self.frontend.updated.set()

    def _wheel_transition(self, reason, phase, **evidence):
        """Called under the navigation lock with the original fault time."""
        return dict(reason=reason,phase=phase,event_at=self._wheel_fault_at.get(reason),
                    epoch=self.epoch,**evidence)

    def _record_wheel_fault(self, reason, source, stamp=None, *, reset_history=False, **evidence):
        stamp = self.clock() if stamp is None else stamp
        with self.lock:
            if reset_history:
                self.feedback_floor = max(self.feedback_floor, stamp)
                self.control_wheels.clear()
            active_source = self._wheel_fault_source.get(reason)
            if active_source == source or (active_source is not None and not reset_history):
                return
            self._wheel_fault_at[reason] = stamp
            if self.current is not None:
                self._wheel_fault_source[reason] = source
            self._wheel_wait = None
            if reason == "wheel_vision_disagreement":
                self.wheel_agrees = False
            self._publication += 1
            self.route, self.reason = None, reason
            self._execution_candidate = None
            self._execution_block = reason
            self._continuation = self._logged_continuation = None
            self._stopped_following_hold = None
            if self._continuations is not None:
                self._continuations.invalidate(self._publication)
            event = self._wheel_transition(reason, "fault", source=source, **evidence)
        self.log.emit("attue_wheel_state", **event)

    def invalidate_wheels(self, stamp):
        self.left_start.set()
        self._record_wheel_fault("wheel_history_gap", "feedback_stream_reset", stamp,
                                 reset_history=True)

    def stale_wheel_feedback(self, stamp, sampled_at):
        self._record_wheel_fault("wheel_history_gap", "latest_feedback_stale", stamp,
            sampled_at=sampled_at, sample_age_s=None if sampled_at is None else stamp-sampled_at)

    def _recover_wheels(self, reason, evidence_at, **evidence):
        with self.lock:
            if evidence_at < self._wheel_fault_at.get(reason, -math.inf):
                return False
            source = self._wheel_fault_source.pop(reason, None)
            if source is None:
                return False
            if reason == "wheel_vision_disagreement":
                self.wheel_agrees = True
            self._wheel_recovered_at[reason] = self._wheel_fault_at[reason], evidence_at
            self._wheel_wait = None
            event = self._wheel_transition(reason, "evidence_recovered", source=source,
                                           evidence_at=evidence_at, **evidence)
        self.log.emit("attue_wheel_state", **event)
        return True

    def _wheel_recovery_floor(self):
        with self.lock:
            if self._execution_block in _WHEEL_FAULTS:
                return max(self._wheel_fault_at.get(self._execution_block, -math.inf),
                           self.feedback_floor, self.epoch_start)
        return -math.inf

    def _report_wheel_wait(self, waiting_for):
        with self.lock:
            reason = self._execution_block
            if reason not in _WHEEL_FAULTS:
                return
            state = reason, self._wheel_fault_at[reason], waiting_for
            if state == self._wheel_wait:
                return
            self._wheel_wait = state
            event = self._wheel_transition(reason, "waiting", waiting_for=waiting_for)
        self.log.emit("attue_wheel_state", **event)

    def motion_attempted(self):
        self.left_start.set()

    def _start_reference(self, obs, anchor=None):
        packet = self.frames.get((obs.camera_generation, obs.cap))
        if packet is not None and packet.person_boxes is not None:
            return packet
        # A fast depth grid can be ready before any usable person mask. Its
        # already localized visual anchor is also a reference for this placement
        # only when the intervening measured wheel motion was zero.
        anchor = self.visual if anchor is None else anchor
        if (obs.source == "current_rgbd_visual_anchor_wheels" and anchor is not None
                and (anchor.camera_generation, anchor.epoch) == (obs.camera_generation, obs.epoch)
                and anchor.pose == obs.pose and not self.left_start.is_set()):
            packet = self.frames.get((anchor.camera_generation, anchor.cap))
            if packet is not None and packet.person_boxes is not None:
                return packet
        return None

    def _pause_start_area(self, obs):
        area = self.start_area
        if area.anchor is None or area.retired:
            return
        if (self.current is None or self.left_start.is_set() or self.start_packet is None
                or obs.camera_generation != self.start_packet.camera_generation):
            area.break_epoch()
        elif self.rebind_since is None:
            self.rebind_since = self.poses[-1][0] if self.poses else obs.depth_exposure_s
            self.rebind_attempt = None

    def _restore_start_area(self, obs, packet):
        if self.rebind_since is None:
            return
        area = self.start_area
        t = obs.depth_exposure_s
        if not self.rebind_since <= t:
            return
        expired = (self.left_start.is_set() or t-area.stamp>25.
                   or obs.camera_generation != self.start_packet.camera_generation)
        frames = tuple(self.frames.values())
        if frames and frames[0].depth_exposure_s>self.rebind_since:
            expired = True
        if not expired and packet is not None and self.wheels:
            # This proves measured standstill across the break; it never extrapolates
            # a moving pose beyond the legacy integrator's 600 ms limit.
            before = next((r for r in reversed(self.wheels) if r[0]<=self.rebind_since),None)
            if before is None or self.rebind_since-before[0]>.15:
                area.break_epoch()
                self.rebind_since = None
                return
            span = [r for r in self.wheels if before[0]<=r[0]<=t]
            if (t-span[-1][0]>.15 or any(not ok or l!=0 or r!=0 for _,l,r,ok in span)
                    or any(not 0<b[0]-a[0]<=.30 for a,b in zip(span,span[1:]))
                    or self.rebind_attempt==packet.cap):
                return
            self.rebind_attempt=packet.cap
            if stationary_view(self.start_packet,packet,self.mount,self.planner.body.radius):
                area.epoch,area.anchor = (obs.camera_generation,obs.epoch),obs.pose
                for raw in frames:
                    # Once the same physical placement is confirmed, every measured contact
                    # seen during the interruption also invalidates its original start cells.
                    if raw.camera_generation==obs.camera_generation and self.rebind_since<raw.depth_exposure_s<=t:
                        if raw.prepared_layers is None:
                            continue
                        g,st,dy,_ = raw.prepared_layers
                        area.apply(replace(obs,grid=g,static=st,dynamic=dy),arm=False)
                self.log.emit("attue_stationary_start_rebound",cap=obs.cap,epoch=area.epoch,
                              original_exposure=area.stamp,first_cap=self.start_packet.cap)
                self.rebind_since = None
                return
        if expired:
            area.break_epoch()
            self.rebind_since = None

    def read(self, now):
        # Reads only completed publications. Projection and history transfer run
        # on the continuation producer, outside the tick and both write guards.
        result = self._continuations.latest() if self._continuations is not None else None
        adopted = None
        with self.lock:
            route, reason, floor = self.route, self.reason, self.feedback_floor
            wheel_fault = max(self._wheel_fault_source, key=self._wheel_fault_at.get, default=None)
            if (result is not None and result.error is None and result.revision == self._publication
                    and self._continuation is not None and self.wheel_agrees
                    and wheel_fault is None
                    and self._continuation.plan.epoch == self.epoch
                    and reason not in _CONTINUATION_BLOCKS):
                if result.route is not None and result.route.plan.valid_until > self.clock():
                    route, reason = result.route, None
                    if result is not self._logged_continuation:
                        self._logged_continuation = adopted = result
                        prior_cap = self._continuation.plan.cap
        if adopted is not None:
            plan = adopted.route.plan
            source = adopted.key[5]
            self.log.emit("attue_route_handoff",cap=plan.cap,person_cap=source[0] if source else None,
                prior_cap=prior_cap,map_exposure=plan.map_stamp,target_exposure=plan.target_stamp,
                owner=plan.target_id,epoch=plan.epoch,action=plan.action,reason=plan.reason,
                expires=plan.valid_until,distance_m=plan.distance_m,angle_rad=plan.angle_rad,
                production_started=adopted.started_at,production_finished=adopted.completed_at,
                consumed_at=self.clock())
        checked_at = max(now, self.clock())
        if route is not None and wheel_fault is None:
            if not self._route_frame_matches(route):
                return None,'frame_scope_mismatch'
            if hasattr(self.hub, "route_interlock"):
                hazard = self.hub.route_interlock(None,route.observation.camera_generation,route.plan)
            else:
                hazard = self.hub.interlock(checked_at)
                gen, owner = self.hub.authority()
                if gen != route.observation.camera_generation or owner != route.plan.target_id:
                    return None, hazard or "owner_or_camera_changed"
            if _route_evidence_floor(route.plan) < floor:
                return None, hazard or "wheel_history_gap"
            return (None,hazard) if hazard else (route,reason)
        reason = wheel_fault or reason
        if hasattr(self.hub,"loss_search") and self.hub.loss_search(None) is not None:
            return None,reason
        return None,self.hub.interlock(None if hasattr(self.hub,"route_interlock") else checked_at) or reason

    def localization_reset_at(self):
        with self.lock:
            return self._localization_reset_at

    def _wheel_route_fault(self, route):
        """Called under the navigation lock for admission and existing actions."""
        if self._wheel_fault_source:
            return max(self._wheel_fault_source, key=self._wheel_fault_at.get)
        latest = max(self._wheel_fault_at, key=self._wheel_fault_at.get, default=None)
        p = route.plan
        if getattr(p, "wheel_search_recovery", False):
            if (latest is None or self._wheel_recovered_at.get(latest, (None,))[0] != p.search_recovery_at
                    or self._wheel_fault_at[latest] != p.search_recovery_at or p.distance_m != 0
                    or p.search_anchor is None or p.exploration_token is not None):
                return latest or "wheel_history_gap"
        if latest is not None and _route_evidence_floor(p) < self._wheel_fault_at[latest]:
            return latest
        return None

    def execution_invalidation_at(self, reason, route=None):
        """Return a real episode-ending event, never a status polling time."""
        if reason == "measured_contact_alignment_unavailable" and self.frontend is not None:
            ready,_=self.frontend.peek_control()
            if ready is not None and ready.unresolved_contact:
                return ready.unresolved_contact_at
        with self.lock:
            if reason == "localization_restarting":
                return self._localization_reset_at
            route = route if route is not None else self._execution_candidate
            if reason in self._wheel_fault_at:
                event = self._wheel_fault_at[reason]
                if (self._execution_block == reason
                        or reason == "wheel_vision_disagreement" and not self.wheel_agrees
                        or route is None or _route_evidence_floor(route.plan) < event):
                    return event
        if reason == "exploration_superseded" and self.explorer is not None:
            return self.explorer.invalidated_at
        if reason == "alignment_centered":
            bearing=self.alignment_bearing(None)
            return bearing.exposure_s if bearing is not None else None
        # Hub callbacks never acquire the navigation lock; keep its own lock
        # outside ours when looking up an explicitly ended search episode.
        lookup = getattr(self.hub, "execution_invalidation_at", None)
        if callable(lookup) and (route is not None or reason in ("front_ir","side_ir","ir_unavailable","ir_stale")):
            return lookup(route.plan if route is not None else None, reason)
        return None

    def _continuation_recovery_floor(self, block):
        """Called under the navigation lock for a current-revision continuation."""
        if block == "localization_restarting" and self._localization_reset_epoch == self.epoch:
            event = self._localization_reset_at
        else:
            event = self._wheel_fault_at.get(block)
        visual = self.visual
        base = self._continuation
        if (event is None or visual is None or visual.pose is None or base is None
                or (visual.camera_generation, visual.epoch) != self.epoch
                or visual.depth_exposure_s < self.epoch_start):
            return None
        floor = max(event, self.epoch_start, self.feedback_floor)
        if min(base.plan.map_stamp, base.plan.target_stamp) < floor:
            return None
        return floor

    def execution_read(self, now):
        return self.execution_read_for_write(now,now)

    def execution_read_for_write(self, now, required_until, *, trace=False):
        route, reason=self._ordinary_execution_read(now)
        selected,hazard=route,reason
        if self.visible_alignment and reason in _ALIGNMENT_FALLBACKS:
            selected,hazard=self._visible_execution(route,reason,max(now,self.clock()),
                                                    required_until=required_until,trace=trace)
            if (type(hazard) is str and hazard in ALIGNMENT_PENDING and route is not None
                    and route.plan.distance_m and reason is None):
                # Only an unavailable alternative is soft. A hard interlock,
                # a measured sweep witness or the active alignment's own stale
                # exposure must still stop that motion.
                selected,hazard=route,None
        if trace and self.visual_trace:
            read_at=self.clock()
            if route is not None and route is not selected:
                self._trace_candidate_read(route,read_at,hazard or "superseded_in_arbitration")
            if selected is not None:
                self._trace_candidate_read(selected,read_at,hazard or "selected")
        if trace and route is not None and route.plan.action in ("search_left","search_right"):
            selected_action=selected.plan.action if selected is not None else None
            key=(route.plan.epoch,route.plan.cap,route.plan.search_anchor,selected_action,hazard)
            if key!=self._search_arbitration:
                self._search_arbitration=key
                self.log.emit("attue_search_arbitration",cap=route.plan.cap,action=route.plan.action,
                    selected_action=selected_action,selected_cap=selected.plan.cap if selected is not None else None,
                    hazard=hazard,search_anchor=route.plan.search_anchor,t=self.clock(),
                    source_expires_at=route.plan.valid_until,required_until=required_until)
        return selected,hazard

    def _trace_candidate_read(self, route, now, verdict):
        from .action_execution import candidate_key
        key=candidate_key(route),verdict
        if key!=self._last_candidate_read:
            self._last_candidate_read=key
            p=route.plan
            self.log.emit("attue_candidate_read",cap=p.cap,action=p.action,map_exposure=p.map_stamp,
                target_exposure=p.target_stamp,epoch=p.epoch,owner=p.target_id,t=now,verdict=verdict)

    def feedback_priority_snapshot(self, now, active_route):
        """Read committed handoffs and active interlocks without planner arbitration."""
        body = self.body_execution_read(now,active_route)
        if body is not None:
            candidate,hazard = body
        else:
            with self.lock:
                candidate = self._execution_candidate
            hazard = None
            if candidate is not None and not self._route_frame_matches(candidate):
                candidate = None
        return candidate,hazard or (self.active_route_interlock(active_route) if active_route is not None else None)

    def active_route_interlock(self, route):
        """Arbitrating a replacement cannot make the old loss/owner valid again."""
        if route.plan.action == ALIGN_ACTION:
            return None  # Dedicated current RGB/IR/geometry checks for alignment.
        from .live_body_follow import BODY_FOLLOW_FRAME, is_body_follow
        body = getattr(route.plan,"frame_id",None) == BODY_FOLLOW_FRAME
        with self.lock:
            block=self._execution_block
            if block in _CONTINUATION_BLOCKS and not (body and block=="localization_restarting"):
                if not (body and block in _WHEEL_FAULTS and self.wheel_agrees and not self._wheel_fault_source):
                    return block
            if body:
                if not is_body_follow(route):
                    return 'frame_scope_mismatch'
            elif self.epoch is not None and route.plan.epoch!=self.epoch:
                return "localization_restarting"
            elif not self._route_frame_matches(route):
                return 'frame_scope_mismatch'
            wheel_fault=self._wheel_route_fault(route)
        if wheel_fault:
            return wheel_fault
        interlock=getattr(self.hub,"execution_interlock",None)
        if callable(interlock):
            hazard=interlock(None,route.observation.camera_generation,route.plan)
            if hazard:
                return hazard
        token=getattr(route.plan,"exploration_token",None)
        if token is not None and (self.explorer is None or not self.explorer.valid(token,self.clock())):
            return "exploration_superseded"
        return None

    def _ordinary_execution_read(self, now):
        """Offer a candidate; ordinary upstream waits do not revoke accepted work.

        Source freshness is an admission condition checked by the executor.
        Its accepted action has a separate measured progress/time budget.
        """
        result = self._continuations.latest() if self._continuations is not None else None
        adopted = None
        wheel_ready = None
        with self.lock:
            route, block = self._execution_candidate, self._execution_block
            floor, epoch, wheel_agrees = self.feedback_floor, self.epoch, self.wheel_agrees
            recovery_floor = self._continuation_recovery_floor(block) if block else None
            recovering = recovery_floor is not None
            if ((block is None or recovering) and result is not None and result.error is None
                    and result.revision == self._publication and self._continuation is not None
                    and wheel_agrees and self._continuation.plan.epoch == epoch):
                proposed = result.route
                if (proposed is not None and proposed.plan.reason not in _NON_DECISIONS
                        and proposed.plan.epoch == epoch and self._route_frame_matches(proposed)
                        and not self._wheel_route_fault(proposed)
                        and self._direction_source_floor(proposed.plan)>=self._direction_replan_after
                        and max(proposed.plan.map_stamp,proposed.plan.target_stamp) <= result.completed_at
                        < proposed.plan.valid_until and result.completed_at <= self.clock()
                        and (self.clock() < proposed.plan.valid_until
                             or (block not in _WHEEL_FAULTS and
                                 (route is None or self.clock() >= route.plan.valid_until)))
                        and (not recovering or (
                            proposed.plan.reason == "fresh_remaining_route"
                            and (proposed.observation.camera_generation, proposed.observation.epoch) == epoch
                            and min(proposed.plan.map_stamp, proposed.plan.target_stamp) >= recovery_floor
                        ))):
                    route = self._commit_route(proposed,result.completed_at)
                    if recovering:
                        if block in _WHEEL_FAULTS:
                            wheel_ready = self._wheel_transition(block, "route_ready",
                                cap=route.plan.cap,map_exposure=route.plan.map_stamp,
                                target_exposure=route.plan.target_stamp)
                        self._execution_candidate = route
                        self._execution_block = block = None
                    if result is not self._logged_continuation:
                        self._logged_continuation = adopted = result
                        prior_cap = self._continuation.plan.cap
            wheel_fault = (self._wheel_route_fault(route) if route is not None else
                           max(self._wheel_fault_source, key=self._wheel_fault_at.get, default=None))
        if wheel_ready is not None:
            self.log.emit("attue_wheel_state", **wheel_ready)
        if adopted is not None:
            plan = adopted.route.plan
            source = adopted.key[5]
            self.log.emit("attue_route_handoff",cap=plan.cap,person_cap=source[0] if source else None,
                prior_cap=prior_cap,map_exposure=plan.map_stamp,target_exposure=plan.target_stamp,
                owner=plan.target_id,epoch=plan.epoch,action=plan.action,reason=plan.reason,
                expires=plan.valid_until,distance_m=plan.distance_m,angle_rad=plan.angle_rad,
                production_started=adopted.started_at,production_finished=adopted.completed_at,
                consumed_at=self.clock())
        if block:
            return None,block
        if not wheel_agrees:
            return None,"wheel_vision_disagreement"
        if wheel_fault:
            return None, wheel_fault
        if route is None:
            return None,None
        if epoch is not None and route.plan.epoch != epoch:
            return None,"localization_restarting"
        if not self._route_frame_matches(route):
            return None,'frame_scope_mismatch'
        if _route_evidence_floor(route.plan) < floor:
            return None,"wheel_history_gap"
        if route.plan.reason == "fresh_route_after_following_distance":
            hazard = self.hub.route_interlock(None,route.observation.camera_generation,route.plan)
        elif hasattr(self.hub,"execution_interlock"):
            hazard = self.hub.execution_interlock(None,route.observation.camera_generation,route.plan)
        else:
            hazard = self.hub.interlock(max(now,self.clock()))
        token = getattr(route.plan, "exploration_token", None)
        if not hazard and token is not None and (
                self.explorer is None or not self.explorer.valid(token, self.clock())):
            hazard = "exploration_superseded"
        return route,hazard

    def alignment_bearing(self, now):
        return self.hub.visible_bearing() if self.visible_alignment else None

    def alignment_bearing_interlock(self, now, bearing):
        return self.hub.bearing_interlock(None,bearing)

    def _observations_ready(self):
        # Publications run on existing observation workers, never the writer.
        if self._follow_shadow is not None:
            self._follow_shadow.notify()
        if self._body_ready is not None:
            self._body_ready.set()
            return  # The sensor workers are ready to accept the next source.
        self._publish_alignment()
        self._queue_continuation()

    def _body_follow_loop(self):
        last_failure = -math.inf
        while not self.quit.is_set():
            self._body_ready.wait()
            self._body_ready.clear()
            if self.quit.is_set():
                break
            try:
                self._produce_body_follow()
            except Exception as exc:
                with self.lock:
                    self._body_candidate = None
                    self._body_depth_proposal = None
                now = self.clock()
                if now-last_failure>=1.:
                    self.log.emit("attue_body_follow_failure",error=repr(exc))
                    last_failure = now
                # Retry on the next source notification. The writer and the
                # normal navigation worker continue on independent schedules.

    def _produce_body_follow(self):
        from .live_body_follow import build_body_follow
        from .live_body_search import build_body_search
        ready,people = self.frontend.peek_control()
        authority,hazard = self.hub.follow_shadow_permission(None)
        gen,owner = authority
        search = person = None
        if hazard or owner is None:
            get_loss = getattr(self.hub, "loss_search", None)
            if self.explorer is None and callable(get_loss):
                search = get_loss(None)
            if (search is None or not search.observed or search.direction not in (-1, 0, 1)
                    or search.generation != gen):
                return self._trace_body_wait(hazard or "waiting_for_bound_target",ready)
        if ready is None or ready.packet.camera_generation!=gen:
            return self._trace_body_wait("waiting_for_current_depth",ready)
        now = self.clock()
        if search is None:
            person = max((p for p in people if (p.camera_generation,p.identity)==authority
                          and p.status=="valid" and p.xy is not None and p.authority_s is None
                          and p.exposure_s<=p.published_s<=now
                          and 0<=now-p.exposure_s<self._body_planner.target_age),
                         key=lambda p:(p.exposure_s,p.cap,p.published_s),default=None)
            if person is None:
                return self._trace_body_wait("waiting_for_fresh_target_range",ready)
            if self.hub.follow_shadow_permission(person)!=(authority,None):
                return self._trace_body_wait("target_not_admissible",ready,person)
            source = (authority, person.cap, person.published_s)
            sighting = support = person.exposure_s
        else:
            source = (search.identity, search.anchor, search.direction, search.loss_cap, search.loss_s)
            sighting, support = search.anchor_s, search.loss_s
        now = self.clock()
        stamp = ready.packet.depth_exposure_s
        preview = search is None and now-stamp>=self._body_planner.map_age
        map_window = self._body_planner.target_age if preview else self._body_planner.map_age
        if not 0<=now-stamp<map_window:
            return self._trace_body_wait("current_depth_stale",ready,person)
        with self.lock:
            cutoff=max(self.feedback_floor,self._direction_replan_after,
                       max(self._wheel_fault_at.values(),default=-math.inf))
            terminal=self._execution_block in ("navigation_closing","navigation_failure","localization_failure")
            if (terminal or not self.wheel_agrees or min(stamp,sighting)<cutoff
                    or search is not None and self._wheel_fault_source):
                return
            wheels=tuple(self.control_wheels)
            if not wheels:
                return
            support_until=max(stamp,support)
            bracket=next((w[0] for w in wheels if w[0]>=support_until),None)
            key=(source,ready.packet.cap,stamp,bracket,cutoff)
            if key==self._body_input:
                return
            self._body_input=key
        if search is None:
            route,reason=build_body_follow(self._body_planner,ready,person,wheels,self.current.model,now,
                                           preview=preview)
        else:
            episode = (gen, search.identity, search.anchor)
            scan = search
            if search.direction == 0 and self._body_search_side and self._body_search_side[0] == episode:
                scan = replace(search, direction=self._body_search_side[1])
            route,reason=build_body_search(self._body_planner,ready,scan,wheels,self.current.model,now)
        if route is None:
            return self._trace_body_wait(reason,ready,person)
        if search is None and self.hub.follow_shadow_permission(person)!=(authority,None):
            return
        if search is not None and self.hub.route_interlock(None, gen, route.plan):
            return
        complete=self.clock()
        plan=route.plan
        if not max(plan.map_stamp,plan.target_stamp,support)<=complete<plan.valid_until:
            return self._trace_body_wait("source_expired_before_handoff",ready,person)
        # A newly covered sweep proves a post-gap local restart without an odom anchor.
        # Old wheel data and historical obstacles remain fenced by their own source events.
        with self.lock:
            recover=self._wheel_fault_source.get("wheel_history_gap") is not None
        if recover and search is None and not preview and wheels[-1][0]>=cutoff:
            self._recover_wheels("wheel_history_gap",stamp,cap=plan.cap,sampled_at=wheels[-1][0])
        with self.lock:
            if (self.quit.is_set() or not self.wheel_agrees or self._wheel_route_fault(route)
                    or min(plan.map_stamp,plan.target_stamp)<max(self.feedback_floor,self._direction_replan_after)):
                return
            from .action_execution import source_not_older
            if self._body_candidate is not None and not source_not_older(route,self._body_candidate):
                return
            if preview:
                if self._body_depth_proposal is not None and not source_not_older(route,self._body_depth_proposal):
                    return
                self._body_depth_proposal=self._commit_route(route,complete)
            else:
                self._body_candidate=self._commit_route(route,complete)
                self._body_depth_proposal=None
                if search is not None and search.direction == 0:
                    self._body_search_side = episode, (1 if plan.angle_rad > 0 else -1)
        self._body_wait = None
        self.log.emit("attue_body_follow_preview" if preview else "attue_body_follow_plan",
                      cap=plan.cap,person_cap=route.observation.target_cap,
                      loss_cap=search.loss_cap if search is not None else None,owner=plan.target_id,
                      map_exposure=plan.map_stamp,target_exposure=plan.target_stamp,action=plan.action,
                      distance_m=plan.distance_m,angle_rad=plan.angle_rad,plan_started=now,
                      plan_ready=complete,expires=plan.valid_until)

    def _trace_body_wait(self, reason, ready, person=None):
        now = self.clock()
        last = self._body_wait
        if last is not None and (now-last[1]<.2 or last[0]==reason and now-last[1]<1.):
            return
        self._body_wait = reason,now
        packet = ready.packet if ready is not None else None
        self.log.emit("attue_body_follow_wait",reason=reason,cap=getattr(packet,"cap",None),
                      person_cap=getattr(person,"cap",None),
                      depth_exposure=getattr(packet,"depth_exposure_s",None),
                      target_exposure=getattr(person,"exposure_s",None),t=now)

    def _new_depth_for_proposal(self, route, ready, now):
        if ready is None or not ready.has_observations or ready.contact_waiting:
            return False
        packet = ready.packet
        return (packet.camera_generation == route.observation.camera_generation
                and route.plan.map_stamp < packet.depth_exposure_s <= now
                and now-packet.depth_exposure_s < self._body_planner.map_age
                and ready.origin == route.observation.origin and ready.resolution == route.observation.resolution
                and (not ready.unresolved_contact or ready.unresolved_contact_at <= route.plan.map_stamp))

    def body_execution_read(self, now, active_route):
        """Prefer an admitted-ready body route independently of odometry and exploration."""
        if getattr(self,"_body_planner",None) is None:
            return None
        from .live_body_follow import BODY_FOLLOW_FRAME, is_body_follow
        active = active_route is not None and getattr(active_route.plan,"frame_id",None)==BODY_FOLLOW_FRAME
        with self.lock:
            candidate=self._body_candidate
            preview=self._body_depth_proposal
        if preview is not None and now<preview.plan.valid_until:
            ready,_=self.frontend.peek_control()
            if (self._new_depth_for_proposal(preview,ready,now)
                    and self.active_route_interlock(preview) is None
                    and self.hub.route_interlock(None,preview.observation.camera_generation,preview.plan) is None):
                candidate=preview
        if active_route is not None and not active:
            # Switch between following and scanning even if the prior command
            # used odometry. Require chronological evidence across the frames.
            old_loss = getattr(active_route.plan,"search_anchor",None)
            if (candidate is None or (candidate.plan.search_anchor is None)==(old_loss is None)
                    or getattr(active_route.plan,"exploration_token",None) is not None
                    or candidate.plan.target_id != active_route.plan.target_id
                    or candidate.observation.camera_generation != active_route.observation.camera_generation
                    or candidate.plan.map_stamp < active_route.plan.map_stamp
                    or ((candidate.plan.authority_stamp or candidate.plan.target_stamp) <
                        (active_route.plan.authority_stamp or active_route.plan.target_stamp))):
                return None
        if candidate is not None and now>=candidate.plan.valid_until:
            # A timely publication may cross a writer slot boundary. Use
            # current depth to recheck its bounded path, without re-dating it.
            ready,_=self.frontend.peek_control()
            if (not candidate.plan.distance_m or ready is None or not ready.has_observations
                    or ready.packet.camera_generation!=candidate.observation.camera_generation
                    or not candidate.plan.map_stamp<ready.packet.depth_exposure_s<=now
                    or now-ready.packet.depth_exposure_s>=self._body_planner.map_age):
                candidate=None
        if candidate is not None and is_body_follow(candidate):
            hazard=self.active_route_interlock(candidate)
            # New maneuvers need current owner and range. An accepted finite
            # body segment keeps its own independent authority and geometry.
            if not hazard and not self.hub.route_interlock(None,candidate.observation.camera_generation,candidate.plan):
                return candidate,None
        return (None,self.active_route_interlock(active_route)) if active else None

    def _follow_shadow_inputs(self):
        ready,people=self.frontend.peek_control()
        with self.lock:
            # Pose/route absence is precisely what this observer compares.
            # Feedback/authority loss or terminal navigation remains a veto.
            bad=max(self._wheel_fault_source,key=self._wheel_fault_at.get,default=None)
            block=self._execution_block
            if self.quit.is_set() or block in ("navigation_closing","navigation_failure","localization_failure"):
                bad=block or "navigation_closing"
            elif not self.wheel_agrees:
                bad=bad or "wheel_vision_disagreement"
            floor=max(self.feedback_floor,max(self._wheel_fault_at.values(),default=-math.inf))
            return ready,people,tuple(self.control_wheels),floor,bad

    def _publish_alignment(self):
        if (not self.visible_alignment or self.frontend is None or self.current is None
                or self.quit.is_set() or not self._alignment_lock.acquire(blocking=False)):
            return
        try:
            now=self.clock()
            bearing=self.alignment_bearing(now)
            if bearing is None:
                return
            now=self.clock()
            ready,_=self.frontend.peek_control()
            if ready is None:
                return
            with self.lock:
                wheels=tuple(self.control_wheels)
                previous=self._alignment
            source=(bearing.camera_generation,bearing.cap,bearing.exposure_s,ready.packet.depth_exposure_s)
            if previous is not None and previous[0]==source and previous[1] is not None:
                return
            key=source+(wheels[-1][0] if wheels else None,)
            if key==self._alignment_attempt:
                return
            self._alignment_attempt=key
            publication, reason=build_alignment(ready,bearing,wheels,self.current.model,now)
            with self.lock:
                self._alignment=(source,publication,reason)
            if publication is not None:
                plan=publication.route.plan
                self.log.emit("attue_alignment_source",cap=plan.cap,person_cap=bearing.cap,
                    owner=bearing.identity,rgb_exposure=bearing.exposure_s,
                    depth_exposure=plan.map_stamp,error_ratio=bearing.error_ratio,
                    published_at=now,expires=plan.valid_until,angle_rad=plan.angle_rad)
            elif self.visual_trace:
                self.log.emit("attue_alignment_rejection",cap=ready.packet.cap,person_cap=bearing.cap,
                    depth_exposure=ready.packet.depth_exposure_s,rgb_exposure=bearing.exposure_s,
                    camera_generation=bearing.camera_generation,reason=reason,stage="geometry_publication",
                    contact_event_at=ready.unresolved_contact_at,odometry_epoch=self.epoch,t=now,
                    witness=getattr(reason,'witness',None))
        finally:
            self._alignment_lock.release()

    def _alignment_health(self, now, ready, bearing, wheel_rows):
        if ready is None or not ready.has_observations:
            return "no_current_depth_evidence"
        if ready.packet.camera_generation != bearing.camera_generation:
            return "owner_or_camera_changed"
        stamp=ready.packet.depth_exposure_s
        if not 0<=now-stamp<self.planner.map_age:
            return "alignment_depth_stale"
        cut=getattr(ready,"contact_reference_at",None)
        if ready.unresolved_contact and (cut is None or getattr(ready,"contact_waiting",True)
                                        or bearing.exposure_s<cut or stamp<cut):
            return "measured_contact_alignment_unavailable"
        with self.lock:
            if self._execution_block in ("navigation_closing","navigation_failure","localization_failure"):
                return self._execution_block
            fault=max(self._wheel_fault_source,key=self._wheel_fault_at.get,default=None)
            cutoff=max(self.feedback_floor,max(self._wheel_fault_at.values(),default=-math.inf))
        if fault or not self.wheel_agrees:
            return fault or "wheel_vision_disagreement"
        if (min(stamp,bearing.exposure_s)<cutoff or not wheel_rows or not wheel_rows[-1][3]
                or not 0<=now-wheel_rows[-1][0]<=.15):
            return "wheel_history_gap"
        return None

    def _visible_execution(self, normal, reason, now, *, required_until=None, trace=False):
        if self.frontend is None or self.current is None:
            return normal,reason
        bearing,bearing_fault=self.hub.visible_bearing_status()
        if bearing is None:
            if bearing_fault and not bearing_fault.startswith("alignment_bearing_"):
                return None,bearing_fault
            return normal,reason
        now=max(now,self.clock())
        plan=normal.plan if normal is not None else None
        if plan is not None and plan.exploration_token is not None:
            return normal,reason
        search=plan is not None and plan.action in ("search_left","search_right")
        fallback=plan is None or search or (plan.action=="hold" and plan.reason=="following_distance")
        direct_turn=plan is not None and plan.direct_target_turn and plan.target_id==bearing.identity
        facing=direct_turn and plan.action in ("pivot_left","pivot_right") and not plan.distance_m
        ready, people=self.frontend.peek_control()
        with self.lock:
            cached=self._alignment
            wheels=tuple(self.control_wheels)
        fault=self._alignment_health(now,ready,bearing,wheels)
        usable=None if cached is None else cached[1]
        cut=getattr(ready,"contact_reference_at",None)
        if (usable is not None and (ready is None or usable.route.plan.target_id!=bearing.identity
                or usable.route.observation.camera_generation!=bearing.camera_generation
                or now>=usable.route.plan.valid_until
                or cut is not None and getattr(usable.route.observation,"contact_reference_at",None)!=cut
                or usable.route.plan.map_stamp>ready.packet.depth_exposure_s)):
            usable=None
        if facing and usable is not None and not usable.clear_straight:
            return normal,reason
        if not fallback and not facing:
            # Recent same-person range only determines whether to withdraw a
            # near approach. It never generates new forward/reverse authority.
            if (not direct_turn or plan.distance_m<=0 or bearing.exposure_s<=plan.target_stamp
                    or (abs(bearing.error_ratio)>MOVING_CENTER and plan.angle_rad*bearing.error_ratio<0)):
                return normal,reason
            person=max((p for p in people if p.identity==bearing.identity
                        and p.camera_generation==bearing.camera_generation and p.xy is not None
                        and p.published_s<=now and 0<=now-p.exposure_s<.60),
                       key=lambda p:p.exposure_s,default=None)
            cx,cy=self.planner.camera_xy
            if person is None or math.hypot(person.xy[0]-cx,person.xy[1]-cy)>self.planner.follow_distance+.22:
                return normal,reason
            if abs(bearing.error_ratio)<=MOVING_CENTER:
                return None,"alignment_centered"
        if abs(bearing.error_ratio)<=ALIGN_CENTER:
            return None,"alignment_centered"
        if (not fault and usable is not None and required_until is not None
                and now<usable.route.plan.valid_until<=required_until):
            # A late alignment hint is not a new hazard. The ordinary route's
            # real interlocks already passed; do not replace it with a pair
            # that cannot be written in its original source window.
            return normal,reason
        if fault or usable is None:
            if plan is not None and plan.action=="hold" and plan.reason=="following_distance":
                return normal,reason
            same_depth=(cached is not None and ready is not None
                        and cached[0][3]==ready.packet.depth_exposure_s)
            missing=fault or (cached[2] if same_depth else None) or "alignment_geometry_unavailable"
            if trace and self.visual_trace:
                cap=ready.packet.cap if ready is not None else None
                exposure=ready.packet.depth_exposure_s if ready is not None else None
                key=(bearing.camera_generation,bearing.cap,exposure,missing)
                if key!=self._alignment_rejection:
                    self._alignment_rejection=key
                    self.log.emit("attue_alignment_rejection",cap=cap,person_cap=bearing.cap,
                        depth_exposure=exposure,rgb_exposure=bearing.exposure_s,
                        camera_generation=bearing.camera_generation,reason=missing,stage="executor_read",
                        contact_event_at=ready.unresolved_contact_at if ready is not None else None,
                        odometry_epoch=self.epoch,t=now)
            return None,"alignment_depth_stale" if missing=="no_current_depth_evidence" else missing
        return usable.route,None

    def _queue_continuation(self):
        if (self.quit.is_set() or self._continuations is None or self.frontend is None
                or self.current is None or not self.wheel_agrees
                or not hasattr(self.frontend,"peek_ready")):
            return None
        with self.lock:
            base, revision, floor = self._continuation, self._publication, self.feedback_floor
            wheels = tuple(self.control_wheels) or tuple(self.wheels)
            reason = self.reason
            stopped_hold = self._stopped_following_hold
        if (base is None or base.plan.epoch != self.epoch or reason in _CONTINUATION_BLOCKS
                or min(base.plan.map_stamp,base.plan.target_stamp) < floor):
            return None
        held = following_distance_hold(base.plan)
        if held and base is not stopped_hold:
            return None
        packet, people = self.frontend.peek_ready()
        if (packet is None or packet.camera_generation != base.observation.camera_generation
                or packet.depth_exposure_s < base.plan.map_stamp):
            return None
        now = self.clock()
        if (not 0 <= now-packet.depth_exposure_s < self.planner.map_age
                or held and (packet.depth_exposure_s != base.plan.map_stamp or now >= base.plan.valid_until)):
            return None
        person = max((p for p in people
                      if p.camera_generation == packet.camera_generation and p.identity == base.plan.target_id
                      and p.xy is not None and p.published_s <= now
                      and p.exposure_s >= max(base.plan.target_stamp,floor)
                      and 0 <= now-p.exposure_s < self.planner.target_age),
                     key=lambda p:p.exposure_s,default=None)
        if (packet.depth_exposure_s == base.plan.map_stamp
                and (person is None or person.exposure_s <= base.plan.target_stamp)):
            return None
        if self.hub.route_interlock(None,packet.camera_generation,base.plan):
            return None
        from .continuation_worker import ContinuationJob, continuation_key
        key = continuation_key(revision,base,packet,person,wheels)
        job = ContinuationJob(key,revision,base,packet,person,wheels,self.current.model,
                              self.current.exposure_motion,self.planner.follow_distance,self.planner.camera_xy)
        with self.lock:
            if (revision != self._publication or base is not self._continuation
                    or base.plan.epoch != self.epoch or not self.wheel_agrees):
                return None
            self._continuations.submit(job)
        return key

    def validate_pair(self, route, now, pair, wheels, *, deceleration_rpm_s):
        if (self.frontend is None or self.current is None
                or not hasattr(self.frontend,"peek_control")):
            return None
        ready, people = self.frontend.peek_control()
        if ready is None:
            return None
        from .latest_raw import validate_latest
        checked_at = max(now,self.clock())
        reason = validate_latest(route,ready,wheels,self.current.model,self.current.motion_since,
                                 checked_at,pair,deceleration_rpm_s=deceleration_rpm_s)
        if reason:
            return reason
        person = self._qualified_route_person(route,people,checked_at)
        if person is None or not route.plan.distance_m:
            return None
        try:
            movement,_ = self.current.motion_since(wheels,person.exposure_s,checked_at,
                                                   self.current.model,max_interval_sec=.60)
        except ValueError:
            return "new_observation_requires_route"
        return self._target_motion_veto(route,person,movement)

    def validate_execution(self, route, now, pair, wheels, *, deceleration_rpm_s):
        """Apply new evidence to a finite action, without renewing or expiring it."""
        if route.plan.action == ALIGN_ACTION:
            bearing,fault=self.hub.visible_bearing_status()
            checked_at=max(now,self.clock())
            if fault or bearing is None:
                return fault or "alignment_bearing_unavailable"
            if (bearing.camera_generation!=route.observation.camera_generation
                    or bearing.identity!=route.plan.target_id
                    or bearing.exposure_s<route.plan.target_stamp):
                return "owner_or_camera_changed"
            ready,_=self.frontend.peek_control()
            fault=self._alignment_health(checked_at,ready,bearing,wheels)
            if fault:
                return fault
            cut=getattr(ready,"contact_reference_at",None)
            if cut is not None and getattr(route.observation,"contact_reference_at",None)!=cut:
                return "measured_contact_alignment_unavailable"
            from .latest_raw import validate_execution_view
            return validate_execution_view(route,ready,wheels,self.current.model,checked_at,pair,
                                            deceleration_rpm_s=deceleration_rpm_s,
                                            require_current_depth=True)
        with self.lock:
            fault = self._wheel_route_fault(route)
        if fault:
            return fault
        if (self.frontend is None or self.current is None
                or not hasattr(self.frontend,"peek_control")):
            return None
        ready, people = self.frontend.peek_control()
        checked_at = max(now,self.clock())
        from .live_body_follow import BODY_FOLLOW_FRAME
        from .latest_raw import validate_execution_view
        plan = route.plan
        body_turn = (getattr(plan, "frame_id", None) == BODY_FOLLOW_FRAME
                     and plan.action in ("pivot_left", "pivot_right", "search_left", "search_right"))
        preview = getattr(route.observation, "needs_new_depth", False)
        if preview and not self._new_depth_for_proposal(route, ready, checked_at):
            return "new_observation_requires_route"
        reason = validate_execution_view(route,ready,wheels,self.current.model,checked_at,pair,
                                          deceleration_rpm_s=deceleration_rpm_s,
                                          require_current_depth=body_turn or preview)
        if reason:
            return reason
        if body_turn and plan.direct_target_turn and plan.action in ("pivot_left", "pivot_right"):
            # Only a newer view of this same person can overrule a target-
            # directed pivot. A turn chosen to clear an obstacle has its own purpose.
            get_bearing = getattr(self.hub, "visible_bearing", None)
            bearing = get_bearing(checked_at) if get_bearing is not None else None
            if (bearing is not None and bearing.identity == plan.target_id
                    and bearing.camera_generation == route.observation.camera_generation
                    and bearing.exposure_s > plan.target_stamp):
                if abs(bearing.error_ratio) <= ALIGN_CENTER:
                    return "alignment_centered"
                if plan.angle_rad * bearing.error_ratio > 0:
                    return "target_direction_changed"
        person = self._qualified_route_person(route,people,checked_at)
        if person is None or not route.plan.distance_m:
            return None
        try:
            movement,_ = motion_from_feedback(wheels,person.exposure_s,checked_at,self.current.model)
        except ValueError:
            return "wheel_history_gap"
        return self._target_motion_veto(route,person,movement)

    def _qualified_route_person(self, route, people, now, *, include_route_sample=False):
        plan=route.plan
        return max((person for person in people
                    if person.camera_generation==route.observation.camera_generation
                    and person.identity==plan.target_id and person.xy is not None
                    and person.exposure_s<=person.published_s<=now
                    and 0<=now-person.exposure_s<self.planner.target_age
                    and (person.exposure_s>plan.target_stamp
                         or include_route_sample and person.exposure_s==plan.target_stamp)),
                   key=lambda person:person.exposure_s,default=None)

    def _target_from_camera(self, person, movement):
        x,y=apply_planar(inverse_planar(movement),person.xy)
        cx,cy = self.planner.camera_xy
        return x-cx,y-cy

    def _remaining_follow_distance(self, route, distance):
        direction=math.copysign(1.,route.plan.distance_m)
        boundary=self.planner.follow_distance+direction*.07
        return direction*(distance-boundary)

    def _target_motion_veto(self, route, person, movement):
        x,y=self._target_from_camera(person,movement)
        if self._remaining_follow_distance(route,math.hypot(x,y))<=0:
            return "following_distance"
        bearing=math.atan2(y,x)
        if abs(bearing)>math.radians(12) and route.plan.angle_rad*bearing<0:
            return "target_direction_changed"
        return None

    def follow_distance_evidence(self, route, now, wheels):
        """Fresh measured support for tightening a pair, never an authorization."""
        plan=route.plan
        peek=getattr(self.frontend,"peek_control",None)
        if (not plan.direct_target_translation or not plan.distance_m or plan.search_anchor is not None
                or plan.exploration_token is not None or peek is None or self.current is None):
            return None
        _,people=peek()
        person=self._qualified_route_person(route,people,now,include_route_sample=True)
        if person is None:
            return None
        try:
            movement,_=motion_from_feedback(wheels,person.exposure_s,now,self.current.model)
        except ValueError:
            return None
        distance=math.hypot(*self._target_from_camera(person,movement))
        remaining=self._remaining_follow_distance(route,distance)
        if not math.isfinite(distance):
            return None
        return FollowDistanceEvidence(person.cap,person.exposure_s,person.published_s,distance,
                                     max(0.,remaining),math.hypot(*self.planner.camera_xy))

    def _wheel_snapshot_for_exposures(self):
        """Join feedback already delivered during grid/pose work; do not read the bus."""
        with self.lock:
            floor=self.feedback_floor
            completed=tuple(self.control_wheels)
        rows=tuple(r for r in self.wheels if r[0]>=floor)
        last=rows[-1][0] if rows else -math.inf
        return rows+tuple(r for r in completed if r[0]>last and r[0]>=floor)

    def _target_pose(self, stamp, obs):
        if stamp < max(self.epoch_start,self.feedback_floor):
            return None
        pose = at_exposure(self.poses,stamp)
        if pose is None and self.current and self.wheel_agrees:
            pose = pose_at(stamp,obs.depth_exposure_s,obs.pose,self._wheel_snapshot_for_exposures(),
                           self.current.model,self.current.exposure_motion)
        return pose

    def _wheel_search_recovery_at(self, search, obs, now):
        """Allow a bounded turn with a fresh heartbeat after measured recovery."""
        with self.lock:
            latest = max(self._wheel_fault_at, key=self._wheel_fault_at.get, default=None)
            recovery = self._wheel_recovered_at.get(latest)
            if (recovery is None or not self.wheel_agrees or self._wheel_fault_source
                    or recovery[0] != self._wheel_fault_at[latest]):
                return None
            event, recovered = recovery
            floor = max(self.feedback_floor, self.epoch_start)
            epoch = self.epoch
            sample = self.control_wheels[-1] if self.control_wheels else (
                self.wheels[-1] if self.wheels else None)
        if (not search.observed or search.direction not in (-1,1) or search.generation != obs.camera_generation
                or epoch != (obs.camera_generation, obs.epoch)
                or not floor <= search.anchor_s < event <= search.loss_s
                or not 0 <= now-search.loss_s < self.planner.target_age
                or obs.depth_exposure_s < max(recovered, floor)
                or not 0 <= now-obs.depth_exposure_s < self.planner.map_age
                or sample is None or sample[3] is not True or sample[0] < recovered
                or not 0 <= now-sample[0] <= .15+1e-9):
            return None
        return event

    def _search_anchor_yaw(self, search, obs, *, wheel_recovery=False):
        if wheel_recovery:
            # Keep the original rotation budget and only compare measured
            # visual headings in this epoch. Never integrate through a wheel
            # disagreement to infer the old positive's direction change.
            poses = ((p.depth_exposure_s, p.pose) for p in self.visual_history
                     if (p.camera_generation, p.epoch) == self.epoch and p.pose is not None)
            pose = at_exposure(poses, search.anchor_s)
            return pose[2] if pose is not None else None
        pose = self._target_pose(search.anchor_s,obs)
        if pose is not None:
            return pose[2]
        # A freshly relocalized map gives a new origin. Only the bearing sign can
        # transfer, and only when both wheels prove continuous standstill across
        # the origin change. Never transport an old target coordinate or map.
        if (search.generation != obs.camera_generation or search.anchor_s < self.feedback_floor
                or not search.anchor_s < self.epoch_start <= obs.depth_exposure_s or not self.wheel_agrees):
            return None
        before = next((row for row in reversed(self.wheels) if row[0] <= search.anchor_s),None)
        if before is None or search.anchor_s-before[0] > .15:
            return None
        rows=[row for row in self.wheels if before[0]<=row[0]<=obs.depth_exposure_s]
        if (rows[-1][0] >= self.epoch_start
                and obs.depth_exposure_s-rows[-1][0] <= .15
                and all(valid and left==0 and right==0 for _,left,right,valid in rows)
                and all(0 < b[0]-a[0] <= .30 for a,b in zip(rows,rows[1:]))):
            return obs.pose[2]
        return None

    def _run(self):
        try:
            while not self.quit.is_set():
                self.step()
                # A fresh grid or metric target can be consumed immediately.
                # The bounded poll still services mapper completions and wheel feedback.
                wake = self.frontend.updated if self.frontend else self.quit
                wake.wait(.005)
        except Exception as exc:
            self.error = exc
            self._publish(None, "navigation_failure")
            self.log.emit("attue_navigation_failure", error=repr(exc))

    def _snapshot(self):
        return self.local_odometry.snapshot(self.visual)

    def _observation_tf(self,obs,packet):
        static=getattr(packet,'sensor_tf',None)
        if (static is None or obs.pose is None or obs.camera_generation!=packet.camera_generation
                or static.generation!=obs.camera_generation
                or (packet.cap,packet.depth_exposure_s)!=(obs.cap,obs.depth_exposure_s)):
            return None
        return static.at_odometry(self.local_odometry.session_id,(obs.camera_generation,obs.epoch),
                                 obs.cap,obs.depth_exposure_s,obs.pose)

    def _route_decision_due(self,now):
        return now-self._last_plan_started>=self.route_decision_period_s-1e-9

    def _check_wheel_vision(self):
        comparison = self._wheel_comparison
        if comparison is None:
            return
        wheels = self._wheel_snapshot_for_exposures()
        sample = wheels[-1] if wheels else None
        if self._wheel_comparison_sample == (comparison[1].cap, sample):
            return
        self._wheel_comparison_sample = comparison[1].cap, sample
        previous, observed = comparison
        prediction = pose_at(observed.depth_exposure_s,previous.depth_exposure_s,previous.pose,
                             wheels,self.current.model,self.current.exposure_motion)
        if prediction is None:
            return
        self._wheel_comparison = None
        translation = math.dist(prediction[:2],observed.pose[:2])
        yaw_error = math.remainder(prediction[2]-observed.pose[2],2*math.pi)
        corner_error = translation+self.planner.body.radius*abs(yaw_error)
        agrees = corner_error <= observed.resolution
        if agrees and self.wheel_agrees:
            return
        wheel_start = next((row[0] for row in reversed(wheels)
                            if row[0] <= previous.depth_exposure_s),None)
        wheel_end = next((row[0] for row in reversed(wheels)
                          if row[0] <= observed.depth_exposure_s),None)
        right_bracket = next((row[0] for row in wheels
                              if row[0] > observed.depth_exposure_s),None)
        evidence = dict(cap=observed.cap,previous_cap=previous.cap,
            exposure=observed.depth_exposure_s,previous_exposure=previous.depth_exposure_s,
            inliers=observed.inliers,previous_inliers=previous.inliers,
            translation_error_m=translation,yaw_error_rad=yaw_error,body_error_m=corner_error,
            threshold_m=observed.resolution,wheel_sampled_at=sample[0] if sample else None,
            wheel_before_start=wheel_start,wheel_before_end=wheel_end,wheel_after_end=right_bracket)
        if not agrees:
            self._record_wheel_fault("wheel_vision_disagreement", "same_epoch_visual_comparison",
                                     **evidence)
        elif self._recover_wheels("wheel_vision_disagreement", observed.depth_exposure_s, **evidence):
            self.last_decision = None

    def _check_wheel_gap_recovery(self, obs):
        with self.lock:
            if "wheel_history_gap" not in self._wheel_fault_source:
                return True
            sample = self.control_wheels[-1] if self.control_wheels else (
                self.wheels[-1] if self.wheels else None)
            now = self.clock()
        if sample is None or sample[3] is not True or not 0 <= now-sample[0] <= .15+1e-9:
            self._report_wheel_wait("latest_feedback")
            return False
        if not self._recover_wheels("wheel_history_gap", obs.depth_exposure_s,
                                    cap=obs.cap,sampled_at=sample[0]):
            self._report_wheel_wait("post_fault_depth")
            return False
        self.last_decision = None
        return True

    def _ensure_mapper(self):
        if self.mapper is not None:
            return self.mapper
        with self._mapper_init_lock:
            return self._create_mapper()

    def _create_mapper(self):
        if self.mapper is not None:
            return self.mapper
        rotation = None
        if not self.require_scoped_tf and self.hub.imu_calibration:
            try:
                rotation = gyro_to_color(dict(imu_to_color=self.hub.imu_calibration,
                    rgbd_calibration=self.hub.binding, imu_units={"gyro":"rad/s"}))
            except (TypeError,KeyError,ValueError) as exc:
                self.log.emit("attue_gyro_calibration", error=str(exc))
        self.mapper = MappingWorker(self.mount, gyro_to_color=rotation,
            clock=self.clock,
            on_ready=self.frontend.updated.set if self.frontend else None,
            trace=self.log.emit if self.visual_trace else None,
            bridge_pending=bool(self.frontend and getattr(self.frontend,"raw_fanout",False) is True),
            visual_only=bool(self.frontend and getattr(self.frontend,"raw_fanout",False) is True)).start()
        self.log.emit("attue_mapping_started",gyro_checked=rotation is not None,
            gyro_scope="per_packet_tf" if self.require_scoped_tf else "startup_calibration",
            visual_only=getattr(self.mapper.mapper,"visual_only",False),
            depth_raster="native_v1" if raster_native.kernel is not None else "numpy")
        return self.mapper

    def _submit_raw_visual(self, packet):
        # Called only by the lightweight sensor ingest. submit does constant
        # mailbox work under its own short lock; estimation runs in the mapper.
        return self._ensure_mapper().submit(packet)

    def _trace_plan_wait(self, reason, now, observation=None, **evidence):
        """Record upstream vetoes not represented by attue_plan, at most 5 Hz."""
        if self._plan_wait_at is not None and now-self._plan_wait_at<.20:
            self._plan_wait_repeats+=1
            return
        self.log.emit("attue_plan_wait",reason=reason,decision_at=now,
            cap=getattr(observation,"cap",None),epoch=self.epoch,
            depth_exposure=getattr(observation,"depth_exposure_s",None),
            last_wheel_sample=self.wheel_stamp,suppressed=self._plan_wait_repeats,**evidence)
        self._plan_wait_at=now
        self._plan_wait_repeats=0

    def _select_metric(self, generation, owner, obs, now, recovery_floor):
        counts=dict(identity_mismatch=0,missing_xy=0,not_yet_published=0,
                    before_recovery_or_stale=0,exposure_pose_unavailable=0)
        depth_status={}
        for p in sorted(self.people.values(), key=lambda p:p.exposure_s, reverse=True):
            if p.camera_generation!=generation or p.identity!=owner:
                counts["identity_mismatch"]+=1
            elif p.xy is None:
                counts["missing_xy"]+=1
                status=getattr(p,"status",None) or "unknown"
                depth_status[status]=depth_status.get(status,0)+1
            elif p.published_s>now:
                counts["not_yet_published"]+=1
            elif recovery_floor != -math.inf and (p.exposure_s < recovery_floor
                    or not 0 <= now-p.exposure_s < self.planner.target_age):
                counts["before_recovery_or_stale"]+=1
            else:
                pose=self._target_pose(p.exposure_s,obs)
                if pose is None:
                    counts["exposure_pose_unavailable"]+=1
                    continue
                return (p,apply_planar(pose,p.xy)),counts
        return None,dict(counts,missing_xy_by_status=depth_status)

    def step(self):
        self._publish_alignment()
        if self._body_ready is not None:
            self._queue_continuation()
        step_started = self.clock()
        step_cpu_started = time.thread_time()
        if self.explorer is not None:
            self.explorer.operator(self.hub.gesture_paused())
        batch = self.frontend.poll() if self.frontend else self.hub.poll()
        raw = (self.frontend.take_visual() if self.frontend
               and getattr(self.frontend,"raw_fanout",False) is True
               and getattr(self.frontend,"direct_visual",False) is not True else None)
        if raw is not None:
            # The sole light ingest owns take_frame. VIO receives this original
            # pair without waiting for raster/contact-history computation.
            self._ensure_mapper()
            if self.mapper.submit(raw) is not False:
                self.last_visual_submission=(raw.camera_generation,raw.depth_exposure_s)
                self.frames[(raw.camera_generation,raw.cap)]=raw
                while len(self.frames)>40:self.frames.popitem(last=False)
        for row in batch.wheels:
            self.wheels.append((row["timestamp"],row["left_rpm"],row["right_rpm"],row["accepted"]))
            if (not row["accepted"] or row["left_rpm"]!=0 or row["right_rpm"]!=0 or
                    self.wheel_stamp is not None and not 0<row["timestamp"]-self.wheel_stamp<=.30):
                self.left_start.set()
            self.wheel_stamp = row["timestamp"]
        if self.feedback_floor != -math.inf:
            while self.wheels and self.wheels[0][0] < self.feedback_floor:
                self.wheels.popleft()
        # An RGB-D frame with missing detector evidence still supplies current
        # contacts, but cannot estimate background motion. Skip just that visual
        # update; the mapper enforces its normal gap at the next usable frame.
        visual_cap = None
        if self.frontend and batch.frames:
            generation = batch.frames[-1].camera_generation
            visual_cap = next(((p.camera_generation, p.cap) for p in reversed(batch.frames)
                               if p.camera_generation == generation and p.person_boxes is not None), None)
        for packet in batch.frames:
            self._ensure_mapper()
            try:
                if self.current and packet.prepared_layers is None:
                    _validate_clock(packet)
                    packet = replace(packet,prepared_layers=prepare_current(packet,self.mount))
                # The visual anchor is independent of the control depth. Give the slow
                # mapper only the newest packet, at up to 10 Hz; keep every prepared
                # intermediate raw grid for observed-contact checks on the fast path.
                if self.frontend:
                    last = self.last_visual_submission
                    send_visual = (packet.camera_generation,packet.cap) == visual_cap and (last is None or
                            last[0]!=packet.camera_generation or packet.depth_exposure_s-last[1]>=.095)
                    if getattr(self.frontend,"raw_fanout",False) is True:
                        send_visual=False
                else:
                    send_visual = True
                if send_visual:
                    accepted = self.mapper.submit(packet)
                    if accepted is False:
                        continue
                    if self.frontend:
                        self.last_visual_submission = (packet.camera_generation, packet.depth_exposure_s)
            except ExposureClockError as exc:
                self.log.emit("attue_exposure_clock",decision="discarded_at_mapping",
                              capture_id=packet.cap,camera_generation=packet.camera_generation,
                              color_device_us=packet.color_device_us,depth_device_us=packet.depth_device_us,
                              raw_color_s=packet.color_exposure_s,raw_depth_s=packet.depth_exposure_s,error=str(exc))
                continue
            if self.current:
                self.current.remember(packet,packet.prepared_layers[0])
            self.frames[(packet.camera_generation,packet.cap)] = packet
            while len(self.frames)>40:
                self.frames.popitem(last=False)
        for person in batch.people:
            self.people[(person.camera_generation,person.cap)] = person
        now = self.clock()
        self.people = {key:p for key,p in self.people.items() if 0<=now-p.exposure_s<=.45}
        if self.mapper is None:
            self._trace_plan_wait("waiting_for_mapper",now)
            return
        publication=getattr(type(self.mapper),"publication",None)
        source_packet,history=None,()
        if callable(publication):
            source_packet,obs,history=self.mapper.publication()
            if source_packet is not None:
                packet_key=(source_packet.camera_generation,source_packet.cap)
                if packet_key not in self.frames:
                    self.frames[packet_key]=source_packet
                while len(self.frames)>40:self.frames.popitem(last=False)
        else:
            obs = self.mapper.latest()
        if obs is None:
            self._trace_plan_wait("waiting_for_visual_result",now)
            if self.mapper.error:
                self._publish(None, "localization_failure")
                self.left_start.set()
                self.start_area.break_epoch()
                self.poses.clear()
                self.visual_history.clear()
                self.observation = self.visual = self.view_key = None
            return
        if obs is not self.visual:
            previous_visual = self.visual
            self.visual = obs
            epoch = (obs.camera_generation,obs.epoch)
            if self.epoch != epoch or obs.pose is None:
                self._pause_start_area(obs)
                self.poses.clear()
                self.visual_history.clear()
                self.last_decision = self.view_key = self.observation = None
                self.epoch_start = obs.depth_exposure_s
                self._wheel_comparison = self._wheel_comparison_sample = None
                self.epoch = epoch
                self._publish(None, "localization_restarting")
                if self.require_scoped_tf:
                    self.log.emit('attue_tf_epoch',session_id=self.local_odometry.session_id,
                        epoch=epoch,frame_id=odom_frame_id(epoch),source_cap=obs.cap,
                        exposure_s=obs.depth_exposure_s,previous_epoch_link=None)
            local_frame = self._snapshot()
            if local_frame is not None and self._session_first_pose_epoch is None:
                self._session_first_pose_epoch = epoch
            pose_role = (None if local_frame is None else "session_relative"
                         if epoch == self._session_first_pose_epoch else "independent_unaligned")
            self.log.emit("attue_map",cap=obs.cap,epoch=epoch,quality=obs.quality,reason=obs.reason,
                          exposure=obs.depth_exposure_s,published=obs.published_at,pose=obs.pose,inliers=obs.inliers,
                          color_exposure=obs.color_exposure_s,run_id=self.run_dir.name,
                          imu_check_applied=getattr(obs,'imu_check_applied',False),
                          odometry_session_id=self.local_odometry.session_id,
                          odometry_frame_id=local_frame.frame_id if local_frame is not None else None,
                          odometry_scope=local_frame.scope if local_frame is not None else None,
                          odometry_pose_role=pose_role,odometry_continuity_verified=False,
                          submitted=getattr(obs,"mapping_submitted_at",None),started=getattr(obs,"mapping_started_at",None),
                          capture_source=getattr(source_packet,"capture_source_s",None),
                          hub_ready=getattr(source_packet,"hub_ready_s",None),
                          visual_deadline=getattr(source_packet,"visual_deadline_s",None))
            self.log.emit("attue_mapping_phases",cap=obs.cap,
                          phases=getattr(obs,"processing_timings",()),
                          queue=vars(self.mapper.statistics()) if hasattr(self.mapper,"statistics") else None,
                          frontend=(vars(self.frontend.statistics()) if self.frontend is not None
                              and callable(getattr(type(self.frontend),"statistics",None)) else None))
            packet = self.frames.get((obs.camera_generation,obs.cap))
            if source_packet is not None:
                packet=source_packet
            if (self.pointcloud is not None and local_frame is not None and packet is not None
                    and (not self.require_scoped_tf or self._observation_tf(obs,packet) is not None)
                    and (packet.camera_generation, packet.cap, packet.depth_exposure_s)
                        == (obs.camera_generation, obs.cap, obs.depth_exposure_s)):
                self.pointcloud.submit(packet, pose=obs.pose, epoch=epoch, wheels=tuple(self.wheels))
            if self.recorder and packet is not None and obs.source != "registered_rgbd_pnp_visual_only":
                self.recorder.submit(packet,obs)
            if obs.pose is not None:
                if (self.current and self.poses and previous_visual is not None
                        and previous_visual.depth_exposure_s < obs.depth_exposure_s):
                    self._wheel_comparison = previous_visual, obs
                self.poses.append((obs.depth_exposure_s,obs.pose))
                for item in history or (obs,):
                    if ((item.camera_generation,item.epoch)==epoch and item.pose is not None
                            and (not self.visual_history
                                 or item.depth_exposure_s>self.visual_history[-1].depth_exposure_s)):
                        self.visual_history.append(item)
        if obs.pose is None:
            self._trace_plan_wait("localization_restarting",now,obs,visual_reason=obs.reason)
            return
        self._check_wheel_vision()
        if not self.wheel_agrees:
            self._trace_plan_wait("wheel_vision_disagreement",now,obs)
            self._report_wheel_wait("same_epoch_visual_comparison")
            return
        anchor = obs
        recovery_floor = self._wheel_recovery_floor()
        if self.current and self.frames:
            prepared=[p for p in self.frames.values() if p.prepared_layers is not None
                      and p.camera_generation==obs.camera_generation]
            if not prepared:
                self._trace_plan_wait("waiting_for_current_depth",now,obs)
                self._publish(None,"waiting_for_current_depth")
                self._report_wheel_wait("current_depth")
                return
            packet=max(prepared,key=lambda p:p.depth_exposure_s)
            if obs.source == "registered_rgbd_pnp_visual_only":
                anchor=next((p for p in reversed(self.visual_history)
                    if (p.camera_generation,p.epoch)==self.epoch and p.pose is not None
                    and p.depth_exposure_s<=packet.depth_exposure_s),None)
                if anchor is None:
                    self._trace_plan_wait("waiting_for_visual_anchor",now,packet)
                    self._publish(None,"waiting_for_visual_anchor")
                    self._report_wheel_wait("visual_anchor")
                    return
            key = (self.epoch,anchor.cap,packet.camera_generation,packet.cap,self.feedback_floor)
            if packet.camera_generation!=obs.camera_generation or anchor.depth_exposure_s<self.feedback_floor:
                self._trace_plan_wait("waiting_for_visual_anchor",now,packet,visual_cap=anchor.cap)
                self._publish(None,"waiting_for_visual_anchor")
                self._report_wheel_wait("visual_anchor")
                return
            if packet.depth_exposure_s < recovery_floor:
                self._trace_plan_wait("waiting_for_post_fault_depth",now,packet)
                self._report_wheel_wait("post_fault_depth")
                return
            if key != self.view_key and (packet.cap>anchor.cap or anchor.source=="registered_rgbd_pnp_visual_only"):
                view_started = self.clock()
                view_cpu_started = time.thread_time()
                fresh = self.current.observe(packet,anchor,self._wheel_snapshot_for_exposures(),
                                             layers=packet.prepared_layers)
                if fresh is not None:
                    self.view_key = key
                    obs = fresh
                    self.log.emit("attue_control_view",cap=obs.cap,visual_anchor_cap=anchor.cap,
                                  visual_anchor_exposure=anchor.depth_exposure_s,
                                  latest_visual_cap=self.visual.cap,
                                  latest_visual_exposure=self.visual.depth_exposure_s,
                                  exposure=obs.depth_exposure_s,published=obs.published_at,pose=obs.pose,
                                  source=obs.source,epoch=self.epoch,hub_ready=packet.hub_ready_s,
                                  grid_started=packet.grid_started_s,grid_finished=packet.grid_finished_s,
                                  step_started=step_started,view_started=view_started,
                                  grid_timings=getattr(packet,"grid_timings",()),
                                  view_cpu_ms=(time.thread_time()-view_cpu_started)*1000)
                else:
                    self._trace_plan_wait(self.current.reason,now,packet,visual_cap=anchor.cap)
                    if self.current.reason == "wheel_history_gap" and self._body_planner is not None:
                        # A failed projection of this optional odom candidate is
                        # not loss of the live wheel stream. The executor still
                        # requires genuine fresh feedback for both motion lanes.
                        self._publish(None,"waiting_for_visual_anchor")
                    elif self.current.reason == "wheel_history_gap":
                        self._record_wheel_fault("wheel_history_gap", "control_depth_alignment",
                            cap=packet.cap,exposure=packet.depth_exposure_s,
                            visual_anchor_cap=anchor.cap,visual_anchor_exposure=anchor.depth_exposure_s,
                            sampled_at=self.wheel_stamp)
                        self._report_wheel_wait("wheel_history_for_exposures")
                    else:
                        self._publish(None,self.current.reason)
                        self._report_wheel_wait("visual_anchor")
                    return
            elif key == self.view_key and self.observation is not None:
                obs = self.observation
            if self.recorder and packet.cap==obs.cap and obs.source!="registered_rgbd_pnp_visual_only":
                archive_key=(packet.camera_generation,packet.cap)
                if archive_key!=self._archived_control:
                    self.recorder.submit(packet,obs)
                    self._archived_control=archive_key
        if obs.source == "registered_rgbd_pnp_visual_only":
            self._trace_plan_wait("waiting_for_current_depth",now,obs)
            self._publish(None,"waiting_for_current_depth")
            self._report_wheel_wait("current_depth")
            return
        if not self._check_wheel_gap_recovery(obs):
            self._trace_plan_wait("waiting_for_wheel_recovery",now,obs)
            return
        if self.rebind_since is not None:
            self._restore_start_area(obs,self.frames.get((obs.camera_generation,obs.cap)))
        if obs is not self.observation:
            self.observation = obs
            self.static,self.start_cells=(self.start_area.apply(obs,arm=False) if self.rebind_since is None
                                         else (obs.static,0))
        # Depth/pose preparation can overlap the independent metric worker.
        # Pick up results finished during that work without consuming its next
        # depth frame or repeating any projection on the publisher thread.
        late_people = self.frontend.take_people() if self.frontend else ()
        if late_people:
            for person in late_people:
                self.people[(person.camera_generation,person.cap)] = person
        now = self.clock()
        self.people = {key:p for key,p in self.people.items() if 0<=now-p.exposure_s<=.45}
        if recovery_floor != -math.inf and not 0 <= now-obs.depth_exposure_s < self.planner.map_age:
            self._trace_plan_wait("waiting_for_fresh_current_depth",now,obs)
            self._report_wheel_wait("fresh_current_depth")
            return
        gen, owner = self.hub.authority()
        search = None
        navigation = None
        snapshot = self._snapshot() if self.explorer is not None else None
        support = None
        if gen == obs.camera_generation and owner is None and hasattr(self.hub, "loss_search"):
            search = self.hub.loss_search(now)
            if search is not None and search.generation != gen:
                search = None
            if self.explorer is not None and hasattr(self.hub,"exploration_support"):
                support = self.hub.exploration_support(now)
                if support is not None:
                    self.explorer.submit(obs,snapshot,support)
                    navigation = self.explorer.waypoint(obs,snapshot,support,now)
        if gen != obs.camera_generation or (owner is None and search is None and navigation is None):
            self._trace_plan_wait("waiting_for_bound_target",now,obs,owner=owner)
            self._publish(None,"waiting_for_bound_target")
            self.last_decision = None
            self._report_wheel_wait("bound_target")
            return
        turn_remaining = None
        search_recovery = None
        wheel_search_recovery = None
        person = xy = None
        if navigation is not None:
            owner = support.identity
            stamp = navigation.anchor_stamp
            xy = navigation.xy_odom
            search = None
            key = (self.epoch,obs.cap,navigation.token,support.loss_cap)
            result = self.explorer.latest()
            if result is not None and result.selected_at != self._exploration_logged:
                self._exploration_logged = result.selected_at
                metric = self.explorer.anchor
                self.log.emit("attue_exploration",cap=obs.cap,owner=owner,goal_kind=result.kind,
                    status=result.status,global_status=result.global_status,
                    route_source_cap=result.route_source_cap,route_source_stamp=result.route_source_stamp,
                    map_hint_cells=result.map_hint_cells,
                    map_scope=result.map_scope,map_revision=result.map_revision,
                    anchor=tuple(support.anchor),waypoint_odom=xy,goal_odom=result.goal_odom,
                    metric_cap=metric.cap if metric else None,metric_exposure=metric.stamp if metric else None,
                    last_seen_cap=support.anchor_cap,last_seen_exposure=support.anchor_s,
                    metric_to_sighting_s=support.anchor_s-metric.stamp if metric else None,
                    metric_rgb_source=metric.visual_stamp if metric else None,
                    visited_count=result.visited_count,selected_at=result.selected_at)
        elif search:
            reset_at = self.localization_reset_at()
            wheel_search_recovery = self._wheel_search_recovery_at(search, obs, now)
            if wheel_search_recovery is not None:
                search_recovery = wheel_search_recovery
            elif search.anchor_s < self.epoch_start:
                if not search.anchor_s < reset_at <= min(obs.depth_exposure_s, search.loss_s):
                    self._trace_plan_wait("waiting_for_post_reset_search_evidence",now,obs)
                    self._publish(None, "waiting_for_post_reset_search_evidence")
                    self.last_decision = None
                    return
                search_recovery = reset_at
            anchor_key = (self.epoch, search.identity, search.anchor, reset_at, wheel_search_recovery)
            if self.search_reference is None or self.search_reference[0] != anchor_key:
                yaw = self._search_anchor_yaw(search,obs,wheel_recovery=wheel_search_recovery is not None)
                if yaw is None:
                    self._trace_plan_wait("waiting_for_search_pose",now,obs)
                    self._publish(None,"waiting_for_search_pose")
                    self.last_decision = None
                    return
                self.search_reference = (anchor_key,yaw)
            episode = (search.generation,search.identity,search.anchor)
            if search.direction == 0 and self.search_side and self.search_side[0] == episode:
                search = replace(search,direction=self.search_side[1])
            delta = math.remainder(obs.pose[2]-self.search_reference[1],2*math.pi)
            used = max(0.,search.direction*delta) if search.direction else abs(delta)
            turn_remaining = search.max_turn-used
            owner = search.identity
            stamp = search.anchor_s
            key=(self.epoch,obs.cap,search.anchor,search.loss_cap)
        else:
            chosen,metric_rejections=self._select_metric(gen,owner,obs,now,recovery_floor)
            if chosen is None:
                self._trace_plan_wait("waiting_for_metric_target",now,obs,owner=owner,
                    metric_samples=len(self.people),metric_rejections=metric_rejections,
                    newest_metric_cap=max((p.cap for p in self.people.values()),default=None),
                    newest_metric_exposure=max((p.exposure_s for p in self.people.values()),default=None))
                self._publish(None,"waiting_for_metric_target")
                self.last_decision = None
                self._report_wheel_wait("metric_target_with_pose")
                return
            person, xy = chosen
            stamp = person.exposure_s
            key=(self.epoch,obs.cap,person.cap,owner,person.xy)
            if self.explorer is not None:
                capture_anchor=(self.hub.metric_capture_anchor(person.cap,stamp)
                                if hasattr(self.hub,"metric_capture_anchor") else None)
                self.explorer.sight(owner,self.epoch,person.cap,stamp,xy,snapshot,
                                    visual_stamp=capture_anchor)
                self.explorer.submit(obs,snapshot)
        if key == self.last_decision:
            return

        packet=self.frames.get((obs.camera_generation,obs.cap))
        if self.require_scoped_tf and getattr(packet,'sensor_tf',None) is None:
            self._trace_plan_wait('waiting_for_pose_transform',now,obs)
            self._publish(None,'waiting_for_pose_transform')
            return
        if not self._route_decision_due(now):
            self._trace_plan_wait('route_decision_rate_limited',now,obs)
            return  # Do not withdraw an accepted action or advance its source clock.
        if recovery_floor != -math.inf:
            source_stamp = search.loss_s if wheel_search_recovery is not None else stamp
            if min(obs.depth_exposure_s, source_stamp) < recovery_floor:
                self._trace_plan_wait("waiting_for_post_fault_target",now,obs,owner=owner)
                self._report_wheel_wait("post_fault_target")
                return
            self._report_wheel_wait("fresh_route")
        if search is None and navigation is None and self.start_area.anchor is None and not self.left_start.is_set() and self.hub.interlock(now) is None:
            self.static,self.start_cells=self.start_area.apply(obs,arm=now-obs.depth_exposure_s<self.planner.map_age)
            if self.start_area.anchor is not None:
                self.start_packet = self._start_reference(obs,anchor)
        route_static=self.static
        tf=self._observation_tf(obs,packet) if self.require_scoped_tf else None
        if self.require_scoped_tf and tf is None:
            self._trace_plan_wait('waiting_for_pose_transform',now,obs)
            self._publish(None,'waiting_for_pose_transform')
            return
        depth_evidence=(evidence_for_packet(packet,obs.origin,obs.resolution)
                        if getattr(packet,'depth_exposure_s',None)==obs.depth_exposure_s else None)
        if depth_evidence is not None and depth_evidence.occupied.shape!=obs.grid.shape:
            depth_evidence=None
        if navigation is not None:
            known=self.explorer.local_hints(obs,snapshot)
            if known is not None:
                route_static=self.static.copy()
                route_static[known & (obs.grid==-1) & (self.static==-1)]=1
        base_static=route_static
        if depth_evidence is not None:
            # Overlay only positive evidence. The actual depth codes, including
            # holes and the camera's blind strip, are never painted free.
            added=depth_evidence.occupied & (route_static!=1) & (obs.grid!=1) & ~obs.dynamic
            if added.any():
                route_static=route_static.copy()
                route_static[added]=1
        self._last_plan_started=self.clock()
        plan=self.planner.plan(route_static,obs.dynamic,origin=obs.origin,resolution=obs.resolution,
                 pose_odom=obs.pose,cap=obs.cap,epoch=self.epoch,map_stamp=obs.depth_exposure_s,
                 target_odom=xy,target_id=owner,target_stamp=stamp,now=self._last_plan_started,
                 target_epoch=self.epoch,current_grid=obs.grid,search=search,turn_remaining=turn_remaining,
                 navigation=navigation)
        if tf is not None:
            plan=replace(plan,frame_id=tf.root)
            self.log.emit('attue_tf_route_source',frame_id=tf.root,session_id=tf.session_id,
                cap=tf.source_cap,epoch=tf.epoch,exposure_s=tf.exposure_s,pose=obs.pose,
                connected_sensors=[edge.child for edge in tf.edges if edge.child!=BASE])
        if search_recovery is not None:
            # The current bearing or real loss authorizes this bounded scan. Its
            # direction and overall time budget still use the original sighting.
            plan = replace(plan, authority_stamp=search.loss_s, search_recovery_at=search_recovery,
                           wheel_search_recovery=wheel_search_recovery is not None)
        elif getattr(person,"authority_s",None) is not None:
            # Keep separate clocks for range geometry and the joined detection.
            plan = replace(plan, authority_stamp=person.authority_s)
        if search and search.direction == 0 and plan.angle_rad:
            self.search_side = (episode,1 if plan.angle_rad>0 else -1)
        measured=(obs.grid==1)|obs.dynamic
        continuity_cells=None
        if route_static is not base_static:
            continuity_cells=base_static.copy()
            continuity_cells[measured]=1
            continuity_cells.setflags(write=False)
        cells=route_static if continuity_cells is not None else route_static.copy()
        cells[measured]=1
        cells.setflags(write=False)
        handoff_at,handoff_status=self._publish(Route(plan,obs,cells,depth_evidence=depth_evidence,
                                                       continuity_cells=continuity_cells,tf=tf))
        self.last_decision=key
        metric = self.explorer.anchor if navigation is not None else None
        blocker_source=None
        if plan.blocker and depth_evidence is not None:
            _,row,col=plan.blocker
            if (0<=row<cells.shape[0] and 0<=col<cells.shape[1]
                    and depth_evidence.occupied[row,col]):
                layer,source_cap,source_exposure=contact_source(depth_evidence,row,col)
                blocker_source=dict(layer=layer,source_cap=source_cap,source_exposure=source_exposure)
                world_patch=contact_world_patch(depth_evidence,row,col) if layer=='retained' else None
                if world_patch is not None:
                    blocker_source['retained_world_patch']=world_patch
        self.log.emit("attue_plan",cap=obs.cap,camera_generation=obs.camera_generation,
                      frame_id=plan.frame_id,tf_session_id=tf.session_id if tf is not None else None,
                      person_cap=person.cap if person else metric.cap if metric else search.anchor_cap if search else None,owner=owner,
                      search_loss_cap=search.loss_cap if search else None,loss_exposure=search.loss_s if search else None,
                      action=plan.action,reason=plan.reason,distance_m=plan.distance_m,angle_rad=plan.angle_rad,
                      expires=plan.valid_until,map_exposure=plan.map_stamp,target_exposure=plan.target_stamp,
                      map_published=obs.published_at,map_source=obs.source,visual_anchor_cap=anchor.cap,
                      visual_anchor_exposure=anchor.depth_exposure_s,latest_visual_cap=self.visual.cap,
                      detector_received=person.detector_received_s if person else support.loss_received_s if navigation else search.loss_received_s,
                      range_received=person.range_received_s if person else None,
                      target_published=person.published_s if person else support.loss_received_s if navigation else search.loss_received_s,
                      people_drained_at=now,late_metric_count=len(late_people),step_started=step_started,
                      step_cpu_ms=(time.thread_time()-step_cpu_started)*1000,
                      plan_started=plan.decision_stamp,plan_ready=self.clock(),
                      handoff_at=handoff_at,handoff_status=handoff_status,
                      collision_depth_cap=depth_evidence.packet.cap if depth_evidence is not None else None,
                      target_odom=xy,pose=obs.pose,path_odom=plan.path_odom,blocker=plan.blocker,
                      blocker_source=blocker_source,
                      operator_clear_cells=self.start_cells,start_area_anchor=self.start_area.anchor,
                      start_area_retired=self.start_area.retired,
                      last_seen_cap=support.anchor_cap if navigation else search.anchor_cap if search else None,
                      last_seen_exposure=support.anchor_s if navigation else search.anchor_s if search else None,
                      exploration_token=plan.exploration_token,authority_stamp=plan.authority_stamp,
                      search_recovery_at=plan.search_recovery_at,
                      search_deadline_s=plan.search_deadline_s,
                      wheel_search_recovery=plan.wheel_search_recovery)

    def close(self):
        self.quit.set()
        if self._body_ready is not None:
            self._body_ready.set()
        if self._body_thread is not None:
            self._body_thread.join(1.)
        if self._follow_shadow is not None and not self._follow_shadow.close():
            self.log.emit("attue_follow_shadow_close_timeout",actuation=False)
        self._publish(None,"navigation_closing")
        if self.thread:
            self.thread.join(3.)
        if self.frontend:
            self.frontend.close()
        if self.explorer is not None and not self.explorer.close():
            self.log.emit("attue_exploration_close_timeout")
        if self._continuations is not None:
            if not self._continuations.close():
                self.log.emit("attue_continuation_close_timeout")
        if self.mapper:
            self.mapper.close()
        if self.pointcloud is not None:
            closed = self.pointcloud.close()
            self.log.emit("attue_pointcloud_close", closed=closed, error=self.pointcloud.error,
                          status=str(self.run_dir/"pointcloud/status.json"))
        if self.recorder:
            self.recorder.close()
            self.log.emit("attue_scene_archive",saved=self.recorder.saved,
                          dropped=self.recorder.dropped,error=self.recorder.error)

