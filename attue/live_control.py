"""Single motor owner for the opt-in ATTUE board pilot. Body left yaw is positive."""
from collections import deque
from dataclasses import dataclass, replace
import math
import time

import numpy as np

from .planner import Pose, Segment
from .action_execution import (
    ActionExecution, candidate_key, fresh_candidate, motion_from_feedback, same_direction,
    source_not_older, stationary_feedback, _integrate_feedback,
)
from .latest_raw import contact_source, contact_world_patch
from .live_planner import ALIGN_ACTION as _ALIGN_ACTION, ALIGN_CENTER as _ALIGN_STOP_RATIO
from .swept_geometry import (BRAKE_REACTION_S as _BRAKE_REACTION_S, MEASURED_BODY,
                             SweepVeto, braking_horizon, first_contact, result_for_hit)


CONTROL_PERIOD_S = .050
SPEED_PAIR_MIN_INTERVAL_S = .050
PAIR_REFRESH_S = .20
_PAIR_FEEDBACK_RESERVE_S = .060
# Room for a serial pair before the regular status read. The guard checks the
# real clock again before the first SPEED register. Neither guard runs between
# the two registers; an in-flight transaction retains its original semantics.
FEEDBACK_SLOT_GUARD_S = .025
RECENT_PAIR_HOLD_S = .4
_FEEDBACK_REFRESH_AGE_S = .150 - _PAIR_FEEDBACK_RESERVE_S
# Working preview for the observed ~74 ms accepted-pair tail. The writer
# still checks each side on its true clock and can encounter longer delays.
_PAIR_ACCEPTANCE_PREVIEW_S = .075
# Reserve one bounded host-side check window before the existing wire guard.
# The real side checks still use original clocks and can revoke the action.
_PAIR_ADMISSION_HOST_RESERVE_S = .025
PAIR_ADMISSION_WINDOW_S = _PAIR_ACCEPTANCE_PREVIEW_S+_PAIR_ADMISSION_HOST_RESERVE_S
_SEARCH_RPM = 5
_SEARCH_START_RPM_S = 20.
_SEARCH_ACTIONS = ("search_left", "search_right")
_RECOVERABLE_WHEEL_EVENTS = ("wheel_history_gap", "wheel_vision_disagreement")
_ALIGN_START_RATIO = .12
_ALIGN_FULL_RATIO = .30
_ALIGN_RPM = 5
_ALIGN_RPM_S = 20.
_ALIGN_EPISODE_S = 3.
_ALIGN_EPISODE_RAD = math.radians(35.)
_ALIGN_RGB_AGE_S = .35
_ALIGN_SOFT_STOPS = ("alignment_centered", "alignment_braking", "alignment_episode_limit",
                     "alignment_depth_stale", "alignment_geometry_unavailable")
ALIGNMENT_PENDING = frozenset(('alignment_depth_stale','alignment_geometry_unavailable'))
_ORDINARY_TRANSLATIONS = frozenset(('straight','reverse','arc_left','arc_right'))
_ORDINARY_MANEUVERS = _ORDINARY_TRANSLATIONS | {"pivot_left", "pivot_right"}
CONTINUITY_POLICY = 'checked_pair_replacement_v1'


class WheelFeedbackRejected(ValueError):
    """A complete status read with an unusable acquisition clock, not a wire fault."""


def phase_current_fields(row):
    """Return measured amps from this wheel sample's existing status reads."""
    fields = {}
    status = row.get("motor_status") or {}
    for side in ("left", "right"):
        current = (status.get(side) or {}).get("phase_current_a")
        if isinstance(current, (float, int)) and math.isfinite(current):
            fields[f"{side}_phase_current_a"] = current
    return fields


def _braking_peak(remaining, progress_per_rpm, reaction, deceleration):
    return deceleration*(-reaction+math.sqrt(reaction**2+2*remaining/(progress_per_rpm*deceleration)))


@dataclass(frozen=True)
class Route:
    plan: object
    observation: object
    cells: np.ndarray
    accepted_at: float | None = None
    depth_evidence: object = None
    continuity_cells: np.ndarray | None = None  # excludes the projected contact-memory overlay
    tf: object = None  # immutable exposure-scoped tree for ordinary live routes


@dataclass(frozen=True)
class _FollowingDistanceStop:
    route: Route
    held_at: float
    prior_floor: float
    acknowledged_at: float | None = None


@dataclass
class _AlignmentEpisode:
    identity: tuple
    latest_exposure: float
    centered: bool = True
    started_at: float | None = None
    started_exposure: float = -math.inf
    side: float = 0.
    ramp_rpm: float = 0.
    exhausted: bool = False


@dataclass(frozen=True)
class _PairMotionBounds:
    linear: tuple[float, float]
    angular: tuple[float, float]
    peak_rpm: float
    stopping_motions: tuple[tuple[float, float, float], ...]


def local_sweep(route, pose, v, w, seconds, *, clearance=0., sweep='command_braking'):
    """Check the quantized wheel pair in the exposure frame, including braking travel."""
    f, grid = route.observation, route.cells
    current = f.grid
    if not (current >= 0).any():
        return "no_current_depth_evidence"
    def occupied(r0,r1,c0,c1):
        patch=np.s_[r0:r1,c0:c1]
        return (grid[patch]==1)|(current[patch]==1)
    hit=first_contact(occupied,grid.shape,f.origin,f.resolution,pose,v,w,seconds,
                      clearance=clearance)
    if hit is None or isinstance(hit,str):
        return hit
    row,col=hit[:2]
    p=route.plan
    cap_at_view=getattr(p,'cap',getattr(f,'cap',None))
    exposure=getattr(p,'map_stamp',getattr(f,'depth_exposure_s',None))
    layer,cap,stamp=('route_overlay',None,None)
    world_patch=None
    evidence=route.depth_evidence
    if evidence is not None and evidence.occupied[row,col]:
        layer,cap,stamp=contact_source(evidence,row,col)
        if layer=='retained':
            world_patch=contact_world_patch(evidence,row,col)
    elif current[row,col]==1:
        layer,cap,stamp='current_depth',cap_at_view,exposure
    return result_for_hit(hit,f.origin,f.resolution,pose,v,w,seconds,
        layer=layer,grid_role='route',sweep=sweep,source_cap=cap,source_exposure=stamp,
        camera_generation=getattr(f,'camera_generation',None),view_cap=cap_at_view,view_exposure=exposure,
        clearance=clearance,retained_world_patch=world_patch,layers=dict(current=current,route=grid,
                    person=getattr(f,'dynamic',None),
                    depth_occupied=route.depth_evidence.occupied if route.depth_evidence is not None else None))


class Executor:
    """One wire owner with finite actions admitted from fresh observations."""
    def __init__(self, motor, model, cfg, state, log, stop, intent_type, motion_since,
                 *, clock=time.monotonic, pilot_rpm=24, motion_attempted=None):
        self.motor,self.model,self.cfg = motor,model,cfg
        self.state,self.log,self.stop = state,log,stop
        self.intent_type,self.motion_since,self.clock = intent_type,motion_since,clock
        self.limit = min(pilot_rpm,cfg.max_rpm,model.max_rpm)
        # Eight-second execution plus source admission and a full feedback margin.
        self.history = deque(maxlen=256)
        self.sequence = 0
        self.last_pair = None
        self.last_write = -math.inf
        self.feedback_slot_at = math.inf
        self.last_feedback_read = None
        self._recent_speed_span = (-math.inf, FEEDBACK_SLOT_GUARD_S)
        self.last_speed_pair_duration_s = None
        self.last_pair_wire_s = None
        self._paired_write_samples = deque(maxlen=12)
        self.speed_pair_not_before = -math.inf
        self.last_tick = None
        self.pending = self.pending_execution = None
        self._pair_guard_passed = None
        self._pair_verified_at = None
        self.not_before = -math.inf
        self._unstamped_hold = None
        self._search_veto_at = -math.inf
        self._recovery_search_veto_at = -math.inf
        self._search_ramp = None
        self.cancel_error = RuntimeError
        self.last_hazard = None
        self.motion_attempted = motion_attempted
        self.execution = None
        self.execution_sequence = 0
        self._seen_candidates = set()
        self._seen_order = deque(maxlen=512)
        self._admission_reason = None
        self._admission_rejection = None
        self._last_admitted_route = None
        self._following_hold = None
        self._follow_easing_limit = None
        self._alignment = None
        self._last_pair_was_alignment = False
        self._replacement_pair = None
        self._motor_recovery_hold=False

    def feedback(self):
        started=self.clock()
        cpu_started = time.thread_time_ns()
        row = self.motor.feedback()
        now = self.clock()
        read_cpu_ms = (time.thread_time_ns()-cpu_started)/1.e6
        stamp,left,right = (float(row[k]) for k in ("timestamp","left_rpm","right_rpm"))
        if (not all(map(math.isfinite,(left,right)))
                or max(abs(left),abs(right))>self.cfg.max_rpm+max(10.,self.cfg.max_rpm*.1)):
            raise ValueError("wheel feedback out of range")
        if not math.isfinite(stamp) or not 0<=now-stamp<=.3:
            raise WheelFeedbackRejected("invalid wheel feedback timestamp")
        if self.history and stamp<=self.history[-1][0]:
            raise WheelFeedbackRejected("wheel feedback sequence did not advance")
        self.history.append((stamp,left,right,True))
        observation = None
        if not self._motor_recovery_hold:
            observation = self.state.feedback(row)
        hold = self._following_hold
        if (hold is not None and self.last_pair == (0,0) and (left,right) == (0.,0.)
                and hold.acknowledged_at is not None
                and stamp > max(hold.acknowledged_at,self.last_write)):
            confirm = getattr(self.state,"confirm_following_hold_stopped",None)
            if callable(confirm):
                confirm(hold.route)
        # Preserve host timings of the status-register reads. The encoder's
        # sample clock is unavailable, so these never replace the control stamp.
        status_reads = []
        for transaction in row.get("transactions") or ():
            if transaction.get("function") != "0x03" or transaction.get("stage") != "complete":
                continue
            register = transaction.get("register")
            size = transaction.get("expected_rx_length")
            if register == "0x0008" and size == 45:
                side = "both"
            elif size == 25 and register in ("0x0008", "0x0012"):
                side = "left" if register == "0x0012" else "right"
            else:
                continue
            read_started = transaction["started"]
            elapsed_ms = transaction["elapsed_ms"]
            timing = dict(side=side, register=register, sequence=transaction["seq"], started_at=read_started,
                          completed_at=read_started+elapsed_ms/1000., elapsed_ms=elapsed_ms)
            for key in ("tx_started_at", "tx_completed_at", "wire_completed_at", "first_rx_ms", "rx_length", "read_calls",
                        "quiet_wait_ms", "lock_wait_ms", "deadline_at", "deadline_source", "feedback_hold_deadline",
                        "timeout_budget_ms"):
                if key in transaction:
                    timing[key] = transaction[key]
            # Keep normal frame logs small. Slow successful reads show how host
            # time accumulated before the hard errors captured in terminal.json.
            if elapsed_ms >= 40. and transaction.get("read_trace"):
                timing["read_trace"] = [dict(chunk) for chunk in transaction["read_trace"]]
                timing["read_trace_dropped"] = transaction.get("read_trace_dropped", 0)
                if transaction.get("timeout_restore") is not None:
                    timing["timeout_restore"] = dict(transaction["timeout_restore"])
            status_reads.append(timing)
        self.log.emit("attue_feedback",sampled_at=stamp,left_rpm=left,right_rpm=right,
            read_started_at=started,read_completed_at=now,read_elapsed_ms=(now-started)*1000.,
            read_thread_cpu_ms=read_cpu_ms, sample_age_at_read_end_ms=(now-stamp)*1000.,
            status_reads=status_reads,published_to_navigation=not self._motor_recovery_hold,
            **phase_current_fields(row))
        self.last_feedback_read = (stamp, self.clock()-started)
        self._feedback_observed(stamp, (left, right), observation)
        return left,right

    def _feedback_observed(self, stamp, speeds, observation):
        """The unified route consumer also publishes the accepted encoder observation."""

    def feedback_refresh_needed(self, now):
        """Schedule a read before consuming the pair's 60 ms feedback reserve.

        Current motion still requires a measured sample no older than 150 ms.
        This does not renew it: the sole writer must read actual new feedback.
        """
        return not self.history or now-self.history[-1][0]>_FEEDBACK_REFRESH_AGE_S

    def wheel_feedback_deadline(self):
        return self.history[-1][0]+.15 if self.history else None

    @property
    def feedback_slot_guard_s(self):
        stamp,span=self._recent_speed_span
        # A delayed ACK from a previous episode must not price out the
        # restart forever. Two ordinary 200 ms speed-refresh cycles cover
        # brief deferrals without carrying that timing into unrelated motion.
        return span if self.clock()-stamp<=RECENT_PAIR_HOLD_S else FEEDBACK_SLOT_GUARD_S

    def fence_motor_recovery(self, now):
        """Drop all old motion authority before cooperative link recovery."""
        self._finish('motor_link_recovering',now,barrier=True)
        self._motor_recovery_hold=True
        self._paired_write_samples.clear()
        self.history.clear()
        self.last_pair=None
        self._last_pair_was_alignment=False
        self.state.invalidate_wheels(now)

    def confirm_motor_recovery(self, now):
        """Called only after fresh, post-handshake double-zero evidence."""
        self.not_before=max(self.not_before,now)
        self.last_pair,self.last_write=(0,0),now
        self._motor_recovery_hold=False
        # A verified link starts cold. Old SPEED timings cannot price or
        # discount a new session's first write; wheel leases still apply.
        self.last_speed_pair_duration_s = None
        self.last_pair_wire_s = None
        self._recent_speed_span = (-math.inf, FEEDBACK_SLOT_GUARD_S)
        # The usual state path now sees the first accepted post-fence sample;
        # no coasting/handshake readings justify an exposure during recovery.
        baseline=self.history[-1]
        self.history.clear()
        self.history.append(baseline)
        stamp,left,right,_=baseline
        self.state.feedback(dict(timestamp=stamp,left_rpm=left,right_rpm=right))

    def _reserve_feedback_for_pair(self, now):
        """Only before either speed side: defer, sample and recompute an intent.

        The unchanged backend invokes the pair guard after prepare/arm and
        before its right SPEED register. Nothing may use this path after that
        write: real partial cancellation retains the driver's fault isolation.
        """
        slot_due = now + self.feedback_slot_guard_s >= self.feedback_slot_at
        if slot_due or self.feedback_refresh_needed(now):
            self._defer_for_feedback(now, self.feedback_slot_at if slot_due else None)

    def _defer_for_feedback(self, now, slot_at):
        exc=self.cancel_error("feedback_refresh_before_pair")
        exc.feedback_refresh_required=True
        exc.partial=False
        exc.feedback_at=self.history[-1][0] if self.history else None
        exc.feedback_age_s=now-exc.feedback_at if exc.feedback_at is not None else None
        exc.slot_at=slot_at
        raise exc

    def _read(self, now, *, write_horizon=False, pair_started=False):
        body_reader=getattr(self.state,"body_execution_read",None)
        if callable(body_reader):
            active=self.execution.route if self.execution is not None else None
            selected=body_reader(now,active)
            if selected is not None:
                return selected
        timed_reader=getattr(self.state,"execution_read_for_write",None)
        if callable(timed_reader):
            earliest=max(now,self.speed_pair_not_before) if write_horizon else now
            required=earliest if pair_started else earliest+PAIR_ADMISSION_WINDOW_S
            route,hazard=timed_reader(now,required,trace=write_horizon)
        else:
            reader=getattr(self.state,"execution_read",None)
            route,hazard=reader(now) if callable(reader) else self.state.read(now)
        return route,hazard

    def _latest_check(self, route, now, pair):
        check=getattr(self.state,"validate_execution",None)
        if not callable(check):
            check=getattr(self.state,"validate_pair",None)
        if callable(check):
            return check(route,now,pair,self.history,
                         deceleration_rpm_s=self.cfg.deceleration_rpm_s)
        return None

    def _remember(self, key):
        if key not in self._seen_candidates:
            if len(self._seen_order)==self._seen_order.maxlen:
                self._seen_candidates.discard(self._seen_order.popleft())
            self._seen_order.append(key)
            self._seen_candidates.add(key)

    def _finish(self, reason, now, *, barrier=False, hold_poll=False, guard_stage=None):
        action=self.execution
        previous_hold=self._unstamped_hold
        self._unstamped_hold=None
        self._following_hold=None
        self._follow_easing_limit=None
        self._search_ramp=None
        if self._alignment is not None:
            self._alignment.ramp_rpm = 0.
        if action is not None:
            self._trace_sweep(action.route,reason,'write_guard' if self.pending_execution is not None
                              else 'control_tick',now=now,guard_stage=guard_stage)
            self.log.emit("attue_execution_finished",execution_id=action.execution_id,
                cap=action.route.plan.cap,reason=reason,t=now,
                consumed_distance=action.consumed_distance,consumed_angle=action.consumed_angle)
        if barrier:
            if reason == "wheel_history_gap":
                sampled_at = self.history[-1][0] if self.history else None
                stale = getattr(self.state, "stale_wheel_feedback", None)
                if callable(stale) and (sampled_at is None or now-sampled_at > .15+1e-9):
                    stale(now, sampled_at)
            event_time = None
            witness=getattr(reason,'witness',None)
            if (witness is not None and reason=='measured_contact' and witness.get('layer')=='retained'
                    and self.pending_execution is None and self.last_pair==(0,0) and self.history
                    and self.history[-1][1:]==(0.,0.,True)
                    and 0<=now-self.history[-1][0]<=.15):
                # Same real cell, same contact event. A different candidate is
                # still checked spatially; its rejection doesn't re-date the hit.
                # After actual motion or with untrusted evidence keep the
                # conservative new fence, including partial-pair recovery.
                stamp=witness.get('source_exposure')
                if stamp is not None and math.isfinite(stamp) and stamp<=now:
                    event_time=stamp
            lookup = getattr(self.state, "execution_invalidation_at", None)
            if event_time is None and callable(lookup):
                route = action.route if action is not None else self._last_admitted_route
                event_time = lookup(reason, route)
            if event_time is not None and math.isfinite(event_time) and event_time <= now:
                floor = event_time
            elif hold_poll and action is None and previous_hold is not None and previous_hold[0]==reason:
                self._unstamped_hold=previous_hold
                floor=previous_hold[1]
            else:
                floor=now
                if hold_poll:
                    # A repeated hold with no source clock is not a new event.
                    self._unstamped_hold=(reason,floor)
            if reason == "direction_transition_replan":
                # Only exposures strictly after the measured transition may
                # start a replacement. A later commit cannot refresh an old view.
                floor=math.nextafter(now, math.inf)
            self.not_before=max(floor,self.not_before)
            if reason != "localization_restarting":
                # A later localization reset cannot restore a vetoed sighting.
                self._search_veto_at = max(self._search_veto_at, floor)
            if reason not in ("localization_restarting", *_RECOVERABLE_WHEEL_EVENTS):
                self._recovery_search_veto_at = max(self._recovery_search_veto_at, floor)
        self.execution=None
        if reason == "direction_transition_replan" and action is not None:
            request = getattr(self.state, "request_direction_replan", None)
            if callable(request):
                request(action.route, now)

    def _trace_sweep(self,route,reason,stage,*,now=None,guard_stage=None):
        witness=getattr(reason,'witness',None)
        if witness is None:
            return
        action=self.execution
        now=self.clock() if now is None else now
        stamp=witness.get('source_exposure')
        self.log.emit('attue_sweep_veto',reason=str(reason),stage=stage,guard_stage=guard_stage,
            t=now,cap=route.plan.cap,action=route.plan.action,
            source_age_s=now-stamp if stamp is not None else None,
            execution_id=action.execution_id if action is not None and action.route is route else None,
            sequence=self.sequence+(self.pending_execution is None),witness=witness)

    def confirm_partial_stop(self, route, event_at, verified_at, feedback=()):
        """Retire the interrupted action after the board proves both wheels stopped."""
        self._finish("guarded_partial_recovered",verified_at,barrier=True)
        self.history.clear()
        for row in feedback:
            self.history.append((row["timestamp"],row["left_rpm"],row["right_rpm"],True))
            self.state.feedback(row)
        self.last_pair,self.last_write = (0,0),verified_at
        self._last_pair_was_alignment = False
        self.log.emit("attue_partial_resume_floor",cap=route.plan.cap,epoch=route.plan.epoch,
                      event_at=event_at,verified_at=verified_at,not_before=self.not_before)

    def _fresh_candidate(self, route, now):
        if route is not None and getattr(route.plan,"reason",None) == "fresh_route_after_following_distance":
            return self._fresh_stopped_follow(route,now)
        if not fresh_candidate(route, now, self.not_before):
            return self._fresh_restart_hold(route,now)
        plan = route.plan
        if getattr(plan, "search_recovery_at", None) is None:
            return True
        veto = (self._recovery_search_veto_at if getattr(plan,"wheel_search_recovery",False)
                and plan.action in _SEARCH_ACTIONS and not plan.distance_m else self._search_veto_at)
        return plan.target_stamp > veto

    def _fresh_stopped_follow(self, route, now):
        stopped = self._following_hold
        if (stopped is None or stopped.acknowledged_at is None
                or self.last_pair != (0,0) or not self.history):
            return False
        hold, held_at = stopped.route, stopped.held_at
        plan, old = route.plan, hold.plan
        return (self.not_before == held_at and self._last_admitted_route is hold
                and route.observation is hold.observation and route.cells is hold.cells
                and (plan.cap,plan.epoch,plan.map_stamp,plan.target_id) ==
                    (old.cap,old.epoch,old.map_stamp,old.target_id)
                and plan.target_stamp > old.target_stamp and plan.target_stamp >= held_at
                and now < plan.valid_until <= old.valid_until
                and self.history[-1][0] > max(stopped.acknowledged_at,self.last_write)
                and fresh_candidate(route,now,stopped.prior_floor)
                and stationary_feedback(self.history,plan.map_stamp,now,self.model))

    def _fresh_restart_hold(self, route, now):
        # A newer explicit STOP can supersede the same-map restart even
        # though this map predates the ordinary following-distance STOP tick.
        stopped, action = self._following_hold, self.execution
        if route is None or route.plan.action != "hold" or stopped is None or action is None:
            return False
        active, plan = action.route.plan, route.plan
        return (active.reason == "fresh_route_after_following_distance"
                and self.not_before == stopped.held_at
                and route.observation.camera_generation == action.route.observation.camera_generation
                and (plan.cap,plan.epoch,plan.target_id,plan.map_stamp) ==
                    (active.cap,active.epoch,active.target_id,active.map_stamp)
                and plan.target_stamp >= active.target_stamp
                and now < plan.valid_until
                and fresh_candidate(route,now,stopped.prior_floor))

    def _nominal(self, plan):
        d,a=plan.distance_m,plan.angle_rad
        if not d and (plan.action in _SEARCH_ACTIONS or plan.action == _ALIGN_ACTION):
            peak = min(_ALIGN_RPM if plan.action == _ALIGN_ACTION else _SEARCH_RPM,self.limit)
            signed = math.copysign(peak,a)
            pair = (-signed,signed)
            speed,angular = self.model.motion(*pair)
            return pair,speed,angular,peak
        if d:
            speed=math.copysign(self.model.circumference_m/60*self.limit,d)
            angular=speed*a/d
        else:
            speed=0.
            angular=math.copysign(math.radians(3*2*min(9,self.limit)*
                (self.model.left_yaw_scale if a>0 else self.model.right_yaw_scale)),a)
        pair=self.model.wheels(speed,angular)
        peak=max(map(abs,pair))
        return pair,speed,angular,peak

    def _hold_requests_stop(self, route):
        plan=route.plan
        blocker=getattr(plan,'blocker',None)
        if (plan.reason=='no_viable_sweep' and blocker and blocker[0]=='unknown'
                and self.execution is not None and self.execution.route.plan.action in _ORDINARY_TRANSLATIONS):
            return False  # The existing route must still pass its independent current sweep.
        return True

    def _preview_replacement(self, action, now, dt):
        """Try the proposed curve without losing the still checked action or speed state."""
        if now<math.nextafter(self.speed_pair_not_before,-math.inf):
            return None,'replacement_waiting_for_pair_slot',None
        if self.feedback_refresh_needed(now):
            return None,'replacement_waiting_for_feedback',None
        old=self.execution
        easing,ramp=self._follow_easing_limit,self._search_ramp
        alignment_ramp=self._alignment.ramp_rpm if self._alignment is not None else None
        self.execution=action
        try:
            pair,reason=self.motion(action.route,now,dt)
            preview_easing=self._follow_easing_limit
        finally:
            self.execution=old
            self._follow_easing_limit,self._search_ramp=easing,ramp
            if self._alignment is not None:
                self._alignment.ramp_rpm=alignment_ramp
        if not any(pair):
            return None,reason,easing
        if self.clock()<math.nextafter(self.speed_pair_not_before,-math.inf):
            return None,'replacement_waiting_for_pair_slot',easing
        if self.feedback_refresh_needed(self.clock()):
            return None,'replacement_waiting_for_feedback',easing
        return pair,reason,preview_easing

    def _accept(self, route, now, *, dt=None):
        self._admission_reason=None
        if route is None:
            return False
        if not self._fresh_candidate(route, now):
            self._trace_candidate(route,now,"source_not_admissible","freshness")
            return False
        key=candidate_key(route)
        if key in self._seen_candidates:
            return False
        if self._last_admitted_route is not None and not source_not_older(route,self._last_admitted_route):
            self._trace_candidate(route,now,"older_than_accepted_motion","source_order")
            return False
        if route.plan.action=="hold":
            if not self._hold_requests_stop(route):
                self._trace_candidate(route,now,'unknown_alternative_sweep','replacement')
                return False
            self._remember(key)
            self._last_admitted_route=route
            prior_floor=self.not_before
            self._finish(route.plan.reason,now,barrier=True)
            if (route.plan.reason=="following_distance"
                    and getattr(route.plan,"search_anchor",None) is None
                    and getattr(route.plan,"exploration_token",None) is None):
                self._following_hold=_FollowingDistanceStop(route,now,prior_floor)
            self._admission_reason=route.plan.reason
            return True
        if abs(route.plan.distance_m)+abs(route.plan.angle_rad)<1e-9:
            self._admission_reason="empty_route"
            self._trace_candidate(route,now,self._admission_reason,"action_preparation")
            return False
        action=self._prepare(route,now,self.execution_sequence+1,for_admission=True)
        if action is None:
            if self._admission_reason and self._admission_reason!="insufficient_pair_window":
                self._trace_candidate(route,now,self._admission_reason,"action_preparation")
            return False
        prior=self.execution
        if (dt is not None and prior is not None and self.last_pair and any(self.last_pair)
                and prior.route.plan.action in _ORDINARY_TRANSLATIONS
                and route.plan.action in _ORDINARY_TRANSLATIONS
                and prior.route.plan.distance_m*route.plan.distance_m>0
                and prior.route.plan.epoch==route.plan.epoch and prior.route.plan.target_id==route.plan.target_id
                and prior.route.observation.camera_generation==route.observation.camera_generation):
            pair,reason,easing=self._preview_replacement(action,now,dt)
            if pair is None:
                self._trace_candidate(route,self.clock(),str(reason),'replacement')
                return False
            # motion() has no wire effects. Reuse this tick's checked proposal;
            # the pair guard still revalidates it with real time and feedback.
            self._replacement_pair=(action,pair,reason)
            self._follow_easing_limit=easing
        self.execution_sequence+=1
        self.execution=action
        if route.plan.reason != "fresh_route_after_following_distance":
            self._following_hold=None
        self._last_admitted_route=route
        self._remember(key)
        self.log.emit("attue_execution_admitted",execution_id=action.execution_id,
            replaces=prior.execution_id if prior else None,cap=route.plan.cap,action=route.plan.action,
            admitted_at=action.admitted_at,consumed_at=now,expires_at=action.expires_at,
            owner=route.plan.target_id,epoch=route.plan.epoch,frame_id=getattr(route.plan,'frame_id',None),
            tf_session_id=getattr(getattr(route,'tf',None),'session_id',None),
            map_exposure=route.plan.map_stamp,
            target_exposure=getattr(route.plan,"target_stamp",route.plan.map_stamp),
            source_expires_at=route.plan.valid_until,distance_m=route.plan.distance_m,
            angle_rad=route.plan.angle_rad)
        return True

    def _trace_candidate(self, route, now, reason, stage, **details):
        key=(candidate_key(route),reason,stage)
        if key!=self._admission_rejection:
            self._admission_rejection=key
            self.log.emit("attue_candidate_not_admitted",cap=route.plan.cap,action=route.plan.action,
                reason=reason,stage=stage,t=now,map_exposure=route.plan.map_stamp,
                target_exposure=getattr(route.plan,"target_stamp",route.plan.map_stamp),source_expires_at=route.plan.valid_until,
                committed_at=getattr(route,"accepted_at",None),
                admission_floor=self.not_before if math.isfinite(self.not_before) else None,
                **details,
                retained_execution_id=self.execution.execution_id if self.execution else None)

    def _reject_write_window(self, route, now, earliest, deadline, stage):
        self._admission_reason="insufficient_pair_window"
        self._trace_candidate(route,now,self._admission_reason,stage,first_possible_write=earliest,
                              expires_at=deadline,remaining_ms=(deadline-earliest)*1000.)

    def _prepare(self, route, now, execution_id=0, *, for_admission=False):
        """Derive the finite budget from the original planning handoff time."""
        if route.plan.action == _ALIGN_ACTION and self._alignment_scale(route.plan) is None:
            self._admission_reason="alignment_geometry_unavailable"
            return None
        _,v,w,peak=self._nominal(route.plan)
        if peak<=0:
            self._admission_reason="empty_route"
            return None
        earliest=max(now,self.speed_pair_not_before)
        reserve=PAIR_ADMISSION_WINDOW_S
        # Alignment and search carry their original hard deadlines. For normal
        # routes keep the independent finite budget after a timely handoff.
        plan=route.plan
        source_deadline=(plan.valid_until if plan.action==_ALIGN_ACTION or
                         plan.reason=="fresh_route_after_following_distance" else math.inf)
        if plan.action in _SEARCH_ACTIONS and plan.search_deadline_s is not None:
            source_deadline=min(source_deadline,plan.search_deadline_s)
        if for_admission and earliest+reserve>=source_deadline:
            self._reject_write_window(route,now,earliest,source_deadline,"source")
            return None
        unit=abs(v if route.plan.distance_m else w)/peak
        acceleration=self.cfg.acceleration_rpm_s
        if route.plan.action in _SEARCH_ACTIONS:
            acceleration=min(acceleration,_SEARCH_START_RPM_S)
        elif route.plan.action == _ALIGN_ACTION:
            acceleration=min(acceleration,_ALIGN_RPM_S)
        try:
            action = ActionExecution.admit(execution_id,route,now,self.history,self.model,
                unit*min(peak,self.limit),unit*acceleration,
                unit*self.cfg.deceleration_rpm_s)
            if route.plan.action == _ALIGN_ACTION:
                action.expires_at = min(action.expires_at,route.plan.valid_until)
            deadline=min(source_deadline,action.expires_at)
            if for_admission and earliest+reserve>=deadline:
                self._reject_write_window(route,now,earliest,deadline,"execution")
                return None
            return action
        except TimeoutError:
            self._admission_reason="execution_budget_expired"
        except ValueError:
            self._admission_reason="wheel_history_gap"
        return None

    def _resolve(self, now, force_hold_reason=None, *, dt=None, reacquire_ended_search=False):
        candidate,hazard=self._read(now,write_horizon=True)
        now=self.clock()
        if getattr(self.state,"alignment_bearing",None) is not None:
            self._note_alignment_bearing(now)
        if reacquire_ended_search:
            active = self.execution.route if self.execution is not None else None
            if (not hazard and not self.stop.is_set() and active is not None and candidate is not None
                    and self._reacquired_body_candidate(active, candidate, now)
                    and self._accept(candidate, now, dt=dt)):
                return self.execution, None
            force_hold_reason = "requested" if self.stop.is_set() else hazard or "loss_search_ended"
        # The priority path still outputs STOP. Consume its exact distance hold
        # so the normal writer can later prove standstill on measured feedback.
        if (force_hold_reason=="following_distance" and not hazard and not self.stop.is_set()
                and candidate is not None and candidate.plan.action=="hold"
                and candidate.plan.reason==force_hold_reason and self._accept(candidate,now)):
            return None,force_hold_reason
        hazard=force_hold_reason or ("requested" if self.stop.is_set() else hazard)
        if hazard:
            if candidate is not None:
                self._trace_candidate(candidate,now,hazard,"interlock")
            self._finish(hazard,now,barrier=hazard not in _ALIGN_SOFT_STOPS,hold_poll=True,
                         guard_stage='priority_stop' if force_hold_reason is not None else None)
            return None,hazard
        self._unstamped_hold=None
        accepted=self._accept(candidate,now,dt=dt)
        if not accepted and self.execution is not None:
            hazard=self._active_route_interlock(self.execution.route)
            if hazard:
                self._finish(hazard,self.clock(),barrier=hazard not in _ALIGN_SOFT_STOPS)
                return None,hazard
        return self.execution,None if self.execution is not None else self._admission_reason

    def _active_route_interlock(self, route):
        check=getattr(self.state,"active_route_interlock",None)
        return check(route) if callable(check) else None

    def _reacquired_body_candidate(self, active, candidate, now):
        from .live_body_follow import is_body_follow
        old, new = active.plan, candidate.plan
        if (old.search_anchor is None or old.action not in _SEARCH_ACTIONS
                or getattr(old, "exploration_token", None) is not None
                or not is_body_follow(candidate) or new.search_anchor is not None
                or new.action not in _ORDINARY_MANEUVERS or new.target_id != old.target_id
                or candidate.observation.camera_generation != active.observation.camera_generation
                or now >= new.valid_until):
            return False
        boundary = getattr(self.state, "execution_invalidation_at", None)
        ended = boundary("loss_search_ended", active) if callable(boundary) else None
        return (ended is not None and ended <= new.target_stamp <= now
                and self._active_route_interlock(candidate) is None)

    @staticmethod
    def _alignment_scale(plan):
        """Use the plan's calibrated pixel-to-angle scale for newer RGB."""
        error = getattr(plan,"bearing_error",None)
        angle = getattr(plan,"bearing_angle_rad",None)
        if (plan.distance_m != 0 or getattr(plan,"search_anchor",None) is not None
                or getattr(plan,"exploration_token",None) is not None
                or not isinstance(error,(int,float)) or not isinstance(angle,(int,float))
                or not math.isfinite(error) or not math.isfinite(angle)
                or not 0. < abs(error) <= .5 or not 0. < abs(angle) < math.pi / 2
                or error*angle <= 0 or angle*plan.angle_rad >= 0):
            return None
        scale = math.tan(angle)/error
        return scale if math.isfinite(scale) and scale>0 else None

    def _alignment_bearing(self, now):
        getter = getattr(self.state,"alignment_bearing",None)
        if not callable(getter):
            return None
        # The producer takes its own current clock while holding its lock. A
        # result arriving during the call is causal by the time it returns.
        bearing = getter(now)
        checked = self.clock()
        if (bearing is None or not 0 <= checked-bearing.exposure_s < _ALIGN_RGB_AGE_S
                or not bearing.exposure_s <= bearing.received_s <= checked
                or not math.isfinite(bearing.error_ratio) or abs(bearing.error_ratio) > .5):
            return None
        return bearing

    @staticmethod
    def _alignment_identity(bearing):
        return bearing.camera_generation,bearing.identity

    def _alignment_settled(self, now):
        if not self.history:
            return False
        stamp,left,right,valid = self.history[-1]
        return valid is True and 0 <= now-stamp <= .15 and max(abs(left),abs(right)) <= 1.

    def _note_alignment_bearing(self, now):
        bearing = self._alignment_bearing(now)
        if bearing is None:
            return
        identity = self._alignment_identity(bearing)
        if self._alignment is None or self._alignment.identity != identity:
            self._alignment = _AlignmentEpisode(identity,bearing.exposure_s)
        state = self._alignment
        if bearing.exposure_s < state.latest_exposure:
            return
        state.latest_exposure = bearing.exposure_s
        if abs(bearing.error_ratio) <= _ALIGN_STOP_RATIO:
            state.centered = True
            state.ramp_rpm = 0.
            if self._alignment_settled(self.clock()):
                state.started_at = None
        elif abs(bearing.error_ratio) >= _ALIGN_START_RATIO:
            state.centered = False

    def _alignment_window(self, action, bearing, now, *, begin=False):
        """Remaining measured yaw before the target band and episode limit."""
        route, state = action.route,self._alignment
        plan = route.plan
        scale = self._alignment_scale(plan)
        if (scale is None or bearing is None or state is None
                or self._alignment_identity(bearing) != state.identity
                or state.identity != (route.observation.camera_generation,plan.target_id)
                or bearing.exposure_s < max(state.latest_exposure,plan.target_stamp)
                or now >= plan.valid_until):
            return 0.,"alignment_source_unavailable"
        error = bearing.error_ratio
        if state.centered or abs(error) <= _ALIGN_STOP_RATIO:
            return 0.,"alignment_centered"
        side = math.copysign(1.,plan.angle_rad)
        if error*side >= 0:
            return 0.,"alignment_braking"
        if state.started_at is None or state.side != side:
            if (not begin or abs(error) < _ALIGN_START_RATIO or not self._alignment_settled(now)
                    or bearing.exposure_s <= state.started_exposure):
                return 0.,"direction_transition"
            state.started_at,state.started_exposure,state.side = now,bearing.exposure_s,side
            state.ramp_rpm = 0.
            state.exhausted = False
        if state.exhausted or now+_PAIR_ACCEPTANCE_PREVIEW_S >= state.started_at+_ALIGN_EPISODE_S:
            return 0.,"alignment_episode_limit"
        try:
            (_,_,yaw),(speed,rate) = motion_from_feedback(self.history,bearing.exposure_s,now,self.model)
            _,_,_,rotation = _integrate_feedback(self.history,state.started_at,now,self.model)
        except ValueError:
            return 0.,"wheel_history_gap"
        # Existing translational response must settle before pure yaw starts.
        if abs(speed) > self.model.circumference_m/60.:
            return 0.,"direction_transition"
        observed = (-math.atan(scale*error)-yaw)*side
        deadband = math.atan(scale*_ALIGN_STOP_RATIO)
        measured_peak = max(abs(self.history[-1][1]),abs(self.history[-1][2]))
        reaction = _BRAKE_REACTION_S+_PAIR_ACCEPTANCE_PREVIEW_S
        coast_time = reaction+measured_peak/(2*self.cfg.deceleration_rpm_s)
        remaining = _ALIGN_EPISODE_RAD-rotation-abs(rate)*coast_time
        minimum_rate = abs(self.model.motion(-side,side)[1])
        if remaining < minimum_rate*(reaction+1./(2*self.cfg.deceleration_rpm_s)):
            state.exhausted = True
            return 0.,"alignment_episode_limit"
        allowance = min(remaining,observed-deadband-max(0.,rate*side)*coast_time)
        if allowance <= 0.:
            return 0.,"alignment_braking"
        full = math.atan(scale*_ALIGN_FULL_RATIO)-deadband
        return min(allowance,full),None

    def _alignment_factor(self, action, now, dt, nominal_angular, peak):
        bearing = self._alignment_bearing(now)
        allowance,reason = self._alignment_window(action,bearing,self.clock(),begin=True)
        if reason:
            return 0.,reason
        state = self._alignment
        ramp_rate = min(self.cfg.acceleration_rpm_s,_ALIGN_RPM_S)
        state.ramp_rpm = min(peak,state.ramp_rpm+ramp_rate*dt)
        ramp_quantized = math.floor(state.ramp_rpm+1e-9)
        if not ramp_quantized:
            return 0.,"alignment_ramping"
        reaction = _BRAKE_REACTION_S+_PAIR_ACCEPTANCE_PREVIEW_S
        brake = self.cfg.deceleration_rpm_s
        per_rpm = abs(nominal_angular)/peak
        max_safe = _braking_peak(allowance,per_rpm,reaction,brake)
        if max_safe < 1.:
            return 0.,"alignment_braking"
        scale = self._alignment_scale(action.route.plan)
        span = math.atan(scale*_ALIGN_FULL_RATIO)-math.atan(scale*_ALIGN_STOP_RATIO)
        proportional = max(1.,peak*allowance/span)
        permitted = min(ramp_quantized,math.floor(max_safe),proportional)
        state.ramp_rpm = min(state.ramp_rpm,permitted+(state.ramp_rpm-ramp_quantized))
        return permitted/peak,None

    def _guard_alignment(self, action, now, pair, *, confirm=False):
        if action.route.plan.action != _ALIGN_ACTION:
            return
        speed,rate = self.model.motion(*pair)
        horizon = _BRAKE_REACTION_S+_PAIR_ACCEPTANCE_PREVIEW_S+max(map(abs,pair))/(2*self.cfg.deceleration_rpm_s)
        if abs(speed)>.005 or rate*action.route.plan.angle_rad <= 0:
            self._cancel("new_action_revoked_pair")
        interlock = getattr(self.state,"alignment_bearing_interlock",None) if confirm else None
        for _ in range(2 if callable(interlock) else 1):
            bearing = self._alignment_bearing(now)
            allowance,reason = self._alignment_window(action,bearing,self.clock())
            if reason:
                self._cancel(reason if reason in _ALIGN_SOFT_STOPS else "new_action_revoked_pair")
            if abs(rate)*horizon>allowance+1.e-8:
                self._cancel("alignment_braking")
            if not callable(interlock):
                return
            fault = interlock(self.clock(),bearing)
            if fault is None:
                return
            if fault != "alignment_bearing_superseded":
                self._cancel("new_action_revoked_pair")
        self._cancel("new_action_revoked_pair")

    def urgent_stop_reason(self, now):
        """Observe a real veto before a due feedback read; never admit motion."""
        active = self.execution
        snapshot = getattr(self.state, "feedback_priority_snapshot", None) if active is not None else None
        def read(checked):
            if callable(snapshot):
                return snapshot(checked, active.route if active else None)
            return self._read(checked)
        def hold(candidate, checked):
            if (candidate is not None and candidate.plan.action=="hold"
                    and self._hold_requests_stop(candidate)
                    and candidate_key(candidate) not in self._seen_candidates
                    and self._fresh_candidate(candidate, checked)
                    and (self._last_admitted_route is None
                         or source_not_older(candidate,self._last_admitted_route))):
                return candidate.plan.reason
            return None
        candidate,hazard=read(now)
        if self.stop.is_set() or hazard:
            return "requested" if self.stop.is_set() else hazard
        reason=hold(candidate,self.clock())
        if not reason and active is not None and self.last_pair and any(self.last_pair):
            if not callable(snapshot):
                reason=self._active_route_interlock(active.route)
            if not reason:
                reason=self._latest_check(active.route,self.clock(),self.last_pair)
        if reason:
            return reason
        candidate,hazard=read(self.clock())
        reason=hazard or hold(candidate,self.clock())
        if reason or not callable(snapshot) or active.route.plan.action!=_ALIGN_ACTION:
            return reason
        # Alignment uses its own current identity/IR/gesture authority. A
        # veto may have arrived during the sweep, or a newer bearing may
        # already show the car has reached its angular target.
        confirm=getattr(self.state,"alignment_bearing_interlock",None)
        for _ in range(2):
            bearing=self._alignment_bearing(self.clock())
            reason=confirm(self.clock(),bearing) if callable(confirm) else None
            if reason!="alignment_bearing_superseded":
                return reason or self._alignment_window(active,bearing,self.clock())[1]
        return reason

    def _pair_motion_bounds(self, pair):
        # Either wheel may still reflect its measured speed or the previous
        # acknowledged target. Right accepts first, so cover mixed pairs.
        measured = self.history[-1][1:3]
        prior = self.last_pair or (0,0)
        left, right = ((min(values),max(values)) for values in zip(measured,prior,pair))
        wheels = dict.fromkeys((measured,prior,pair,*((l,r) for l in left for r in right)))
        motion = tuple((*self.model.motion(l,r),max(abs(l),abs(r))) for l,r in wheels)
        # The wheel model is monotone in sum (linear) and difference (yaw).
        linear, angular, _ = zip(*motion)
        return _PairMotionBounds((min(linear),max(linear)),(min(angular),max(angular)),
                                 max(map(abs,left+right)),motion)

    def _preview_braking(self, action, bounds):
        speed = max(map(abs,bounds.linear))
        yaw_rate = max(map(abs,bounds.angular))
        remaining = action.remaining(additional_distance=speed*_PAIR_ACCEPTANCE_PREVIEW_S,
                                     additional_angle=yaw_rate*_PAIR_ACCEPTANCE_PREVIEW_S)
        horizon = braking_horizon(bounds.peak_rpm,self.cfg.deceleration_rpm_s)
        plan = action.route.plan
        if not plan.distance_m:
            return remaining,yaw_rate*horizon
        if abs(plan.angle_rad)>1e-9:
            speed = max(speed,yaw_rate*abs(plan.distance_m/plan.angle_rad))
        return remaining,speed*horizon

    def _preview_sweep(self, route, pose, bounds):
        # Sweep a reference arc with clearance for any velocity in the wheel
        # envelope during submission. After submission check the modeled
        # stops for the distinct wheel states with the projected pose error.
        window = _PAIR_ACCEPTANCE_PREVIEW_S
        brake_rpm_s = self.cfg.deceleration_rpm_s
        if len(bounds.stopping_motions)==1:
            v,w,peak = bounds.stopping_motions[0]
            return local_sweep(route,pose,v,w,window+braking_horizon(peak,brake_rpm_s),
                               sweep='pair_preview')
        v = sum(bounds.linear)/2
        w = sum(bounds.angular)/2
        linear_error = (bounds.linear[1]-bounds.linear[0])/2
        angular_error = (bounds.angular[1]-bounds.angular[0])/2
        yaw_error = angular_error*window
        position_error = window*(linear_error+abs(v)*yaw_error/2)
        transit_clearance = position_error+MEASURED_BODY.radius*yaw_error
        obstacle = local_sweep(route,pose,v,w,window,clearance=transit_clearance,sweep='pair_transition')
        if obstacle:
            return obstacle
        projected = Segment(v*window,w*window).advance(Pose(*pose))
        projected_pose = (projected.x,projected.y,projected.yaw)
        for speed, yaw_rate, peak in bounds.stopping_motions:
            horizon = braking_horizon(peak,brake_rpm_s)
            # A heading error also rotates the centerline of the braking arc.
            clearance = transit_clearance+abs(speed)*horizon*yaw_error
            obstacle = local_sweep(route,projected_pose,speed,yaw_rate,horizon,clearance=clearance,
                                   sweep='pair_preview')
            if obstacle:
                return obstacle
        return None

    def _ease_following_pair(self, route, now, desired, factor, linear, angular, peak):
        before=tuple(round(value*factor) for value in desired)
        if not getattr(route.plan,"direct_target_translation",False) or not any(before):
            return before,False
        source=getattr(self.state,"follow_distance_evidence",None)
        evidence=source(route,now,self.history) if source is not None else None
        previous=self._follow_easing_limit
        same_action=previous is not None and previous[0] is self.execution
        retained=evidence is None
        if evidence is None:
            if not same_action:
                return before,False
            # A missing result cannot release an already applied ceiling.
            # The old measurement has no new authority and no new lifetime.
            _,cap,evidence,reaction=previous
        else:
            # Bound the nose camera's path speed, including yaw at its offset.
            # Reserve the source's observed delivery delay for the next range.
            unit=(abs(linear)+evidence.camera_offset_m*abs(angular))/peak
            delay=evidence.published_s-evidence.exposure_s
            reaction=_BRAKE_REACTION_S+_PAIR_ACCEPTANCE_PREVIEW_S+delay
            cap=_braking_peak(evidence.remaining_m,unit,reaction,self.cfg.deceleration_rpm_s)
        bounded=min(factor,math.floor(cap+1e-9)/peak)
        after=tuple(round(value*bounded) for value in desired)
        if not retained and self.execution is not None and (same_action or after!=before):
            self._follow_easing_limit=self.execution,cap,evidence,reaction
        if after == before:
            return before,False
        self.log.emit("attue_follow_distance_easing",t=now,cap=route.plan.cap,target_cap=evidence.cap,
            owner=route.plan.target_id,retained_ceiling=retained,
            distance_m=evidence.distance_m,remaining_m=evidence.remaining_m,
            range_exposure=evidence.exposure_s,range_published=evidence.published_s,
            reaction_s=reaction,peak_cap_rpm=cap,unlimited_pair=before,limited_pair=after)
        return after,True

    def motion(self, route, now, dt):
        if self.execution is None or self.execution.revision!=candidate_key(route):
            self._accept(route,now)
        action=self.execution
        if action is None or action.revision!=candidate_key(route):
            return (0,0),self._admission_reason or "route_expired"
        timeout_reason = "direction_transition_replan" if action.waiting_for_direction else "execution_timeout"
        if now>=action.expires_at:
            return (0,0),timeout_reason
        try:
            pose,(v0,w0),remaining=action.progress(self.history,now,self.model)
        except ValueError:
            return (0,0),"wheel_history_gap"
        if remaining<=0:
            # Reverse coasting consumes swept-space allowance even when the
            # intended arc never started. Retire it and plan from new evidence.
            return (0,0),"direction_transition_replan" if action.waiting_for_direction else "segment_complete"
        if now+_PAIR_ACCEPTANCE_PREVIEW_S>=action.expires_at:
            return (0,0),timeout_reason
        p=action.route.plan
        d,a=p.distance_m,p.angle_rad
        desired,u,omega,peak=self._nominal(p)
        if peak==0:
            return (0,0),"segment_complete"
        brake=self.cfg.deceleration_rpm_s
        reaction=_BRAKE_REACTION_S
        unit=abs(u if d else omega)/peak
        speed_limit=_braking_peak(remaining,unit,reaction,brake)
        old=self.last_pair or (0,0)
        if any(x*y<0 and abs(y)>1 for x,y in zip(desired,self.history[-1][1:3])):
            action.waiting_for_direction = (p.action in _ORDINARY_MANEUVERS
                                            and getattr(p, "exploration_token", None) is None)
            self._search_ramp=None
            if self._alignment is not None:
                self._alignment.ramp_rpm = 0.
            return (0,0),"direction_transition"
        action.waiting_for_direction = False
        search = p.action in _SEARCH_ACTIONS and not d
        align = p.action == _ALIGN_ACTION and not d
        if align:
            self._search_ramp=None
            limited,reason = self._alignment_factor(action,now,dt,omega,peak)
            if reason:
                return (0,0),reason
            per_side=(limited,)
        elif search:
            if self._alignment is not None:
                self._alignment.ramp_rpm = 0.
            episode = (p.epoch,p.target_id,p.search_anchor,a>0)
            ramp = self._search_ramp[1] if self._search_ramp and self._search_ramp[0]==episode else 0.
            ramp = min(peak,ramp+min(self.cfg.acceleration_rpm_s,_SEARCH_START_RPM_S)*dt)
            self._search_ramp=(episode,ramp)
            quantized=math.floor(ramp+1e-9)
            if not quantized:
                return (0,0),"search_ramping"
            per_side=(quantized/peak,)
        else:
            # Search wheel RPM is differential yaw. It must not seed the
            # forward acceleration when the target reappears.
            acceleration_base=old
            if d and (self._search_ramp is not None or self._last_pair_was_alignment):
                base_rpm=sum(old)/2
                acceleration_base=(base_rpm,base_rpm)
            self._search_ramp=None
            if self._alignment is not None:
                self._alignment.ramp_rpm = 0.
            per_tick=self.cfg.acceleration_rpm_s*dt
            per_side=[(abs(last)+per_tick)/abs(want) for last,want in zip(acceleration_base,desired) if want]
        factor=min(1.,self.limit/peak,speed_limit/peak,*per_side)
        pair,eased=self._ease_following_pair(action.route,now,desired,factor,u,omega,peak)
        if not any(pair):
            if eased:
                reason=self._latest_check(action.route,self.clock(),pair)
                return (0,0),reason or "following_speed_braking"
            return (0,0),"segment_complete"
        projected,required=self._preview_braking(action,self._pair_motion_bounds(old))
        if projected<=0 or required>projected+1e-8:
            return (0,0),"feedback_braking"
        while any(pair):
            projected,required=self._preview_braking(action,self._pair_motion_bounds(pair))
            if projected>0 and required<=projected+1e-8:
                break
            # Reduce the requested peak by one RPM and preserve the nominal
            # wheel ratio before quantization. Short actions can still crawl.
            factor=(max(map(abs,pair))-1)/peak
            pair=tuple(round(value*factor) for value in desired)
        if not any(pair):
            return (0,0),"segment_end_braking"
        if search:
            # A braking-limited command lowers the ramp's baseline but preserves
            # the fractional RPM so a short control cycle cannot end a scan.
            self._search_ramp=(episode,min(ramp,max(map(abs,pair))+(ramp-quantized)))
        elif align:
            state=self._alignment
            state.ramp_rpm = min(state.ramp_rpm,max(map(abs,pair))+(state.ramp_rpm%1.))
        v,w=self.model.motion(*pair)
        horizon=braking_horizon(max(map(abs,pair)),brake)
        if abs(v if d else w)*horizon>remaining+1e-8:
            return (0,0),"segment_end_braking"
        l0,r0=self.history[-1][1:3]
        if max(abs(l0),abs(r0))>1:
            previous_horizon=braking_horizon(max(abs(l0),abs(r0)),brake)
            if abs(v0 if d else w0)*previous_horizon>remaining+1e-8:
                return (0,0),"feedback_braking"
            obstacle=local_sweep(action.route,pose,v0,w0,previous_horizon,sweep='actual_braking')
            if obstacle: return (0,0),obstacle
        obstacle=local_sweep(action.route,pose,v,w,horizon)
        if not obstacle:
            obstacle=self._latest_check(action.route,self.clock(),pair)
        return ((0,0),obstacle) if obstacle else (pair,p.action)

    def compatible_pair(self, route, now, pair, *, action=None):
        return self._pair_incompatibility(route,now,pair,action=action) is None

    def _pair_incompatibility(self, route, now, pair, *, action=None):
        incompatible='execution_budget_or_sweep_revoked_pair'
        if not pair or not any(pair) or route.plan.action=="hold":
            return incompatible
        if action is None:
            if self.execution is not None and self.execution.revision==candidate_key(route):
                action=self.execution
            elif self._fresh_candidate(route, now):
                action=self._prepare(route,now)
            else:
                return incompatible
        if action is None:
            return incompatible
        if now>=action.expires_at:
            return incompatible
        try:
            pose,(v0,w0),remaining=action.progress(self.history,now,self.model)
        except ValueError:
            return incompatible
        p=route.plan
        v,w=self.model.motion(*pair)
        horizon=braking_horizon(max(map(abs,pair)),self.cfg.deceleration_rpm_s)
        if p.distance_m:
            if v*p.distance_m<=0 or p.angle_rad*w<0 or abs(v)*horizon>remaining+1e-8:
                return incompatible
            expected=Segment(v*horizon,v*horizon*p.angle_rad/p.distance_m).advance(Pose(0.,0.,0.))
            actual=Segment(v*horizon,w*horizon).advance(Pose(0.,0.,0.))
            deviation=math.hypot(actual.x-expected.x,actual.y-expected.y)+MEASURED_BODY.radius*abs(
                math.remainder(actual.yaw-expected.yaw,2*math.pi))
            if deviation>route.observation.resolution+1e-9:
                return incompatible
        elif abs(v)>.005 or w*p.angle_rad<=0 or abs(w)*horizon>remaining+1e-8:
            return incompatible
        l0,r0=self.history[-1][1:3]
        if max(abs(l0),abs(r0))>1:
            actual_horizon=braking_horizon(max(abs(l0),abs(r0)),self.cfg.deceleration_rpm_s)
            if abs(v0 if p.distance_m else w0)*actual_horizon>remaining+1e-8:
                return incompatible
            obstacle=local_sweep(route,pose,v0,w0,actual_horizon,sweep='actual_braking')
            if obstacle:
                return obstacle
        return local_sweep(route,pose,v,w,horizon)

    def _cancel(self, reason, *, detail=None, guard_stage=None):
        soft_alignment = reason in _ALIGN_SOFT_STOPS
        self._finish(reason,self.clock(),barrier=not soft_alignment,guard_stage=guard_stage)
        exc=self.cancel_error("new_action_revoked_pair" if soft_alignment else str(reason))
        exc.decision_detail=detail or str(reason)
        raise exc

    def _guard_candidate(self, action, candidate, now, pair, *, pair_started=False):
        if (candidate is not None and candidate_key(candidate)!=action.revision
                and candidate_key(candidate) not in self._seen_candidates
                and source_not_older(candidate,action.route)
                and self._fresh_candidate(candidate, now)
                and (candidate.plan.action=="hold"
                     or abs(candidate.plan.distance_m)+abs(candidate.plan.angle_rad)>1e-9)):
            if candidate.plan.action=="hold":
                if self._hold_requests_stop(candidate):
                    self._cancel("new_action_revoked_pair")
            old,new=action.route.plan,candidate.plan
            if not (old.epoch==new.epoch and old.target_id==new.target_id
                    and action.route.observation.camera_generation==candidate.observation.camera_generation
                    and getattr(old,'search_anchor',None)==getattr(new,'search_anchor',None)
                    and getattr(old,'exploration_token',None)==getattr(new,'exploration_token',None)
                    and old.action!=_ALIGN_ACTION and new.action!=_ALIGN_ACTION):
                prepared=self._prepare(candidate,now,for_admission=not pair_started)
                if prepared is not None and not same_direction(action.route,candidate):
                    self._cancel('new_action_revoked_pair')
                return
            # The newer route's direction and allowance are not the current
            # transaction's direction or allowance. Its map can still prove
            # that the current actual/commanded sweep is unsafe.
            try:
                pose,actual=motion_from_feedback(self.history,new.map_stamp,now,self.model)
            except ValueError:
                return  # Independent original/latest checks still run.
            brake=self.cfg.deceleration_rpm_s
            peak=max(map(abs,self.history[-1][1:3]))
            obstacle=local_sweep(candidate,pose,*actual,braking_horizon(peak,brake),
                                  sweep='actual_braking') if peak>1 else None
            if not obstacle:
                obstacle=local_sweep(candidate,pose,*self.model.motion(*pair),
                                     braking_horizon(max(map(abs,pair)),brake))
            if obstacle and obstacle!='no_current_depth_evidence':
                stage='after_first_speed' if pair_started else 'before_first_speed'
                self._trace_sweep(candidate,obstacle,'compatibility',now=now,guard_stage=stage)
                self._cancel("new_map_revoked_pair")

    def guard(self, intent, *, pair_start=False):
        now=self.clock()
        action=self.pending_execution
        pair_started=not pair_start and self._pair_guard_passed is not False
        candidate,hazard=self._read(now,pair_started=pair_started)
        if not hazard and action is not None:
            hazard=self._active_route_interlock(action.route)
        now=self.clock()
        if (self.stop.is_set() or hazard or action is None or self.execution is not action
                or self.pending is not action.route or intent.sequence!=self.sequence
                or not intent.issued_at<=now<intent.expires_at
                or pair_start and intent.expires_at-now<_PAIR_FEEDBACK_RESERVE_S):
            detail=("operator_stop" if self.stop.is_set() else "transaction_window" if
                    not intent.issued_at<=now<intent.expires_at or pair_start and
                    intent.expires_at-now<_PAIR_FEEDBACK_RESERVE_S else "execution_changed")
            self._cancel(hazard or "execution_changed_or_transaction_expired",detail=hazard or detail)
        if pair_start or not pair_started:
            # BoardMotor first calls the ordinary guard after prepare/arm,
            # then the pair guard; don't wait for the second callback to ask
            # for feedback if the first already sees the reserve consumed.
            self._reserve_feedback_for_pair(now)
        pair=(intent.left_rpm,intent.right_rpm)
        self._guard_candidate(action,candidate,now,pair,pair_started=pair_started)
        self._guard_alignment(action,now,pair)
        if pair_start:
            self._reserve_feedback_for_pair(self.clock())
        guard_stage='after_first_speed' if pair_started else 'before_first_speed'
        obstacle=self._pair_incompatibility(action.route,now,pair,action=action)
        if obstacle:
            reason='execution_budget_or_sweep_revoked_pair'
            if hasattr(obstacle,'witness'):
                reason=SweepVeto(reason,witness=obstacle.witness)
            self._cancel(reason,guard_stage=guard_stage)
        hazard=self._latest_check(action.route,self.clock(),pair)
        if hazard:
            self._cancel(hazard,guard_stage=guard_stage)
        if pair_start:
            projected_at=self.clock()
            self._reserve_feedback_for_pair(projected_at)
            try:
                pose,_=motion_from_feedback(self.history,action.route.plan.map_stamp,projected_at,self.model)
            except ValueError:
                self._cancel("wheel_history_gap")
            bounds=self._pair_motion_bounds(pair)
            obstacle=self._preview_sweep(action.route,pose,bounds)
            if obstacle:
                reason="execution_pair_preview_"+obstacle
                if hasattr(obstacle,'witness'):
                    reason=SweepVeto(reason,witness=obstacle.witness)
                self._cancel(reason,guard_stage=guard_stage)
        # A pause, IR latch or a newly committed STOP can arrive while the
        # geometry callback runs. Re-read that authority before either side.
        candidate,hazard=self._read(self.clock(),pair_started=pair_started)
        if not hazard and self.execution is action:
            hazard=self._active_route_interlock(action.route)
        now=self.clock()
        if self.stop.is_set() or hazard or self.execution is not action:
            self._cancel(hazard or "execution_changed_or_transaction_expired",
                         detail=hazard or ("operator_stop" if self.stop.is_set() else "execution_changed"))
        self._guard_candidate(action,candidate,now,pair,pair_started=pair_started)
        now=self.clock()
        if (pair_start and self.last_pair == (0,0)
                and action.route.plan.reason == "fresh_route_after_following_distance"
                and now >= action.route.plan.valid_until):
            self._cancel("following_distance_view_expired")
        if (not intent.issued_at<=now<intent.expires_at
                or pair_start and now+_PAIR_ACCEPTANCE_PREVIEW_S>=min(intent.expires_at,action.expires_at)
                or now>=action.expires_at):
            self._cancel("execution_changed_or_transaction_expired",detail=("pair_window" if
                pair_start and now<min(intent.expires_at,action.expires_at) else "lease_elapsed"))
        if pair_start:
            self._reserve_feedback_for_pair(now)
        # Latest feedback must still be fresh after checks or a blocking callback.
        try:
            _,(v0,w0),remaining=action.progress(self.history,now,self.model)
        except ValueError:
            self._cancel("wheel_history_gap")
        v,w=self.model.motion(*pair)
        braking=self.cfg.deceleration_rpm_s
        horizon=braking_horizon(max(map(abs,pair)),braking)
        actual_peak=max(abs(self.history[-1][1]),abs(self.history[-1][2]))
        actual_horizon=braking_horizon(actual_peak,braking)
        if (remaining<=0 or abs(v if action.route.plan.distance_m else w)*horizon>remaining+1e-8
                or actual_peak>1 and abs(v0 if action.route.plan.distance_m else w0)*actual_horizon>remaining+1e-8):
            self._cancel("execution_braking_budget")
        if pair_start:
            projected,required=self._preview_braking(action,bounds)
            if projected<=0 or required>projected+1e-8:
                self.log.emit("attue_pair_preview_veto",sequence=intent.sequence,
                    execution_id=action.execution_id,cap=action.route.plan.cap,t=now,
                    feedback_at=self.history[-1][0],preview_seconds=_PAIR_ACCEPTANCE_PREVIEW_S,
                    current_remaining=remaining,projected_remaining=projected,required_braking=required)
                self._cancel("execution_pair_preview_braking")
        self._guard_alignment(action,self.clock(),pair,confirm=True)
        checked=now
        if action.route.plan.action == _ALIGN_ACTION:
            # The last immutable RGB check can briefly wait on a publisher.
            checked = self.clock()
            lease = min(intent.expires_at,action.expires_at)
            if checked >= lease or pair_start and checked+_PAIR_ACCEPTANCE_PREVIEW_S >= lease:
                self._cancel("execution_changed_or_transaction_expired",detail=("alignment_pair_window"
                    if pair_start and checked<lease else "alignment_lease_elapsed"))
            if pair_start:
                self._reserve_feedback_for_pair(checked)
            elif checked-self.history[-1][0] > .15+1e-9:
                self._cancel("wheel_history_gap")
        if pair_start:
            # Record the last checked clock, not another check or a lease.
            # Attach it only after this write obtains its real receipt.
            self._reserve_feedback_for_pair(self.clock())
            self._pair_verified_at=checked

    def _pace_after_speed_attempt(self, started, completed, receipt):
        """Use a bound on the first SPEED transmission, not the earlier tick."""
        boundary=completed
        verified_pair = False
        self.last_pair_wire_s = None
        if (isinstance(receipt,dict) and receipt.get("dispatched") is True
                and receipt.get("acknowledged") is True and receipt.get("kind")=="speed"):
            transactions=receipt.get("transactions")
            for index, row in enumerate(transactions if isinstance(transactions,(tuple,list)) else ()):
                if (not isinstance(row,dict) or row.get("function")!="0x10"
                        or row.get("register") not in ("0x0041","0x0045")):
                    continue
                # A validated first response is later than the request on the
                # wire. This is less restrictive than waiting 50 ms after the
                # entire pair, without undercounting a delayed first send.
                stamp,rx=row.get("started"),row.get("first_rx_ms")
                if (row.get("stage")=="complete" and not row.get("rx_uncertain")
                        and isinstance(stamp,(int,float)) and isinstance(rx,(int,float))
                        and math.isfinite(stamp) and math.isfinite(rx)
                        and started<=stamp<=stamp+rx/1000.<=completed):
                    boundary=stamp+rx/1000.
                    # The last verified pair contains the real delay between
                    # registers as well as their ACKs. Reserve that measured
                    # cost for subsequent writes; host stalls remain unbounded.
                    self._recent_speed_span=(completed,min(_PAIR_ACCEPTANCE_PREVIEW_S,
                        max(FEEDBACK_SLOT_GUARD_S,completed-stamp)))
                    self.last_speed_pair_duration_s = completed-stamp
                    # Only a trace with both SPEED registers can establish the
                    # historical cost of a complete pair. A partial trace still
                    # provides the existing conservative last-attempt estimate.
                    other = "0x0045" if row["register"] == "0x0041" else "0x0041"
                    companion = next((t for t in transactions[index+1:] if
                        isinstance(t, dict) and t.get("function") == "0x10"
                        and t.get("register") == other and t.get("stage") == "complete"
                        and not t.get("rx_uncertain") and isinstance(t.get("started"), (float, int))
                        and boundary <= t["started"] <= completed), None)
                    verified_pair = companion is not None
                    if verified_pair:
                        times = row.get("elapsed_ms"), companion.get("elapsed_ms")
                        if all(isinstance(t, (int, float)) and math.isfinite(t) and t > 0 for t in times):
                            self.last_pair_wire_s = sum(times) / 1000.
                        self._paired_write_samples.append((completed, completed-stamp))
                break
        if not verified_pair:
            self._paired_write_samples.clear()
        self.speed_pair_not_before=max(self.speed_pair_not_before,boundary+SPEED_PAIR_MIN_INTERVAL_S)

    def _rate_limit_hold_veto(self, route, action, now):
        """Pacing cannot preserve an old pair that the current route disallows."""
        previous=self.last_pair
        if not previous or not any(previous):
            return None
        reason=self.urgent_stop_reason(now)
        if reason:
            return reason
        obstacle=self._pair_incompatibility(route,self.clock(),previous,action=action)
        if obstacle:
            reason='speed_pair_rate_limit_unsafe_hold'
            return SweepVeto(reason,witness=obstacle.witness) if hasattr(obstacle,'witness') else reason
        easing=self._follow_easing_limit
        if easing is not None and easing[0] is action and max(map(abs,previous))>easing[1]+1e-9:
            return "following_speed_braking"
        if route.plan.action==_ALIGN_ACTION:
            # A slower new alignment proposal does not make the old angular
            # speed safe near the freshly observed centering boundary.
            bearing=self._alignment_bearing(self.clock())
            allowance,reason=self._alignment_window(action,bearing,self.clock())
            if reason:
                return reason
            _,rate=self.model.motion(*previous)
            horizon=(_BRAKE_REACTION_S+_PAIR_ACCEPTANCE_PREVIEW_S
                     +max(map(abs,previous))/(2*self.cfg.deceleration_rpm_s))
            if abs(rate)*horizon>allowance+1e-8:
                return "alignment_braking"
        return None

    def tick(self, *, force_hold_reason=None, reserve_feedback=False, reacquire_ended_search=False):
        now=self.clock()
        if self._motor_recovery_hold:
            raise RuntimeError('normal control invoked during motor recovery')
        dt=.05 if self.last_tick is None else min(.10,max(0.,now-self.last_tick))
        self.last_tick=now
        self._replacement_pair=None
        action,reason=self._resolve(now,force_hold_reason,dt=dt,reacquire_ended_search=reacquire_ended_search)
        previous_hazard=self.last_hazard
        self.last_hazard=reason
        pair=(0,0)
        route=action.route if action else None
        if not reason and action is not None:
            if self._replacement_pair is not None and self._replacement_pair[0] is action:
                _,pair,reason=self._replacement_pair
            else:
                pair,reason=self.motion(route,self.clock(),dt)
        reason=reason or "awaiting_route"
        now=self.clock()
        # Compare at the monotonic clock's precision: 10.05+.05 and 10.10
        # can differ by one float step despite representing the same instant.
        deferred=any(pair) and now<math.nextafter(self.speed_pair_not_before,-math.inf)
        if deferred:
            veto=self._rate_limit_hold_veto(route,action,now)
            now=self.clock()
            if veto:
                pair,reason,deferred=(0,0),veto,False
        # The new action gets a real receipt even if its first RPM pair equals
        # the previous one; a software handoff isn't a new hardware ACK.
        refresh_replacement=any(pair) and (self._replacement_pair is not None or reacquire_ended_search)
        if not any(pair) and action is not None and reason not in (
                "direction_transition","search_ramping","alignment_ramping","following_speed_braking"):
            self._finish(reason,now,barrier=reason not in ("segment_complete","execution_timeout",
                "segment_end_braking","feedback_braking",*_ALIGN_SOFT_STOPS))
        self._write_pair(pair, reason, now, action, route, deferred=deferred,
                         reserve_feedback=reserve_feedback, force_hold_reason=force_hold_reason,
                         previous_hazard=previous_hazard, refresh_replacement=refresh_replacement)

    def _write_pair(self, pair, reason, now, action, route, *, deferred, reserve_feedback,
                    force_hold_reason, previous_hazard, refresh_replacement=False, plan=None,
                    settled_stop=False):
        """Single acknowledged wheel writer shared by the route and comparison controllers."""
        plan = plan if plan is not None else (route.plan if route else None)
        self.sequence+=1
        self.log.emit("attue_tick",t=now,sequence=self.sequence,cap=plan.cap if route else None,
            execution_id=action.execution_id if action else None,
            execution_expires_at=action.expires_at if action else None,
            left_rpm=pair[0],right_rpm=pair[1],reason=reason)
        timing = any(pair) and getattr(self, "_speed_checks", None) is not None
        if timing:
            self._tick_logged_at = self.clock()
        repeat_s = .50 if settled_stop and not any(pair) else PAIR_REFRESH_S
        if pair==self.last_pair and now-self.last_write<repeat_s and not refresh_replacement:
            return
        if (reserve_feedback and pair==(0,0) and pair==self.last_pair and force_hold_reason is None
                and reason==previous_hazard
                and self.history and self.history[-1][1:]==(0.,0.,True)
                and (self._following_hold is None or self._following_hold.acknowledged_at is not None)
                and now+self.feedback_slot_guard_s>=self.feedback_slot_at):
            # A STOP was already acknowledged and both wheels measured zero.
            # An initial STOP, a priority stop or a coasting wheel still writes now.
            self._reserve_feedback_for_pair(now)
        if deferred:
            self.log.emit("attue_speed_pair_rate_limited",sequence=self.sequence,t=now,
                not_before=self.speed_pair_not_before,requested_rpm=pair,retained_rpm=self.last_pair)
            return
        # This transaction lease is not an observation validity extension.
        deadline=now+.3
        self.pending=route
        self.pending_execution=action if any(pair) else None
        behavior="SEARCH" if (not any(pair) or plan.action in ("search_left","search_right")
            or getattr(plan,"exploration_token",None) is not None) else "FOLLOW"
        intent=self.intent_type(self.sequence,behavior,
            int(plan.target_id[0]) if any(pair) else 0,*pair,now,deadline,reason,
            capture_id=plan.cap if route else 0,depth_timestamp=plan.map_stamp if route else 0.,
            stop=not any(pair))
        try:
            if intent.stop:
                receipt=self.motor.write(intent)
            else:
                attempted_at=self.clock()
                self._pair_guard_passed=False
                receipt=None
                before_wire=False
                try:
                    if reserve_feedback:
                        self._reserve_feedback_for_pair(self.clock())
                    if self.motion_attempted is not None:
                        self.motion_attempted()
                    if timing:
                        self._driver_entered_at = self.clock()
                    receipt=self.motor.write(intent)
                except self.cancel_error as exc:
                    # The existing feedback-reserve deferral is proven to run
                    # before either SPEED write; it does not spend a wire slot.
                    before_wire=(getattr(exc,"feedback_refresh_required",False) is True
                                 or getattr(exc,"before_first_speed",False) is True) and not getattr(exc,"partial",False)
                    raise
                finally:
                    if not before_wire:
                        self._pace_after_speed_attempt(attempted_at,self.clock(),receipt)
            if not receipt or not receipt.get("acknowledged"):
                if any(pair): raise RuntimeError("paired speed write was not acknowledged")
                if self.last_pair!=(0,0): raise RuntimeError("initial STOP was not acknowledged")
                return
            self.last_pair,self.last_write=pair,self.clock()
            self._last_pair_was_alignment = bool(any(pair) and plan.action == _ALIGN_ACTION)
            hold = self._following_hold
            if (hold is not None and reason == "following_distance" and intent.stop
                    and receipt.get("kind") == "stop" and receipt.get("dispatched") is True):
                completed = receipt.get("completed_at")
                if isinstance(completed,(int,float)) and now <= completed <= self.last_write:
                    self._following_hold=replace(hold,acknowledged_at=completed)
            self.log.emit("attue_write",sequence=self.sequence,left_rpm=pair[0],right_rpm=pair[1],
                          execution_id=action.execution_id if action else None,
                          pair_verified_at=self._pair_verified_at,receipt=receipt)
        finally:
            self.pending=self.pending_execution=None
            self._pair_guard_passed=None
            self._pair_verified_at=None
