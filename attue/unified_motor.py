"""Clocked route consumer on the existing single, acknowledged board motor link."""
from collections import deque
from dataclasses import dataclass, replace
from types import SimpleNamespace
import math
import time

from .live_control import CONTROL_PERIOD_S, PAIR_REFRESH_S, RECENT_PAIR_HOLD_S, Executor
from .planner import Pose
from .swept_geometry import BRAKE_REACTION_S
from .unified_continuation import LATE_FEEDBACK_HOLD_S, RouteProgress
from .unified_execution import GlobalRoute, RouteFollower, _route_legs


_PAIR_HISTORY_SPAN_S = 12.


@dataclass(frozen=True)
class _StopReceipt:
    owner: tuple
    since: float
    last_ack_at: float


@dataclass(frozen=True)
class _TransitionRead:
    previous_sample: float
    start_by: float
    ack_by: float


@dataclass(frozen=True)
class _WheelSnapshot:
    stamp: float
    scope: tuple | None
    last_write: float
    pair: tuple | None
    acknowledged_route: GlobalRoute | None
    progress: RouteProgress | None


class UnifiedExecutor(Executor):
    def __init__(self, *args, forward_cruise_rpm=None, forward_follow_accel_scale=1., **kwargs):
        super().__init__(*args, **kwargs)
        if forward_cruise_rpm is not None:
            forward_cruise_rpm = min(forward_cruise_rpm, self.cfg.max_rpm, self.model.max_rpm,
                                     kwargs.get("pilot_rpm", math.inf))
        self._straight_cruise_deadline = getattr(self.state.routes, "straight_cruise_deadline", None)
        if self._straight_cruise_deadline is not None:
            self.state.routes.straight_cruise_enabled = (forward_cruise_rpm or 0.) > self.limit
        self.follower = RouteFollower(self.model, max_rpm=self.limit,
                                      forward_cruise_rpm=forward_cruise_rpm,
                                      straight_cruise_deadline=self._straight_cruise_deadline,
                                      forward_follow_pace=getattr(self.state.routes, "forward_follow_pace", None),
                                      accel_rpm_s=self.cfg.acceleration_rpm_s,
                                      forward_follow_accel_scale=forward_follow_accel_scale,
                                      brake_rpm_s=self.cfg.deceleration_rpm_s,
                                      gap_pose_error=getattr(getattr(self.state, "world", None),
                                                             "gap_pose_error", None))
        self._pending_command = None
        self._last_command = None
        self._acknowledged_route = None
        self._acknowledged_update_until = -math.inf
        self._equivalent_offer_until = None
        self._acknowledged_leg = None
        self._wheel_snapshot = None
        self._wheel_gap = None
        self._stop_receipt = None
        self.delayed_feedback_rejection = None
        self._startup_write_window = None
        self._bounded_start_until = None
        self._transition_read = None
        self.paced_transition_at = None
        self._deceleration_support = None
        backend = getattr(self.motor, "backend", None)
        if hasattr(backend, "speed_pair_deadline"):
            backend.speed_pair_deadline = lambda: self._bounded_start_until
        self._speed_checks = None
        self._first_reservation_at = None
        self._recent_reads = deque(maxlen=8)
        self._route_update_deadline = getattr(self.state.routes, "execution_deadline", None)
        self._moving_deadline = getattr(self.state.routes, "moving_deadline", None)
        self._execution_deadline = self._wheel_route_deadline if self._moving_deadline else self._route_update_deadline
        self._resume_deadline = getattr(self.state.routes, "feedback_resume_deadline", None)

    def _wheel_route_deadline(self, route):
        if route is not None and route is self._acknowledged_route and self.last_pair and any(self.last_pair):
            return self._moving_deadline(route)
        return self._route_update_deadline(route)

    def _feedback_observed(self, stamp, speeds, observation):
        self._recent_reads.append(self.last_feedback_read)
        # Only an exact wheel knot committed in this map epoch locates the
        # sample. A pose extrapolated across a pending reset is insufficient.
        if self._motor_recovery_hold:
            return
        scope = progress = None
        if observation is not None and observation[1] == stamp:
            session, epoch, hazard = self.state.motion_scope(self.clock())
            now = self.clock()
            if (not hazard and not self.stop.is_set() and epoch == observation[0]
                    and 0. <= now-stamp <= .15):
                scope = (session, epoch)
                progress = self._route_progress(Pose(*observation[2]), stamp, speeds, scope, now)
        self._wheel_snapshot = _WheelSnapshot(stamp, scope, self.last_write, self.last_pair,
                                             self._acknowledged_route, progress)
        self.state.routes.set_motion(progress)

    def steady_stop_for_polling(self, now):
        """Two real post-STOP zero samples permit slower routine status polling."""
        if (self.last_pair != (0, 0) or self._wheel_gap is not None
                or self._motor_recovery_hold
                or self.last_hazard not in ("gesture_waiting", "gesture_paused", "following_distance", "awaiting_route")
                or getattr(self.motor, "parking_active", False)):
            return False
        session, epoch, gate = self.state.motion_scope(now)
        if not self.confirmed_steady_stop(now, (session, epoch, self.last_hazard)):
            return False
        if self.last_hazard in ("gesture_waiting", "gesture_paused"):
            return gate == self.last_hazard
        if gate is not None:
            return False
        route = self.state.routes.latest()
        if self.last_hazard == "awaiting_route":
            return route is None
        return (route is not None and route.orderly_hold
                and (route.session_id, route.epoch) == (session, epoch)
                and now < (self._execution_deadline(route) if self._execution_deadline else route.valid_until))

    def _route_progress(self, pose, stamp, speeds, scope, now):
        pair = self.last_pair
        if pair is None:
            return None
        attached = self._acknowledged_route if any(pair) else None
        command = self._last_command
        if any(pair) and (attached is None or command is None
                          or pair != (command.left_rpm, command.right_rpm)
                          or attached.revision != command.revision
                          or scope != (attached.session_id, attached.epoch)):
            return None
        index, fraction, budget = 0, 0., None
        if attached is not None:
            # Only the single immutable leg last sent to *both* wheels belongs
            # to this sample, even when the follower is preparing another route.
            checked = self._acknowledged_leg
            deadline = self._execution_deadline(attached) if self._execution_deadline else attached.valid_until
            if checked is not None and now < deadline:
                error, projected, *_ = checked.path.project(pose)
                pose_error = self.follower.route_pose_error(attached)
                if (error + pose_error < attached.clearance_m and command.segment_fraction <= projected + 1.e-5
                        and projected < 1.):
                    index, fraction = command.segment_index, projected
                    wire_s = self.feedback_slot_guard_s + (self.last_feedback_read[1] if self.last_feedback_read else 0.)
                    budget = self.follower.execution_budget(speeds, pair, serial_handoff_s=wire_s,
                                                            location=(checked, fraction), pose_error=pose_error)
            if budget is None:
                attached = None
        return RouteProgress(attached, pose, index, fraction, stamp, *self.model.motion(*speeds),
                             max(map(abs, speeds)), self.follower.braking,
                             (*self.model.motion(*pair), max(map(abs, pair))), scope, budget)

    def _progress_after_command(self, scope, pose, feedback):
        # An ACK can take long enough for the frame, safety gate or sample
        # to change. The planning snapshot must belong to the live scope.
        live_scope = self.state.motion_scope(self.clock())
        now = self.clock()
        if self.stop.is_set() or live_scope != (*scope, None) or not 0. <= now-feedback[0] <= .15:
            return None
        sample = self._wheel_snapshot
        if sample is not None and sample.stamp == feedback[0]:
            if sample.scope != scope:
                return None
            if (self.last_write == sample.last_write and self.last_pair == sample.pair
                    and self._acknowledged_route is sample.acknowledged_route):
                progress = sample.progress
                # An unwritten offer cannot displace this exact wheel pose.
                # A new restriction or expired live deadline can retire its geometry.
                if progress is not None and progress.route is not None:
                    route_until = (self._execution_deadline(progress.route) if self._execution_deadline
                                   else progress.route.valid_until)
                    if now >= route_until:
                        return replace(progress, route=None, segment=0, fraction=0., execution_budget=None)
                return progress
        # A new ACK joins at the control pose, which can be later than the
        # wheel sample. A verified recovery baseline can also enter here.
        progress = self._route_progress(Pose(*pose), feedback[0], feedback[1:3], scope, now)
        if sample is not None and sample.stamp == feedback[0]:
            self._wheel_snapshot = _WheelSnapshot(feedback[0], scope, self.last_write, self.last_pair,
                                                 self._acknowledged_route, progress)
        return progress

    def urgent_stop_reason(self, now):
        if self.stop.is_set():
            return "requested"
        session, epoch, reason = self.state.motion_scope(now)
        if reason:
            return reason
        retry = self._transition_read
        if retry is not None and (now >= retry.ack_by or (now >= retry.start_by
                and (not self.history or self.history[-1][0] <= retry.previous_sample))):
            return "transition_braking_budget"
        command = self._last_command
        if command and (session,epoch) != (command.session_id,command.epoch):
            return "owner_or_camera_changed"
        route = self.state.routes.latest()
        if self._transition_read is not None and command is not None:
            active = self._acknowledged_route
            if (active is None or self._execution_deadline is None
                    or not replace(command, valid_until=self._execution_deadline(active)).permits_write(route, now)):
                return "route_withdrawn"
        if command and route and not route.segments and route.revision >= command.revision:
            # Distance arrival can finish the current validated pair and brake
            # on the normal clock. Measured restrictions still interrupt now.
            if not route.orderly_hold or route.restriction_revision > command.revision:
                return route.reason or "route_withdrawn"
        if command and route and self._execution_deadline and self._execution_deadline(route) == -math.inf:
            return "route_withdrawn"
        return None

    def _retained_pair_window(self, now, *, refreshed=False):
        """Bound one unchanged pair on its actual acknowledged leg, from a real wheel knot."""
        route = self._acknowledged_route
        command = self._last_command
        checked = self._acknowledged_leg
        if (route is None or command is None or checked is None or self._motor_recovery_hold
                or command.reason != "tracking" or command.revision != route.revision
                or self.last_pair != (command.left_rpm, command.right_rpm) or not any(self.last_pair)
                or not self.history or not self.history[-1][3] or self._resume_deadline is None):
            return -math.inf, "acknowledged_pair_unavailable"
        stamp, left, right, _ = self.history[-1]
        if not stamp <= now < stamp + LATE_FEEDBACK_HOLD_S:
            return -math.inf, "sample_age"
        session, epoch, hazard = self.state.motion_scope(now)
        latest = self.state.routes.latest()
        if (hazard or self.stop.is_set() or (session, epoch) != (route.session_id, route.epoch)
                or latest is None or not latest.segments or self._transition_read is not None
                or self.state.world.epoch != epoch):
            return -math.inf, "scope_or_route_changed"
        knot = self.state.world.pose_at(stamp)
        if knot is None or self.state.world.epoch != epoch:
            return -math.inf, "wheel_pose_unavailable"
        origin = Pose(*knot)
        speeds = (left, right)
        if any(actual * target < 0 and abs(actual) > 1. for actual, target in zip(speeds, self.last_pair)):
            return -math.inf, "wheel_direction_conflict"
        peak = max(map(abs, (*speeds, *self.last_pair)))
        # A newer offer can be tentative while the encoder and existing ACK
        # still refer to this exact arc. Only independent revalidation of that
        # arc can supersede the deadline frozen on the old SPEED intent.
        authority = self._retained_feedback_authority(route, command, origin, now)
        if max(map(abs, self.last_pair)) > self.limit:
            return -math.inf, "cruise_feedback_unavailable"
        brake_time = BRAKE_REACTION_S + peak/self.follower.braking
        until = min(stamp + LATE_FEEDBACK_HOLD_S, authority - brake_time)
        if until <= now:
            return -math.inf, ("route_authority_withdrawn" if authority == -math.inf else "route_time_for_braking")
        if not replace(command, valid_until=authority).permits_write(latest, now):
            return -math.inf, "scope_or_route_changed"
        # Verify both motion estimates, including elapsed motion and braking,
        # against the same leg. Never extrapolate a new map pose or wheel sample.
        coast = now - stamp if refreshed else until - stamp
        pose_error = self.follower.route_pose_error(route)
        if not all(self.follower._residual_fits(checked.path, origin, pair, route.clearance_m, stamp,
                                                feedback_horizon=coast, pose_error=pose_error)
                   for pair in (speeds, self.last_pair)):
            return -math.inf, "swept_clearance"
        # Observing the historical pose can contend with a map correction.
        # Re-read live authority after the sweep, before permitting a status read.
        checked_at = self.clock()
        authority = self._retained_feedback_authority(route, command, origin, checked_at)
        if (self.stop.is_set() or self.state.motion_scope(checked_at) != (session, epoch, None)
                or not replace(command, valid_until=authority).permits_write(self.state.routes.latest(), checked_at)):
            return -math.inf, "scope_or_route_changed"
        until = min(until, authority - brake_time)
        if until <= checked_at:
            return -math.inf, ("route_authority_withdrawn" if authority == -math.inf else "route_time_for_braking")
        return until, None

    def _retained_feedback_authority(self, route, command, origin, now):
        authority = self._resume_deadline(route, origin, now)
        if authority != -math.inf and self._moving_deadline is not None:
            reviewed = self._moving_deadline(route)
            if reviewed > self._route_update_deadline(route):
                return reviewed
            if authority > self._acknowledged_update_until:
                return authority
        return min(command.valid_until, authority)

    def _feedback_read_cost(self, now):
        return max((span for stamp, span in list(self._recent_reads)[-2:] if now-stamp < .5),
                   default=self.last_feedback_read[1])

    def feedback_read_start_by(self, now, *, deferred=False):
        """Reserve the full observed read cost under the current wheel age limit."""
        if (not self.last_pair or not any(self.last_pair) or not self.history
                or not self.last_feedback_read or self.last_feedback_read[0] != self.history[-1][0]):
            return None
        if not deferred and max(map(abs, self.last_pair)) <= self.limit:
            return None
        return self.wheel_feedback_deadline() - self._feedback_read_cost(now)

    def delayed_feedback_deadline(self, now):
        """Latest acceptable completion of a status read on the same paired ACK."""
        if not self.history or not self.last_feedback_read or self.last_feedback_read[0] != self.history[-1][0]:
            self.delayed_feedback_rejection = "missing_read_timing"
            return -math.inf
        rtu = getattr(getattr(self.motor, "backend", None), "_rtu_guard", None)
        if rtu is not None and not getattr(rtu, "supports_speed_deadline", False):
            self.delayed_feedback_rejection = "status_deadline_unavailable"
            return -math.inf
        until, self.delayed_feedback_rejection = self._retained_pair_window(now)
        if self.delayed_feedback_rejection:
            return -math.inf
        if self.clock() + self._feedback_read_cost(now) >= until:
            self.delayed_feedback_rejection = "round_trip_budget"
            return -math.inf
        return until

    def feedback_until(self, until):
        """Use the pinned RTU guard's absolute transaction budget for both status registers."""
        rtu = getattr(getattr(self.motor, "backend", None), "_rtu_guard", None)
        if rtu is None:
            return self.feedback()
        # The legacy context limits normal RTU transactions on this owner
        # thread. The driver's separate STOP/recovery path has its own budget.
        with rtu.speed_write_until(until):
            return self.feedback()

    def delayed_feedback_stop_reason(self, until, previous_stamp, now):
        reason = self.urgent_stop_reason(now)
        if reason:
            return reason
        if (now >= until or not self.history or self.history[-1][0] <= previous_stamp
                or now-self.history[-1][0] > .15):
            return "wheel_history_gap"
        checked, self.delayed_feedback_rejection = self._retained_pair_window(now, refreshed=True)
        finished = self.clock()
        if finished >= until:
            return "wheel_history_gap"
        if finished >= checked:
            return "retained_pair_revoked"
        return None

    def _clear(self, reason):
        self._transition_read = None
        if reason == "wheel_history_gap":
            self.follower.pause_for_feedback(self._acknowledged_route, self._last_command, self.clock())
        else:
            self.follower.stop(reason)
        self._last_command = None
        self._acknowledged_route = None
        self._acknowledged_update_until = -math.inf
        self._acknowledged_leg = None
        self._wheel_snapshot = None
        self._wheel_gap = None
        self.state.routes.set_motion(None)

    def fence_motor_recovery(self, now):
        self._stop_receipt = None
        self._clear("motor_link_recovering")
        super().fence_motor_recovery(now)

    def confirm_partial_stop(self, route, event_at, verified_at, feedback=()):
        self._stop_receipt = None
        self._clear("guarded_partial_recovered")
        fence = getattr(self.state, "fence_verified_stop", None)
        if fence is None:
            self.state.invalidate_wheels(verified_at)
            retained = False
        else:
            limit = self.cfg.max_rpm + max(10., self.cfg.max_rpm*.1)
            retained = fence(route, event_at, verified_at, feedback, limit)
        self.history.clear()
        for row in feedback:
            self.history.append((row["timestamp"],row["left_rpm"],row["right_rpm"],True))
            self.state.feedback(row)
        self.last_pair,self.last_write = (0,0),verified_at
        self.log.emit("attue_partial_resume_floor",revision=route.revision,epoch=route.epoch,
                      event_at=event_at,verified_at=verified_at,coordinates_retained=retained)

    def confirmed_steady_stop(self, now, owner):
        """A real dual STOP followed by two measured zeros in this same hold."""
        receipt = self._stop_receipt
        if (receipt is None or owner != receipt.owner or self.last_write != receipt.last_ack_at
                or self.last_pair != (0, 0) or len(self.history) < 2):
            return False
        first, latest = self.history[-2], self.history[-1]
        return (first[1:] == latest[1:] == (0., 0., True)
                and receipt.since < first[0] < latest[0] <= now
                and latest[0] - first[0] <= .15 + 1.e-9 and now - latest[0] <= .15 + 1.e-9)

    def _stationary_pair_budget(self, now):
        last = self.last_speed_pair_duration_s or CONTROL_PERIOD_S
        samples = self._paired_write_samples
        # An isolated slow ACK has first priority for two refresh cycles.
        # Afterwards use the previous high-water mark only if there was a
        # full burst of verified pairs on this link. Anchor the burst to its
        # last write: waiting for a read cannot resurrect the old outlier.
        if (len(samples) == samples.maxlen and now - samples[-1][0] > RECENT_PAIR_HOLD_S
                and samples[-1][0] - samples[0][0] <= _PAIR_HISTORY_SPAN_S):
            previous_high = max(duration for _, duration in list(samples)[:-1])
            last = min(last, max(CONTROL_PERIOD_S, previous_high))
        return max(self.feedback_slot_guard_s, last)

    def _restart_read_budget(self):
        stamp, duration = self.last_feedback_read
        if (any(self.history[-1][1:3]) and len(self._recent_reads) >= 2
                and self._recent_reads[-1] == self.last_feedback_read):
            previous_stamp, previous_duration = self._recent_reads[-2]
            # After STOP the wheels may still be moving. One fast status
            # transaction does not show that the previous slow read has cleared.
            if 0. < stamp - previous_stamp <= RECENT_PAIR_HOLD_S:
                return max(duration, previous_duration)
        return duration

    def _prepare_start_slot(self, command, now, tick_at):
        """Book a restart pair and the following status read against the last actual sample."""
        read = self.last_feedback_read
        peak = max(abs(command.left_rpm), abs(command.right_rpm))
        if (not peak or self.last_pair != (0, 0) or not read or not self.history
                or self.history[-1][0] != read[0] or not self.history[-1][3] or read[0] < self.last_write
                or self.feedback_refresh_needed(now) or not math.isfinite(self.feedback_slot_at)):
            return command
        measured = self.history[-1][1:3]
        requested = (command.left_rpm, command.right_rpm)
        if any(wheel and wheel * target <= 0 for wheel, target in zip(measured, requested)):
            return command
        pair_s = self._stationary_pair_budget(now)
        read_s = self._restart_read_budget()
        rtu = getattr(getattr(self.motor, "backend", None), "_rtu_guard", None)
        # An old write estimate larger than a whole feedback cycle cannot
        # be refreshed by reading encoders. At rest or coasting into the new
        # pair, both register ACKs can share one driver-enforced deadline.
        bounded = (all(abs(wheel) <= abs(target) for wheel, target in zip(measured, requested))
                   and pair_s + read_s >= .15
                   and 0. <= now-read[0] <= CONTROL_PERIOD_S
                   and now-self._recent_speed_span[0] > RECENT_PAIR_HOLD_S
                   and getattr(rtu, "supports_speed_deadline", False)
                   and hasattr(self.motor.backend, "speed_pair_deadline"))
        if bounded:
            pair_s = max(CONTROL_PERIOD_S, self.feedback_slot_guard_s)
        dispatch_at = max(now, self.speed_pair_not_before)
        conservative_start = max(dispatch_at, tick_at+CONTROL_PERIOD_S)
        # A discounted estimate must still book the complete read and brake
        # window whenever the original last-write estimate required it.
        if not bounded and conservative_start+max(pair_s, self.last_speed_pair_duration_s or 0.) < self.feedback_slot_at:
            return command
        # A long route can still starve on *every* status slot. When both
        # transactions fit, use this opportunity even on a long lease. Keep
        # the usual host scheduling allowance when sizing the starting pair;
        # a tighter route may still admit a smaller pair at the actual guard.
        deadline = command.valid_until
        max_peak = math.floor((deadline-conservative_start-pair_s-BRAKE_REACTION_S)*self.follower.braking)
        if max_peak < 1:
            max_peak = math.floor((deadline-dispatch_at-pair_s-BRAKE_REACTION_S)*self.follower.braking)
        if not any(measured) and 1 <= max_peak < peak:
            command = replace(command, left_rpm=round(command.left_rpm*max_peak/peak),
                              right_rpm=round(command.right_rpm*max_peak/peak))
            peak = max_peak
        # With residual motion keep the follower's measured-speed transition.
        # Its braking envelope must cover both current and commanded wheel RPM.
        peak = max(peak, *map(abs, measured))
        # Reserve both the pending status read and the actual route brake.
        # After an ACK the serial owner immediately services the reserved read.
        until = min(read[0]+.15-read_s, deadline-BRAKE_REACTION_S-peak/self.follower.braking)
        self._startup_write_window = (read[0], pair_s, until)
        if bounded:
            self._bounded_start_until = until
        return command

    def _reserve_feedback_for_pair(self, now):
        if (getattr(self, "_speed_checks", None) is not None and self._first_reservation_at is None
                and self.pending_execution is not None):
            self._first_reservation_at = (self.sequence, now)
        previous, command = self._last_command, self._pending_command
        if (previous and previous.reason == "wheel_crossover" and command and self.last_pair
                and self.history and self.history[-1][0] <= self.last_write
                and any(old == 0 and asked != 0 for old, asked in
                        zip(self.last_pair, (command.left_rpm, command.right_rpm)))):
            # The new sign needs an encoder sample after the neutral pair reached the drive.
            self._defer_for_feedback(now, None)
        if self._transition_read is not None:
            cmd = self._pending_command
            read_s = self._transition_read_budget(now)
            peak = max(abs(cmd.left_rpm), abs(cmd.right_rpm), *map(abs, self.history[-1][1:3]))
            route_until = min(cmd.valid_until, self._execution_deadline(self.follower.route))
            complete_by = min(self._transition_read.ack_by, self.wheel_feedback_deadline()-read_s,
                              route_until-BRAKE_REACTION_S-peak/self.follower.braking)
            pair_s = max(self.feedback_slot_guard_s, self.last_speed_pair_duration_s or CONTROL_PERIOD_S)
            if self.history[-1][0] <= self._transition_read.previous_sample or now + pair_s >= complete_by:
                exc = self.cancel_error("execution_braking_budget")
                exc.before_first_speed = exc.transition_expiring = True
                raise exc
            self._bound_transition_write(complete_by)
            return
        window = self._startup_write_window
        if window is not None:
            sampled_at, pair_s, until = window
            if not self.history or self.history[-1][0] != sampled_at or self.feedback_refresh_needed(now):
                self._defer_for_feedback(now, self.feedback_slot_at if now < self.feedback_slot_at else None)
            if self._execution_deadline is not None:
                command = self._pending_command
                peak = max(abs(command.left_rpm), abs(command.right_rpm), *map(abs, self.history[-1][1:3]))
                until = min(until, self._execution_deadline(self.follower.route)
                            - BRAKE_REACTION_S - peak/self.follower.braking)
            if now + pair_s >= until:
                self._defer_for_feedback(now, self.feedback_slot_at if now < self.feedback_slot_at else None)
            if self._bounded_start_until is not None:
                self._bounded_start_until = min(self._bounded_start_until, until)
            return
        command = self._pending_command
        if command and self._reducing_for_join(command):
            pair_budget = max(self.feedback_slot_guard_s, self.last_speed_pair_duration_s or 0.)
            done = now+pair_budget
            until = command.valid_until
            if self._execution_deadline:
                until = min(until, self._execution_deadline(self.follower.route))
            measured = self.history[-1][1:3] if self.history else (math.inf,)
            peak = max(abs(command.left_rpm), abs(command.right_rpm), *map(abs, measured))
            if (self._deceleration_support is not None or done + BRAKE_REACTION_S + peak/self.follower.braking >= until):
                window = self._deceleration_window(self.follower.route, now)
                if window is not None:
                    self._bound_transition_write(window)
                    return
                exc = self.cancel_error("braking_for_expiry")
                exc.before_first_speed = exc.transition_expiring = True
                raise exc
            if (self.last_speed_pair_duration_s and now+self.feedback_slot_guard_s >= self.feedback_slot_at
                    and self._recent_reads and self.history and self._recent_reads[-1][0] == self.history[-1][0]
                    and (not self.feedback_refresh_needed(now) or self._timed_transition_link())):
                # Only exchange the imminent status read and a decreasing pair
                # if both fit the original feedback lease, including a slow read.
                read_budget = self._transition_read_budget(now)
                complete_by = min(self.wheel_feedback_deadline()-read_budget,
                                  until-BRAKE_REACTION_S-peak/self.follower.braking)
                if done < complete_by:
                    if self._timed_transition_link():
                        self._bound_transition_write(complete_by)
                    return
                # An older slow status read can dominate the rolling maximum
                # after two fresh reads have completed normally. Before giving
                # this slot to the encoder, check the same measured braking
                # corridor and timed two-register budget used at a paced join.
                window = self._deceleration_window(self.follower.route, now)
                if window is not None:
                    self._bound_transition_write(window)
                    return
        super()._reserve_feedback_for_pair(now)

    def _defer_for_feedback(self, now, slot_at):
        command = self._pending_command
        try:
            super()._defer_for_feedback(now, slot_at)
        except self.cancel_error as exc:
            # A restart waiting behind a read gets one early status opportunity
            # even if the last STOP has not yet brought both wheels to rest.
            if (command and (command.left_rpm or command.right_rpm) and self.last_pair == (0, 0)
                    and self.history and self.history[-1][3]):
                exc.restart_after_stop_waiting = True
                exc.stationary_start_waiting = self.history[-1][1:3] == (0., 0.)
            raise

    def _reducing_for_join(self, command):
        pair = command.left_rpm, command.right_rpm
        return (command.reason == "wheel_transition" and self.last_pair and any(pair)
                and max(map(abs, pair)) < max(map(abs, self.last_pair))
                and all(a*b >= 0 and abs(a) <= abs(b) for a, b in zip(pair, self.last_pair)))

    def _timed_transition_link(self):
        backend = getattr(self.motor, "backend", None)
        return (getattr(getattr(backend, "_rtu_guard", None), "supports_speed_deadline", False)
                and hasattr(backend, "speed_pair_deadline"))

    def _bound_transition_write(self, until):
        if self._bounded_start_until is not None:
            until = min(until, self._bounded_start_until)
        self._bounded_start_until = until

    def _transition_read_budget(self, now):
        return max((duration for stamp, duration in self._recent_reads if now-stamp <= RECENT_PAIR_HOLD_S),
                   default=math.inf)

    def _on_acknowledged_leg(self, active, command):
        previous = self._last_command
        return (active is not None and active is self._acknowledged_route
                and self._acknowledged_leg is not None and previous is not None and command is not None
                and previous.revision == command.revision == active.revision
                and previous.session_id == command.session_id == active.session_id
                and previous.epoch == command.epoch == active.epoch
                and previous.segment_index == command.segment_index
                and self.last_pair == (previous.left_rpm, previous.right_rpm))

    def _transition_read_slot(self, active):
        """Reserve one real feedback read while the last ACK still fits its checked leg."""
        now = self.clock()
        command = self._pending_command
        if (not self._timed_transition_link() or self._transition_read is not None
                or not self._on_acknowledged_leg(active, command)
                or not self._recent_reads or not self.history or not self.history[-1][3]):
            return None
        stamp, left, right, _ = self.history[-1]
        if self._recent_reads[-1][0] != stamp or not 0. <= now-stamp < .15:
            return None
        read_s = self._transition_read_budget(now)
        pair_s = max(self.feedback_slot_guard_s, self.last_speed_pair_duration_s or CONTROL_PERIOD_S)
        peak = max(abs(left), abs(right), *map(abs, self.last_pair))
        # The previous pair is already on the wire. Its receipt establishes
        # which leg is moving; current permission comes from that same leg.
        expires = min(command.valid_until, self._execution_deadline(active))
        # One status read, host dispatch and one pair. Later reads cannot renew the
        # upper bound for the same retained wheel command.
        brake_at = expires-BRAKE_REACTION_S-peak/self.follower.braking
        until = min(brake_at, now + read_s + CONTROL_PERIOD_S + pair_s)
        # The driver may read each wheel separately. Check residual room even if
        # both native status transactions consume their timeout before control returns.
        status_timeout = self.motor.backend._rtu_guard.timeout
        checked_until = min(brake_at, max(until, now + 2*status_timeout + CONTROL_PERIOD_S))
        if now + 2*status_timeout > checked_until or now+read_s >= stamp+.15:
            return None
        knot = self.state.world.pose_at(stamp)
        if knot is None or self.state.world.epoch != active.epoch:
            return None
        pose_error = self.follower.route_pose_error(active)
        if not all(self.follower._residual_fits(self._acknowledged_leg.path, Pose(*knot), wheels,
                       active.clearance_m, stamp, feedback_horizon=checked_until-stamp,
                       pose_error=pose_error)
                   for wheels in ((left, right), self.last_pair)):
            return None
        latest = self.state.routes.latest()
        scope = self.state.motion_scope(self.clock())
        latest_brake_at = self._execution_deadline(active)-BRAKE_REACTION_S-peak/self.follower.braking
        checked = self.clock()
        if (checked + 2*status_timeout > checked_until or checked + read_s >= stamp+.15
                or max(checked+read_s, self.speed_pair_not_before)+pair_s >= until
                or self.stop.is_set() or scope != (active.session_id, active.epoch, None)
                or self.state.world.epoch != active.epoch
                or not command.permits_write(latest, checked) or not latest.segments
                or checked_until > latest_brake_at):
            return None
        start_by = min(checked_until-2*status_timeout, stamp+.15-read_s, until-pair_s-read_s)
        return _TransitionRead(stamp, start_by, until)

    def _deceleration_window(self, active, dispatch_at):
        """Fit one decreasing pair and its next status read on measured, compatible geometry."""
        now = self.clock()
        command = self._pending_command
        if (not self._timed_transition_link() or not self._execution_deadline or not self.history
                or self._transition_read is not None or not self._on_acknowledged_leg(active, command)
                or not self._reducing_for_join(command) or not self.last_speed_pair_duration_s):
            return None
        stamp, left, right, valid = self.history[-1]
        latest = self.state.routes.latest()
        if (not valid or not self._recent_reads or self._recent_reads[-1][0] != stamp
                or not 0. <= now-stamp < .15 or self.state.world.epoch != active.epoch
                or self.stop.is_set() or self.state.motion_scope(now) != (active.session_id, active.epoch, None)
                or not command.permits_write(latest, now) or not latest.segments):
            return None
        pose = self.state.world.pose_at(now)
        if pose is None or self.state.world.epoch != active.epoch:
            return None
        measured, reduced = (left, right), (command.left_rpm, command.right_rpm)
        if any(abs(w) > 1. and w*requested < 0. for w, requested in zip(measured, reduced)):
            return None
        wheels = (measured, self.last_pair, reduced)
        peak = max(abs(w) for pair in wheels for w in pair)
        brake_time = BRAKE_REACTION_S + peak/self.follower.braking
        active_until = min(command.valid_until, self._execution_deadline(active))
        # Two subsequent accepted status reads can establish a fresh estimate
        # after an isolated stalled read, as for the existing restart budget.
        wire_end = min(active_until, stamp + .15 - self._restart_read_budget())
        dispatch_at = max(now, dispatch_at)
        # A timed RTU write can be cut off at the actual boundary. For this
        # decreasing pair use the measured wire span including both ACKs.
        expected = dispatch_at + self.last_speed_pair_duration_s
        paths = [(active, self._acknowledged_leg.path)]
        stop_by = active_until
        if expected >= active_until - brake_time:
            # A newer route may cover the deceleration tail beyond A's budget.
            # Its longer deadline alone gives no permission; the actual residual
            # motion of the wheels must fit its checked entry arc too.
            if latest is active or latest.revision <= active.revision:
                return None
            paths.append((latest, next(_route_legs(latest))))
            stop_by = self._execution_deadline(latest)
        if expected >= min(wire_end, stop_by - brake_time):
            return None
        horizon = max(.15, expected - now)
        pose = Pose(*pose)
        for route, leg in paths:
            error = self.follower.route_pose_error(route)
            if not all(self.follower._residual_fits(leg, pose, pair, route.clearance_m, now,
                          feedback_horizon=horizon, pose_error=error) for pair in wheels):
                return None
        if (self.state.routes.latest() is not latest or self.state.world.epoch != active.epoch
                or self.stop.is_set() or self.state.motion_scope(self.clock()) != (active.session_id, active.epoch, None)):
            return None
        support = paths[-1][0]
        until = min(wire_end, self._execution_deadline(active),
                    self._execution_deadline(support) - brake_time, stop_by - brake_time)
        if max(self.clock(), dispatch_at) + self.last_speed_pair_duration_s >= until:
            return None
        self._deceleration_support = support if support is not active else None
        return until

    def _can_hold_to_speed_slot(self, active, retry_at):
        """Check motion already on the wire until the next decision, without authorizing a write."""
        now = self.clock()
        command = self._pending_command
        if (self._execution_deadline is None or not self._on_acknowledged_leg(active, command) or not self.history
                or self._transition_read is not None or not now < retry_at <= now + CONTROL_PERIOD_S):
            return False
        stamp, left, right, valid = self.history[-1]
        if (not valid or not stamp <= now or retry_at >= stamp + .15
                or any(w * setpoint < 0 and abs(w) > 1. for w, setpoint in zip((left, right), self.last_pair))):
            return False
        pose = self.state.world.pose_at(now)
        if pose is None:
            return False
        error = self.follower.route_pose_error(active)
        path = self._acknowledged_leg.path
        if not all(self.follower._residual_fits(path, Pose(*pose), pair, active.clearance_m, now,
                   feedback_horizon=retry_at-now, pose_error=error) for pair in ((left, right), self.last_pair)):
            return False
        if (self.stop.is_set() or self.state.motion_scope(self.clock()) != (active.session_id, active.epoch, None)
                or self.state.world.epoch != active.epoch):
            return False
        latest = self.state.routes.latest()
        deadline = min(command.valid_until, self._execution_deadline(active))
        peak = max(abs(left), abs(right), *map(abs, self.last_pair))
        return (self.clock() < retry_at < deadline - BRAKE_REACTION_S - peak / self.follower.braking
                and command.permits_write(latest, retry_at) and bool(latest.segments))

    def _retain_acknowledged_pair(self, command, offered, pose, feedback, now):
        """Leave the actual wheel pair in place while a replacement cannot execute."""
        route, prior, leg, pair = (self._acknowledged_route, self._last_command,
                                  self._acknowledged_leg, self.last_pair)
        if (command.reason not in ("braking_for_expiry", "route_expired")
                or route is None or prior is None or leg is None or pair is None or pose is None
                or not feedback or not feedback[3] or not 0. <= now-feedback[0] <= .15
                or min(pair) <= 0 or min(feedback[1:3]) < 0 or leg.path.segment.distance <= 0.
                or self._transition_read is not None or self._moving_deadline is None
                or pair != (prior.left_rpm, prior.right_rpm) or route.revision != prior.revision
                or offered is None or not offered.segments or offered.segments[0].distance <= 0.
                or offered.mode != "follow" or offered.revision < route.revision
                or route.mode != "follow" or offered.restriction_revision > route.revision
                or (route.session_id, route.epoch, route.goal_generation, route.target_session) !=
                (offered.session_id, offered.epoch, offered.goal_generation, offered.target_session)):
            return None
        until = self._moving_deadline(route)
        base = self._route_update_deadline(route)
        reserve = CONTROL_PERIOD_S
        if until <= base:
            reserve += BRAKE_REACTION_S + max(*pair, *feedback[1:3])/self.follower.braking
        if now + reserve >= until:
            return None
        error, fraction, *_ = leg.path.project(pose)
        pose_error = self.follower.route_pose_error(route)
        if (error + pose_error >= route.clearance_m or fraction < prior.segment_fraction-1.e-5
                or not all(self.follower._residual_fits(leg.path, pose, wheels, route.clearance_m, now,
                                pose_error=pose_error) for wheels in (pair, feedback[1:3]))):
            return None
        live = self.clock()
        if (self.stop.is_set() or self.state.world.epoch != route.epoch
                or self.state.motion_scope(live) != (route.session_id, route.epoch, None)
                or self.state.routes.latest() is not offered or live-feedback[0] > .15
                or live + reserve >= min(until, self._moving_deadline(route))):
            return None
        return replace(prior, reason="retaining_acknowledged_pair", valid_until=until, segment_fraction=fraction)

    def _write_transition(self, pair, now, ticket, active, options):
        """Write the reduced pair, retry after one covered read, or brake at the boundary."""
        try:
            if not options["deferred"]:
                self._write_pair(pair, "wheel_transition", now, ticket, active, **options)
                if self._deceleration_support is not None and self.last_pair == pair:
                    self.log.emit("attue_deceleration_ack", sequence=self.sequence, t=self.clock(),
                                  revision=active.revision, braking_revision=self._deceleration_support.revision,
                                  acknowledged_pair=pair, ack_by=self._bounded_start_until)
                return pair
            cause = "speed_pair_rate_limit"
        except self.cancel_error as exc:
            # Only the pre-first-SPEED reservation may take this alternative.
            # A partial write, link failure or interlock keeps the board's
            # normal withdrawal/rollback handling.
            if getattr(exc, "partial", False):
                raise
            if getattr(exc, "transition_expiring", False):
                cause = "braking_for_expiry"
            elif getattr(exc, "feedback_refresh_required", False):
                cause = "feedback_refresh_before_pair"
            else:
                raise
        if (cause != "braking_for_expiry" and options["reserve_feedback"] and self._execution_deadline
                and (retry := self._transition_read_slot(active)) is not None):
            self._transition_read = retry
            self.log.emit("attue_transition_read_first", t=self.clock(), revision=active.revision,
                          retained_pair=self.last_pair, requested_pair=pair, read_start_by=retry.start_by, retry_by=retry.ack_by, cause=cause)
            try:
                self._defer_for_feedback(self.clock(), None)
            except self.cancel_error as exc:
                exc.transition_retry = True
                raise
        if (cause == "speed_pair_rate_limit" and options["reserve_feedback"]
                and self.speed_pair_not_before < self.feedback_slot_at
                and not self.feedback_refresh_needed(self.speed_pair_not_before)
                and (self._deceleration_window(active, self.speed_pair_not_before) is not None
                     or self._can_hold_to_speed_slot(active, self.speed_pair_not_before))):
            # No wire access in this tick. Recompute at the existing pacing
            # boundary, with the last acknowledged pair still attached to A.
            self.paced_transition_at = self.speed_pair_not_before
            self.log.emit("attue_transition_paced", t=self.clock(), revision=active.revision,
                          retained_pair=self.last_pair, requested_pair=pair, retry_at=self.paced_transition_at)
            return pair
        self.log.emit("attue_transition_stop", t=self.clock(), revision=active.revision,
                      retained_pair=self.last_pair, requested_pair=pair, cause=cause)
        self._write_pair((0, 0), "wheel_transition_stop", self.clock(), ticket, active,
                         **dict(options, deferred=False, refresh_replacement=False))
        return (0, 0)

    def guard(self, intent, *, pair_start=False):
        if intent.stop:
            return
        now = self.clock()
        guard_started = now
        command = self._pending_command
        check = None
        if self._speed_checks is not None:
            phase = "pair_start" if pair_start else (
                "companion" if self._pair_guard_passed else "before_pair")
            check = dict(phase=phase, entered_at=now)
            cpu_start = time.thread_time_ns()
            self._speed_checks.append(check)
        session, epoch, hazard = self.state.motion_scope(now)
        if check is not None:
            check["scope_checked_at"] = self.clock()
        if self.stop.is_set():
            hazard = "requested"
        if hazard:
            raise self.cancel_error(hazard)
        if command is None or (command.session_id, command.epoch) != (session,epoch):
            raise self.cancel_error("owner_or_camera_changed")
        if intent.sequence != self.sequence or now >= intent.expires_at:
            raise self.cancel_error("execution_changed_or_transaction_expired")
        world = self.state.world
        # Ordinary tracking only asks whether a pose exists. A real rejoin
        # still needs the current coordinates for its residual stopping sweep.
        # Check again on each side of the wire, even for unchanged commands.
        coverage = getattr(world, "has_pose_at", None)
        path = self.follower.feedback_path
        pose_error = self.follower.route_pose_error(self.follower.route)
        fast = max(abs(command.left_rpm), abs(command.right_rpm)) > self.limit
        crossover = command.reason == "wheel_crossover"
        if (coverage is not None and not self.follower.needs_rejoin_pose and path is None
                and not pose_error and not fast and not crossover):
            has_pose = coverage(now, epoch)
            join_ok = True
        else:
            pose = world.pose_at(now)
            has_pose = pose is not None
            join_ok = has_pose and self.history and self.follower.permits_rejoin(
                command, Pose(*pose), self.history[-1][1:3], now)
            if join_ok and crossover:
                offered = self.state.routes.latest()
                crossing = self.follower.crossover_pair(
                    offered, Pose(*pose), self.history[-1][1:3], self.last_pair, now,
                    self._execution_deadline or (lambda route: route.valid_until),
                    requested=(command.left_rpm, command.right_rpm))
                join_ok = self.follower.route is self._acknowledged_route and crossing is not None
                if join_ok:
                    peak = max(*map(abs, self.history[-1][1:3]), *map(abs, self.last_pair))
                    ack_by = min(crossing[1], command.valid_until) - BRAKE_REACTION_S - peak/self.follower.braking
                    join_ok = self.clock() < ack_by
                    if join_ok and self._timed_transition_link():
                        self._bound_transition_write(ack_by)
            if join_ok and pose_error:
                pairs = self.history[-1][1:3], (command.left_rpm, command.right_rpm)
                join_ok = self.follower.gap_motion_fits(self.follower.route, command.segment_index,
                                                        Pose(*pose), pairs, now, pose_error)
            if join_ok and fast:
                join_ok = (self._acknowledged_route is not None and self.last_pair
                           and min(self.last_pair) > 0 and not pose_error and not self.follower.needs_rejoin_pose
                           and path is None and self.follower.gap_motion_fits(
                               self.follower.route, command.segment_index, Pose(*pose),
                               (self.history[-1][1:3], self.last_pair,
                                (command.left_rpm, command.right_rpm)), now, 0.))
        pose_epoch = world.epoch
        if check is not None:
            check["pose_checked_at"] = self.clock()
        # Pose lookup and the curved residual sweep can take time. Re-read
        # interlocks, wheel age and the live route after those checks.
        if join_ok and path is not None:
            until = self._resume_deadline(path, Pose(*pose), self.clock())
            peak = max(abs(command.left_rpm), abs(command.right_rpm), *map(abs, self.history[-1][1:3]))
            join_ok = self.clock() + BRAKE_REACTION_S + peak/self.follower.braking < min(until, command.valid_until)
        current_session, current_epoch, hazard = self.state.motion_scope(self.clock())
        now = self.clock()
        if check is not None:
            check.update(rechecked_at=now, checks_cpu_ms=(time.thread_time_ns()-cpu_start)/1e6)
        if self.stop.is_set() or hazard:
            raise self.cancel_error("requested" if self.stop.is_set() else hazard)
        if (current_session, current_epoch) != (session, epoch):
            raise self.cancel_error("owner_or_camera_changed")
        if now >= intent.expires_at:
            raise self.cancel_error("execution_changed_or_transaction_expired")
        if pose_epoch != epoch:
            raise self.cancel_error("owner_or_camera_changed")
        if ((pair_start or self._pair_guard_passed is False) and self.history and self.history[-1][3]
                and now - self.history[-1][0] > .15):
            # No register has been sent. Give the wheel-age decision to the
            # scheduler, which can retain the exact old ACK for a checked read
            # or issue its wheel-history STOP before attempting the new pair.
            self._defer_for_feedback(now, None)
        if not has_pose or coverage is not None and not coverage(now, epoch):
            raise self.cancel_error("localization_restarting")
        if not self.history or not self.history[-1][3] or not 0. <= now-self.history[-1][0] <= .15:
            raise self.cancel_error("wheel_history_gap")
        revoked_by = None
        if not join_ok:
            revoked_by = "route_rejoin_or_braking_sweep"
        elif not command.permits_write(self.state.routes.latest(), now):
            revoked_by = "command_route_permission"
        elif self._execution_deadline is not None and now >= self._execution_deadline(self.follower.route):
            revoked_by = "route_execution_deadline"
        elif fast:
            until = min(command.valid_until, self.follower.cruise_until(self.follower.route, now, Pose(*pose),
                        self._acknowledged_route, self.history[-1][1:3], self.last_pair,
                        requested_peak=max(abs(command.left_rpm), abs(command.right_rpm))))
            if now + (self.feedback_slot_guard_s if pair_start else 0.) >= until:
                revoked_by = "straight_cruise_evidence"
        if revoked_by:
            exc = self.cancel_error("new_action_revoked_pair")
            exc.decision_detail = revoked_by
            raise exc
        if pair_start:
            self._reserve_feedback_for_pair(self.clock())
            if (self._bounded_start_until is not None and self.last_pair_wire_s is not None
                    and now - self._recent_speed_span[0] <= RECENT_PAIR_HOLD_S
                    and self._reducing_for_join(command)):
                # This same guard runs once more between wheel registers. Price
                # its current wall time alongside the last two *wire* spans.
                ready = self.clock()
                needed = self.last_pair_wire_s + (ready - guard_started)
                if check is not None:
                    check.update(remaining_pair_ms=(self._bounded_start_until-ready)*1000.,
                                 estimated_pair_ms=needed*1000.)
                if ready + needed >= self._bounded_start_until:
                    self._defer_for_feedback(ready, None)
        elif self._startup_write_window or self._bounded_start_until is not None:
            # The companion gets the remainder of the original write window.
            # Never charge the estimated duration of a whole new pair here.
            peak = max(abs(command.left_rpm), abs(command.right_rpm), *map(abs, self.history[-1][1:3]))
            until = command.valid_until
            if self._execution_deadline is not None:
                until = min(until, self._execution_deadline(self.follower.route))
            brake_at = until - BRAKE_REACTION_S - peak/self.follower.braking
            support = self._deceleration_support
            if support is not None:
                latest = self.state.routes.latest()
                if (latest is None or not latest.segments or latest.revision < support.revision
                        or not command.permits_write(latest, now)):
                    raise self.cancel_error("new_action_revoked_pair")
                brake_at = min(until, self._execution_deadline(support) - BRAKE_REACTION_S - peak/self.follower.braking)
            if self._bounded_start_until is not None:
                self._bounded_start_until = min(self._bounded_start_until, brake_at)
                brake_at = self._bounded_start_until
            if now >= brake_at:
                raise self.cancel_error("execution_braking_budget")
        self._pair_verified_at = now
        if check is not None:
            check["accepted_at"] = self.clock()
        if pair_start:
            self._pair_guard_passed = True

    def tick(self, *, force_hold_reason=None, reserve_feedback=False, reacquire_ended_search=False):
        now = self.clock()
        if self._motor_recovery_hold:
            raise RuntimeError("normal control invoked during motor recovery")
        self.paced_transition_at = None
        prior = self._last_command
        if prior and self.last_pair != (prior.left_rpm, prior.right_rpm):
            self._transition_read = None
            # The wire owner can acknowledge STOP outside tick after a
            # cancelled write. Resume the ramp from that hardware baseline.
            self.follower.sync_acknowledged_pair(self.last_pair)
            self._last_command = self._acknowledged_route = None
        session, epoch, hazard = self.state.motion_scope(now)
        if force_hold_reason == "wheel_history_gap":
            hazard = ("requested" if self.stop.is_set() else hazard) or force_hold_reason
        else:
            hazard = force_hold_reason or ("requested" if self.stop.is_set() else hazard)
        if self._transition_read is not None and not hazard:
            if now >= self._transition_read.ack_by:
                hazard = "transition_braking_budget"
            else:
                self._bound_transition_write(self._transition_read.ack_by)
        feedback = self.history[-1] if self.history else None
        measured = feedback[1:3] if feedback and feedback[3] and 0. <= now-feedback[0] <= .15 else None
        if hazard:
            self._clear(hazard)
            if hazard == "wheel_history_gap":
                self._wheel_gap = ((session, epoch), feedback[0] if feedback else -math.inf)
        # Capture the pose and its frame together; a rebase while reading cannot relabel the pose.
        pose = None if hazard else self.state.world.pose_at(now)
        if epoch != self.state.world.epoch:
            pose = None
        gap = self._wheel_gap
        if gap is not None and gap[0] != (session, epoch):
            self._wheel_gap = gap = None
        restored = (not hazard and gap is not None and pose is not None and measured is not None
                    and self.last_pair == (0, 0) and feedback[0] > gap[1])
        # A successor or a restriction may arrive during pose lookup. Use the
        # latest publication with this pose before deciding what to send.
        route = self.state.routes.latest()
        if restored:
            self.follower.wheel_feedback_restored()
        if (self.follower.feedback_path is not None and not hazard and pose is not None
                and measured is not None and self.last_pair == (0, 0) and (restored or gap is None)):
            self.follower.recover_feedback_path(route, Pose(*pose), measured, now, self._resume_deadline)
        # Keep the wire receipt attached to A. A later identical B can wait
        # for the ordinary refresh, but A still computes speed on every tick.
        offered = route
        if (not hazard and measured is not None and pose is not None and gap is None
                and prior is self._last_command and prior is not None and prior.reason == "tracking"
                and self.last_pair == (prior.left_rpm, prior.right_rpm) and any(self.last_pair)
                and (session, epoch) == (prior.session_id, prior.epoch)
                and now < min(self.last_write + PAIR_REFRESH_S, prior.valid_until)
                and (self._equivalent_offer_until is None or now < self._equivalent_offer_until)
                and self.follower.can_keep_equivalent_offer(
                        route, self._acknowledged_route, now, self._execution_deadline,
                        pose=Pose(*pose), measured=measured, pair=self.last_pair)):
            # A near obstruction can arrive while the two stopping sweeps
            # are checked. Consume that publication in this control cycle.
            current = self.state.routes.latest()
            if current is not route:
                offered = route = current
            elif self.clock() < min(self.last_write + PAIR_REFRESH_S, self._equivalent_offer_until or math.inf, prior.valid_until,
                                    self._execution_deadline(self._acknowledged_route),
                                    self._execution_deadline(route)):
                if self._equivalent_offer_until is None:
                    # Further offers cannot restart the existing refresh window.
                    self._equivalent_offer_until = self.last_write + PAIR_REFRESH_S
                offered = self._acknowledged_route
        command = self.follower.tick(None if hazard else offered, session_id=session, epoch=epoch,
                                     pose=Pose(*pose) if pose is not None else None,
                                     measured_pair=measured, now=now, execution_deadline=self._execution_deadline,
                                     acknowledged_route=self._acknowledged_route, acknowledged_pair=self.last_pair,
                                     route_update_deadline=self._route_update_deadline)
        original_command = command
        retained = (self._retain_acknowledged_pair(command, route, Pose(*pose) if pose is not None else None,
                                                   feedback, now) if not hazard and gap is None else None)
        if retained is not None:
            command = retained
        elif reserve_feedback and not hazard:
            command = self._prepare_start_slot(command, self.clock(), now)
        pair = (command.left_rpm,command.right_rpm)
        reason = hazard or command.reason
        active = self._acknowledged_route if retained is not None else self.follower.route
        deadline = command.valid_until if math.isfinite(command.valid_until) else None
        if active is None:
            plan = ticket = None
        else:
            plan = SimpleNamespace(cap=active.source_cap, map_stamp=active.source_stamp,
                                   action="global_route", target_id=(active.target_session,),
                                   exploration_token=None if active.mode=="follow" else active.mode)
            ticket = SimpleNamespace(execution_id=active.revision, expires_at=deadline)
        previous, self.last_hazard = self.last_hazard, reason
        deferred = any(pair) and now < math.nextafter(self.speed_pair_not_before, -math.inf)
        replacement = any(pair) and (self._last_command is None or self._last_command.revision != command.revision)
        self._pending_command = command
        self._speed_checks = [] if any(pair) else None
        self._first_reservation_at = None
        self._tick_logged_at = self._driver_entered_at = None
        owner = (session, epoch, reason) if not any(pair) and force_hold_reason is None else None
        # A different requested action breaks a stationary run, including a
        # SPEED deferred before touching either motor. An external write or
        # recovery may update last_write outside this tick.
        stopped = self._stop_receipt
        if stopped is not None and (owner != stopped.owner or self.last_write != stopped.last_ack_at):
            self._stop_receipt = stopped = None
        settled_stop = (reason in ("gesture_waiting", "awaiting_route", "route_complete", "route_expired")
                        and self.confirmed_steady_stop(now, owner))
        start_slot = {"settled_stop": True} if settled_stop else {}
        if offered is not route:
            start_slot["equivalent_offer_revision"] = route.revision
        if self._startup_write_window:
            _, pair_s, complete_by = self._startup_write_window
            start_slot = dict(original_pair=(original_command.left_rpm, original_command.right_rpm),
                              start_pair_complete_by=complete_by, start_pair_budget_ms=1000.*pair_s,
                              last_speed_pair_ms=(1000.*self.last_speed_pair_duration_s
                                                  if self.last_speed_pair_duration_s is not None else None),
                              paired_write_samples=len(self._paired_write_samples),
                              feedback_read_budget_ms=1000.*self._restart_read_budget(),
                              last_feedback_read_ms=1000.*self.last_feedback_read[1])
            if self._bounded_start_until is not None:
                start_slot["bounded_start_ack_by"] = self._bounded_start_until
        update_until = self._route_update_deadline(active) if self._route_update_deadline and active else None
        self.log.emit("attue_route_tracking", t=now, session=session, epoch=epoch,
                      revision=command.revision, segment=command.segment_index,
                      fraction=command.segment_fraction, pose=pose, measured_pair=measured,
                      requested_pair=pair, reason=reason,
                      requested_motion_state="moving" if any(pair) else "stopped",
                      verified_forward_cruise=max(map(abs, pair)) > self.limit,
                      route_update_until=update_until if update_until is not None and math.isfinite(update_until) else None,
                      execution_deadline=deadline, **start_slot)
        try:
            write_before = self.last_write
            options = dict(plan=plan, deferred=deferred, reserve_feedback=reserve_feedback,
                           settled_stop=settled_stop,
                           force_hold_reason=force_hold_reason, previous_hazard=previous,
                           refresh_replacement=replacement or self._transition_read is not None)
            if retained is not None:
                # This is an existing hardware setpoint. Do not refresh it or
                # claim the upcoming route was sent until a new pair is delivered.
                self.sequence += 1
                self.log.emit("attue_tick", t=now, sequence=self.sequence, cap=active.source_cap,
                              execution_id=active.revision, execution_expires_at=deadline,
                              left_rpm=pair[0], right_rpm=pair[1], reason=reason,
                              pending_revision=route.revision)
            elif not hazard and self._reducing_for_join(command):
                delivered = self._write_transition(pair, now, ticket, active, options)
                if delivered != pair:
                    self.follower.sync_acknowledged_pair(self.last_pair)
                    self._last_command = self._acknowledged_route = None
                    pair = delivered
            else:
                self._write_pair(pair, reason, now, ticket, active, **options)
            if self.last_write > write_before:
                self._transition_read = None
            if owner is not None and self.last_write > write_before and self.last_pair == (0, 0):
                self._stop_receipt = _StopReceipt(owner, stopped.since if stopped else self.last_write,
                                                  self.last_write)
            if (retained is None and self.last_pair == pair
                    and (not replacement or self.last_write > write_before)):
                if any(pair) and active is not self._acknowledged_route and self.last_write > write_before:
                    self._equivalent_offer_until = None
                self._last_command = command if any(pair) else None
                self._acknowledged_route = active if any(pair) else None
                if any(pair):
                    if self._route_update_deadline is not None and self.last_write > write_before:
                        self._acknowledged_update_until = self._route_update_deadline(active)
                    if self._startup_write_window or self._bounded_start_until is not None:
                        self.feedback_slot_at = min(self.feedback_slot_at, self.last_write)
                    self._acknowledged_leg = self.follower.execution_leg(command.segment_index)
                    recovered_path = self.follower.feedback_path is active
                    self.follower.acknowledge_route(active)
                    if offered is route or self.last_write > write_before:
                        self.state.routes.executing(command.revision)
                    if recovered_path:
                        self.log.emit("attue_feedback_path_resumed", revision=active.revision,
                                      segment=command.segment_index, fraction=command.segment_fraction,
                                      feedback_at=feedback[0], acknowledged_at=self.last_write,
                                      pair=self.last_pair)
            feedback = self.history[-1] if self.history else None
            progress = (self._progress_after_command((session, epoch), pose, feedback)
                        if not hazard and pose is not None and feedback is not None and feedback[3] else None)
            if progress is None:
                self.state.routes.set_motion(None)
            else:
                speeds = feedback[1:3]
                waiting = restored and (active is None or reason in ("route_expired", "braking_for_expiry",
                                                                     "route_departure", "wheel_gap_pose_uncertain"))
                gap_replan = reason == "wheel_gap_pose_uncertain" and previous != reason
                completed = self.follower.completed_route
                if completed is not None and self.last_pair == (0, 0):
                    self.state.routes.set_motion(progress, completed=completed)
                    self.follower.completed_route = None
                    self.log.emit("attue_route_completion_reported", revision=completed.revision,
                                  cap=completed.source_cap, t=self.clock(), feedback_at=feedback[0],
                                  measured_pair=speeds, acknowledged_pair=self.last_pair)
                elif waiting or gap_replan or self.follower.request_settled_replan(speeds, self.last_pair):
                    self.state.routes.set_motion(progress, replan=True)
                else:
                    self.state.routes.set_motion(progress)
                if restored:
                    self._wheel_gap = None
                    self.log.emit("attue_wheel_feedback_restored", session=session, epoch=epoch,
                                  sampled_at=feedback[0], waiting_for_route=waiting,
                                  t=self.clock())
        finally:
            # Keep telemetry out of the interval between the two writes.
            # The RTU receipt on the same sequence has the actual wire spans.
            if (self._speed_checks is not None and self._first_reservation_at is not None
                    and self.clock()-now >= CONTROL_PERIOD_S):
                sequence, reserved_at = self._first_reservation_at
                self.log.emit("attue_speed_guard_timing", sequence=sequence, tick_at=now,
                              tick_logged_at=self._tick_logged_at, first_reservation_at=reserved_at,
                              driver_entered_at=self._driver_entered_at, checks=self._speed_checks)
            self._speed_checks = None
            if self.last_pair != pair or command is not original_command:
                self.follower.sync_acknowledged_pair(self.last_pair)
            self._pending_command = None
            self._startup_write_window = None
            self._bounded_start_until = None
            self._deceleration_support = None
