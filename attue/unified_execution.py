"""Track a versioned map route on measured axle poses. No sensor or motor I/O."""
from dataclasses import dataclass, replace
import math

from .planner import Footprint, Pose, Segment
from .swept_geometry import BRAKE_REACTION_S, MEASURED_BODY


# The planner expands the measured chassis around its nominal path by the
# same tracking allowance the follower uses for a real axle pose. A heading
# error sweeps the long front overhang even when the axle centre is on path.
ROUTE_CLEARANCE_M = .10
_BRAKE_RESERVE_S = BRAKE_REACTION_S + .15  # includes one fresh wheel-feedback interval


def tracking_body(clearance_m):
    if not math.isfinite(clearance_m) or not .03 <= clearance_m <= ROUTE_CLEARANCE_M:
        raise ValueError("invalid route tracking clearance")
    return Footprint(MEASURED_BODY.front + clearance_m, MEASURED_BODY.rear + clearance_m,
                     MEASURED_BODY.width + 2.*clearance_m)


TRACKING_BODY = tracking_body(ROUTE_CLEARANCE_M)


def _corner_displacement(centre_error, yaw_error):
    return centre_error + 2.*MEASURED_BODY.radius*abs(math.sin(yaw_error*.5))


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _source_deadline(route):
    return route.valid_until


@dataclass(frozen=True)
class GlobalRoute:
    session_id: str
    epoch: tuple
    revision: int
    map_revision: int
    start: Pose
    segments: tuple[Segment, ...]
    valid_until: float
    mode: str = "follow"
    reason: str = ""
    restriction_revision: int = 0
    source_cap: int = 0
    source_stamp: float = 0.
    target_session: int = 0
    clearance_m: float = ROUTE_CLEARANCE_M
    speed_limit_rpm: float | None = None
    source_goal: object | None = None
    goal_generation: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "segments", tuple(self.segments))
        tracking_body(self.clearance_m)
        if self.speed_limit_rpm is not None and (not math.isfinite(self.speed_limit_rpm)
                                                 or self.speed_limit_rpm <= 0.):
            raise ValueError("invalid route speed limit")
        if (not self.session_id or not isinstance(self.epoch, tuple)
                or not 0 <= self.restriction_revision <= self.revision or self.map_revision < 0
                or not all(map(math.isfinite, (self.valid_until, self.start.x, self.start.y, self.start.yaw)))
                or any(not all(map(math.isfinite, (s.distance, s.angle))) or not (s.distance or s.angle)
                       for s in self.segments)):
            raise ValueError("invalid global route")

    @property
    def orderly_hold(self):
        """An ordinary following arrival preserves the existing obstacle fence."""
        return (not self.segments and self.reason == "following_distance"
                and self.restriction_revision < self.revision)


@dataclass(frozen=True)
class WheelCommand:
    left_rpm: int
    right_rpm: int
    reason: str
    revision: int | None
    session_id: str | None
    epoch: tuple | None
    valid_until: float
    segment_index: int = 0
    segment_fraction: float = 0.

    def permits_write(self, latest_route, now):
        """Cheap mailbox check before a SPEED pair. Never read the occupancy grid."""
        return (latest_route is not None and self.revision is not None
                and (bool(latest_route.segments) or (latest_route.orderly_hold
                     and self.revision < latest_route.revision))
                and (self.session_id, self.epoch) == (latest_route.session_id, latest_route.epoch)
                and latest_route.restriction_revision <= self.revision <= latest_route.revision
                and now < self.valid_until)


@dataclass(frozen=True)
class ExecutionBudget:
    """Measured path left to the next stop, direction change or wheel reversal."""
    remaining_m: float
    remaining_rad: float
    braking_m: float
    braking_rad: float
    seconds_to_brake: float
    serial_handoff_s: float = 0.


def _angle_fractions(offset, angle):
    # Include endpoints. Usually only one interior angle fits the segment.
    yield 0.
    yield 1.
    low, high = sorted((0., angle))
    first = math.ceil((low - offset) / math.tau)
    last = math.floor((high - offset) / math.tau)
    if first <= last:
        # A constant-curvature primitive can revisit its own start. Choose its
        # first geometric match; continued progress is tracked between ticks.
        yield (offset + (first if angle > 0 else last) * math.tau) / angle


@dataclass(frozen=True)
class _Leg:
    start: Pose
    segment: Segment

    def project(self, pose):
        s = self.segment
        c, sn = math.cos(self.start.yaw), math.sin(self.start.yaw)
        dx, dy = pose.x - self.start.x, pose.y - self.start.y
        x, y = dx*c + dy*sn, -dx*sn + dy*c
        if not s.distance:
            options = _angle_fractions(_wrap(pose.yaw - self.start.yaw), s.angle)
        elif abs(s.angle) < 1e-7:
            options = (min(1., max(0., x / s.distance)),)
        else:
            radius = s.distance / s.angle
            options = _angle_fractions(math.atan2(x / radius, 1. - y / radius), s.angle)
        def error(frac):
            p = s.advance(self.start, frac)
            distance = math.hypot(p.x - pose.x, p.y - pose.y)
            yaw_error = _wrap(p.yaw - pose.yaw)
            return (_corner_displacement(distance, yaw_error), frac, distance, yaw_error, p)
        return min((error(frac) for frac in options), key=lambda item: (item[0], item[1]))



@dataclass(frozen=True)
class _ExecutionLeg:
    path: _Leg
    following_m: float
    following_rad: float

    def remaining(self, fraction):
        arc = self.path.segment
        return (self.following_m + (1.-fraction)*abs(arc.distance),
                self.following_rad + (1.-fraction)*abs(arc.angle))


def _route_legs(route):
    start = route.start
    for s in route.segments:
        yield _Leg(start, s)
        start = s.advance(start)


def segment_join(start, segment, pose):
    """Corner error and progress along one immutable checked arc."""
    error, fraction, *_ = _Leg(start, segment).project(pose)
    return error, fraction


def segment_reached(segment, fraction, wheel_quantum=0.):
    remaining = (1. - fraction) * abs(segment.distance or segment.angle)
    return remaining <= max(.008 if segment.distance else .015, wheel_quantum)


def _join(legs, pose, clearance_m):
    best = None
    for index, leg in enumerate(legs):
        score, frac, distance, yaw_error, _ = leg.project(pose)
        if score <= clearance_m and (best is None or score < best[0] - 1e-5):
            best = (score, index, frac)
    return None if best is None else best[1:]


def route_join(route, pose):
    """Find the reachable segment and fraction from a measured axle pose."""
    return _join(_route_legs(route), pose, route.clearance_m)


def route_remainder(route, pose):
    """Project onto the path. Preserve exact planned curve geometry after the join."""
    legs = tuple(_route_legs(route))
    join = _join(legs, pose, route.clearance_m)
    if join is None:
        return None
    i, fraction = join
    leg = legs[i]
    s = leg.segment
    first = (Segment((1.-fraction)*s.distance, (1.-fraction)*s.angle),) if fraction < 1. else ()
    return s.advance(leg.start, fraction), first + route.segments[i+1:]


def route_leg_remainder(route, pose, index, floor):
    """Return the rest of the already executing leg without joining another leg."""
    for i, leg in enumerate(_route_legs(route)):
        if i != index:
            continue
        error, fraction, _, _, _ = leg.project(pose)
        if error > route.clearance_m or fraction + 1e-5 < floor or fraction >= 1.:
            return None
        segment = leg.segment
        return segment.advance(leg.start, fraction), Segment(
            (1.-fraction)*segment.distance, (1.-fraction)*segment.angle), fraction
    return None


class RouteFollower:
    """Single control-loop owner. Every tick takes a pose in the route's epoch.

    No new publication preserves the path. A hazard withdrawal takes effect
    immediately. Ordinary arrival slows along the path while it still has valid
    motion evidence and room to brake. Progress comes from the measured pose.
    """
    def __init__(self, model, *, max_rpm, accel_rpm_s, brake_rpm_s):
        if not all(math.isfinite(v) and v > 0 for v in (max_rpm, accel_rpm_s, brake_rpm_s)):
            raise ValueError("positive wheel limits required")
        self.model = model
        self.max_rpm = min(max_rpm, model.max_rpm)
        self.acceleration = accel_rpm_s
        self.braking = brake_rpm_s
        self.feedback_path = None
        self._feedback_until = -math.inf
        self._scope = None
        self._seen = -1
        self._map_revision = -1
        self._last_tick = None
        self._setpoint = None
        self.route = None
        self.completed_route = None
        self._unjoined = None
        self._braking_for_join = False
        self._pose_sample = None
        self._pose_yaw_rate = None
        self._replan_after_brake = False
        self._rejoin_route = None
        self._arrival = None
        self._legs = ()
        self._continuation = ()
        self._index = 0
        self._fraction = 0.
        self._idle_reason = "awaiting_route"
        self._deadline = -math.inf

    def stop(self, reason):
        """External pause/fault fences the already seen revision until fresh work."""
        self.feedback_path = None
        self._feedback_until = -math.inf
        self.route = None
        self.completed_route = None
        self._unjoined = None
        self._braking_for_join = False
        self._replan_after_brake = False
        self._rejoin_route = None
        self._arrival = None
        self._legs = ()
        self._deadline = -math.inf
        self._setpoint = None
        self._last_tick = None
        self._idle_reason = reason

    def pause_for_feedback(self, confirmed, command, now):
        """Keep only the cursor of the actual paired path. Its wheel command ends here."""
        if self.feedback_path is not None and (self.route is None or self.route is self.feedback_path):
            # A second late sample may arrive before a restarted pair is written.
            # Retain the measured cursor and the original deadline across that gap.
            self.route = self._rejoin_route = None
            self._idle_reason = "wheel_history_gap"
            self._pose_sample = self._pose_yaw_rate = None
            self._last_tick = self._setpoint = None
            return
        if (confirmed is None or confirmed is not self.route or command is None
                or self._seen != confirmed.revision or command.revision != confirmed.revision
                or self._index != command.segment_index or self._index >= len(self._legs)
                or self._unjoined or self._arrival or self._braking_for_join or self._rejoin_route
                or now >= self._deadline):
            self.stop("wheel_history_gap")
            return
        self.feedback_path = self.route
        self.route = None
        self._feedback_until = self._deadline
        self._idle_reason = "wheel_history_gap"
        self._pose_sample = self._pose_yaw_rate = None
        self._last_tick = self._setpoint = None

    def recover_feedback_path(self, offered, pose, wheels, now, resume_deadline):
        route = self.feedback_path
        if route is None:
            return
        # A newer proposal may already be in the mailbox. Keep the old leg
        # available while the normal handoff tests the new path from this pose.
        until = min(self._feedback_until, resume_deadline(route, pose, now)) if resume_deadline else -math.inf
        if until <= now + BRAKE_REACTION_S + 1. / self.braking:
            self.stop("awaiting_route")
            if offered is not None and offered is not route and offered.segments:
                self._braking_for_join = any(wheels)
            return
        if (now + BRAKE_REACTION_S + max(map(abs, wheels))/self.braking >= until
                or not self._feedback_leg_fits(pose, wheels, now)):
            self.route = self._rejoin_route = None
            self._idle_reason = "awaiting_route"
            self._last_tick = self._setpoint = None
            return
        if self.route is None:
            self.route = self._rejoin_route = route
            self._setpoint = (0., 0.)

    def _feedback_leg_fits(self, pose, wheels, now):
        if self._index >= len(self._legs):
            return False
        leg = self._legs[self._index]
        error, fraction, *_ = leg.project(pose)
        segment = leg.segment
        unit = (self.model.circumference_m/60. if segment.distance else
                abs(self.model.motion(*self._leg_wheels(segment))[1]))
        quantum = unit*(_BRAKE_RESERVE_S + .5/self.braking)
        return (error <= self.feedback_path.clearance_m and fraction + 1.e-5 >= self._fraction
                and not segment_reached(segment, fraction, quantum)
                and self._residual_fits(leg, pose, wheels, self.feedback_path.clearance_m, now))

    def wheel_feedback_restored(self):
        """Retire the old diagnostic without changing the route revision fence."""
        if self.route is None and self._idle_reason == "wheel_history_gap":
            self._idle_reason = "awaiting_route"

    def sync_acknowledged_pair(self, pair):
        """Restore the ramp baseline after a deferred/failed two-wheel delivery.

        Pass None when no complete pair is known. The next tick then uses
        measured wheel speeds. Keep the last tick clock to prevent a retry
        at the same instant from granting a second acceleration allowance.
        """
        if pair is None:
            self._setpoint = None
            return
        if len(pair) != 2 or not all(map(math.isfinite, pair)):
            raise ValueError("invalid acknowledged wheel pair")
        self._setpoint = tuple(pair)

    def _observe_pose(self, now, pose):
        previous = self._pose_sample
        if previous is None or now - previous[0] > .15:
            self._pose_yaw_rate = None
        elif now - previous[0] < .02:
            return
        else:
            self._pose_yaw_rate = _wrap(pose.yaw - previous[1]) / (now - previous[0])
        self._pose_sample = (now, pose.yaw)

    def _residual_fits(self, leg, pose, wheels, clearance, now, *, feedback_horizon=.15):
        # Compare the measured stopping arc with simultaneous progress along
        # this checked leg. On a concentric pivot or a matching translation
        # their common motion consumes path length, not tracking clearance.
        _, fraction, centre_error, yaw_error, _ = leg.project(pose)
        s = leg.segment
        velocity, wheel_yaw = self.model.motion(*wheels)
        horizon = feedback_horizon + BRAKE_REACTION_S + max(map(abs, wheels))/(2.*self.braking)
        latest_yaw = None
        if self._pose_sample is not None and .02 <= now-self._pose_sample[0] <= .15:
            latest_yaw = _wrap(pose.yaw-self._pose_sample[1]) / (now-self._pose_sample[0])
        for yaw in (wheel_yaw, self._pose_yaw_rate, latest_yaw):
            if yaw is None:
                continue
            rate = max(0., velocity/s.distance if s.distance else yaw/s.angle)
            if fraction + rate*horizon > 1.:
                return False
            along, turn = s.distance*rate, s.angle*rate
            # The two headings differ linearly throughout this stopping arc.
            # Bound the full centre and corner error, including the change
            # in translation direction while traversing an arc.
            max_angle = max(abs(yaw_error), abs(yaw_error+(turn-yaw)*horizon))
            chord = 2.*math.sin(.5*min(math.pi, max_angle))
            centre = centre_error + horizon*(abs(velocity-along) + min(abs(velocity), abs(along))*chord)
            if centre + MEASURED_BODY.radius*chord > clearance:
                return False
        return True

    @property
    def needs_rejoin_pose(self):
        return self._rejoin_route is not None

    def permits_rejoin(self, command, pose, wheels, now):
        if self._rejoin_route is None:
            return True
        if self.feedback_path is not None:
            return (self.route is self.feedback_path and command.segment_index == self._index
                    and self._feedback_leg_fits(pose, wheels, now))
        return (self.route is self._rejoin_route and command.segment_index < len(self._legs)
                and self._residual_fits(self._legs[command.segment_index], pose, wheels,
                                        self.route.clearance_m, now))

    def acknowledge_route(self, route):
        if self._rejoin_route is route:
            self._rejoin_route = None
        if self.feedback_path is route:
            self.feedback_path = None

    def request_settled_replan(self, measured_pair, acknowledged_pair):
        """Wake the planner once when coasting ends without a usable join."""
        if (self._braking_for_join and not self._replan_after_brake
                and acknowledged_pair == (0, 0) and max(map(abs, measured_pair)) <= 1.):
            yaw_tolerance = max(abs(self.model.motion(-1., 1.)[1]), abs(self.model.motion(1., -1.)[1]))
            if self._pose_yaw_rate is not None and abs(self._pose_yaw_rate) > yaw_tolerance:
                return False
            self._replan_after_brake = True
            return True
        return False

    def _continues_same_arc(self, offer, pose):
        """Can the rest of the active arc fit along this ordinary replacement?"""
        active = self.route
        if (self._arrival is not None or self._braking_for_join or self._unjoined is not None
                or len(self._legs) != 1 or self._index != 0 or len(offer.segments) != 1
                or active.mode != "follow" or offer.mode != active.mode
                or offer.goal_generation != active.goal_generation or offer.target_session != active.target_session
                or (offer.speed_limit_rpm or self.max_rpm) < (active.speed_limit_rpm or self.max_rpm)):
            return False
        old = self._legs[0]
        new = _Leg(offer.start, offer.segments[0])
        if old.segment.distance * new.segment.distance <= 0.:
            return False
        tolerance = min(active.clearance_m, offer.clearance_m)
        old_error, fraction, _, _, old_start = old.project(pose)
        new_error, step, _, _, new_start = new.project(pose)
        travel = old.segment.distance * (1. - fraction)
        if (max(old_error, new_error) > tolerance or segment_reached(old.segment, fraction)
                or abs(travel) > abs(new.segment.distance) * (1. - step)):
            return False
        # From the two projected poses, heading difference is linear in the
        # signed arc length. Bound both centre drift and front-corner error.
        yaw = _wrap(old_start.yaw - new_start.yaw)
        yaw_end = yaw + travel * (old.segment.angle / old.segment.distance
                                  - new.segment.angle / new.segment.distance)
        chord = 2. * math.sin(.5 * min(math.pi, max(abs(yaw), abs(yaw_end))))
        offset = math.hypot(old_start.x - new_start.x, old_start.y - new_start.y)
        return offset + (abs(travel) + MEASURED_BODY.radius) * chord <= tolerance

    def can_keep_equivalent_offer(self, offer, acknowledged, now, execution_deadline):
        """Continue an already accepted leg when only the offered revision has changed."""
        active = self.route
        if (execution_deadline is None or active is None or active is not acknowledged or not self._legs
                or self._seen != active.revision or self._unjoined is not None
                or self._arrival is not None or self._braking_for_join or self._rejoin_route is not None
                or self.feedback_path is not None or offer is None or offer.revision <= active.revision
                or offer.source_cap != active.source_cap or offer.map_revision != active.map_revision):
            return False
        # Include the source goal, direction, full path, restrictions and all
        # future GlobalRoute fields in the equality test.
        if replace(active, revision=offer.revision) != offer:
            return False
        retained_until = execution_deadline(active)
        return now < retained_until and retained_until == execution_deadline(offer)

    def _accept(self, route, pose, measured_pair, now, execution_deadline, acknowledged_route):
        if (self._scope != (route.session_id, route.epoch) or route.revision < self._seen
                or route.map_revision < self._map_revision):
            return
        if route.revision == self._seen and self._unjoined is None:
            return
        restricted = self.route is not None and route.restriction_revision > self.route.revision
        deadline = execution_deadline(route)
        if (route.revision > self._seen and now >= deadline and not restricted
                and (route.segments or route.orderly_hold)):
            # A late offer cannot replace either the active route or an
            # earlier, still-viable candidate waiting for a measured join.
            return
        # An ordinary same-path offer can be live but too short for even
        # 1 RPM. Keep the acknowledged route eligible and retry the offer on
        # its next evidence update; every tick still evaluates the old path.
        retained = self.route is not None and (self.route is acknowledged_route or self.route is self.feedback_path)
        if (not restricted and retained
                and deadline < now + BRAKE_REACTION_S + 1. / self.braking
                and execution_deadline(self.route) >= now + BRAKE_REACTION_S + 1. / self.braking
                and self._continues_same_arc(route, pose)):
            return
        if route.revision == self._seen:
            if self._unjoined is None or self._unjoined[0].revision != route.revision:
                return
            route, prior_pose = self._unjoined
            if now >= deadline:
                self._unjoined = None
                return
            if (not self._braking_for_join
                    and _corner_displacement(math.hypot(pose.x-prior_pose.x, pose.y-prior_pose.y),
                                             pose.yaw-prior_pose.yaw) < .005):
                return
        self._unjoined = None
        self._seen = route.revision
        self._map_revision = route.map_revision
        if not route.segments:
            if (route.orderly_hold and self.route is not None and self._legs
                    and route.restriction_revision <= self.route.revision):
                self._arrival = route
                return
            self.stop(route.reason or "route_withdrawn")
            self.route = route
            return
        if now >= deadline:
            if restricted:
                self.stop("route_restricted")
            return
        legs = tuple(_route_legs(route))
        join = _join(legs, pose, route.clearance_m)
        if join is None:
            if restricted:
                self.stop("route_restricted")
                self._braking_for_join = True
            elif self.route is None:
                self._idle_reason = "route_unreachable"
            self._unjoined = (route, pose)
            return
        index, fraction = join
        if fraction >= 1. and index + 1 < len(legs):
            index, fraction = index + 1, 0.
        wheels = self._leg_wheels(legs[index].segment)
        opposing = any(goal*old < 0 and abs(old) > 1. for motion in (measured_pair, self._setpoint or measured_pair)
                       for goal, old in zip(wheels, motion))
        rejoining = self._braking_for_join or self._rejoin_route is not None or self.feedback_path is not None
        if opposing or (rejoining and (deadline-now <= BRAKE_REACTION_S+1./self.braking
                        or not self._residual_fits(legs[index], pose, measured_pair, route.clearance_m, now))):
            # The old, acknowledged motion must brake on its own checked
            # geometry. A restricted old route can only issue STOP.
            if restricted:
                self.stop("route_restricted")
            elif self.route is None:
                self._idle_reason = "wheel_transition"
            self._arrival = None
            self._braking_for_join = True
            self._unjoined = (route, pose)
            return
        if self.feedback_path is not route:
            self.feedback_path = None
        self._rejoin_route = route if rejoining else None
        self._braking_for_join = self._replan_after_brake = False
        self.route = route
        self._arrival = None
        self._legs = legs
        # Accumulate nominal travel only while the wheels can keep turning in
        # the same direction. A tight curve can reverse even a forward leg's
        # inner wheel. The next pivot or direction change owns a separate budget.
        self._continuation = [(0., 0.)] * len(legs)
        wheel_directions = [self._leg_wheels(leg.segment) for leg in legs]
        for i in range(len(legs) - 2, -1, -1):
            a, b = legs[i].segment, legs[i + 1].segment
            if ((a.distance*b.distance > 0 or not (a.distance or b.distance) and a.angle*b.angle > 0)
                    and all(x*y >= 0 for x, y in zip(wheel_directions[i], wheel_directions[i+1]))):
                travel, turn = self._continuation[i+1]
                self._continuation[i] = (abs(b.distance)+travel, abs(b.angle)+turn)
        self._index, self._fraction = index, fraction

    def _leg_wheels(self, segment):
        if not segment.distance:
            return (-1., 1.) if segment.angle > 0 else (1., -1.)
        v = math.copysign(self.max_rpm*self.model.circumference_m/60., segment.distance)
        return self.model.wheels(v, v*segment.angle/segment.distance)

    def execution_leg(self, index):
        """Snapshot the checked arc and compatible suffix when a pair is acknowledged."""
        if 0 <= index < len(self._legs):
            return _ExecutionLeg(self._legs[index], *self._continuation[index])
        return None

    def execution_budget(self, measured_pair, acknowledged_pair, *, serial_handoff_s=0., location=None):
        """Estimate when the faster of actual and acknowledged motion needs to brake."""
        checked, fraction = location if location is not None else (self.execution_leg(self._index), self._fraction)
        if checked is None:
            return None
        travel, turn = checked.remaining(fraction)
        leg = checked.path.segment
        brake = [0., 0.]
        rate = [0., 0.]
        for pair in (measured_pair, acknowledged_pair):
            horizon = _BRAKE_RESERVE_S + max(map(abs, pair))/(2.*self.braking)
            for axis, speed in enumerate(self.model.motion(*pair)):
                rate[axis] = max(rate[axis], abs(speed))
                brake[axis] = max(brake[axis], abs(speed)*horizon)
        # An arc may consume its remaining turn before its translation when
        # actual wheel rates differ from the commanded curvature.
        seconds = math.inf
        for axis, (movement, remaining) in enumerate(((leg.distance, travel), (leg.angle, turn))):
            if movement and rate[axis]:
                seconds = min(seconds, max(0., remaining-brake[axis])/rate[axis])
        return ExecutionBudget(travel, turn, *brake, seconds, serial_handoff_s)

    def _command(self, pair, reason):
        r = self.route
        return WheelCommand(*pair, reason, None if r is None else r.revision,
                            None if r is None else r.session_id, None if r is None else r.epoch,
                            self._deadline, self._index, self._fraction)

    def _zero(self, reason):
        self._setpoint = (0., 0.) if self._braking_for_join else None
        if self._arrival is not None:
            arrival = self._arrival
            self.stop(arrival.reason)
            self.route = arrival
        return self._command((0, 0), reason)

    def tick(self, route, *, session_id, epoch, pose, measured_pair, now, execution_deadline=None,
             acknowledged_route=None):
        if (session_id, epoch) != self._scope:
            self.stop("awaiting_route")
            self._pose_sample = self._pose_yaw_rate = None
            self._scope = (session_id, epoch)
            self._seen = self._map_revision = -1
        if (pose is None or measured_pair is None or len(measured_pair) != 2
                or not all(map(math.isfinite, (pose.x, pose.y, pose.yaw, *measured_pair, now)))):
            self._pose_sample = None
            return self._zero("pose_or_feedback_unavailable")
        self._observe_pose(now, pose)
        if execution_deadline is None:
            execution_deadline = _source_deadline
        if route is not None:
            self._accept(route, pose, measured_pair, now, execution_deadline, acknowledged_route)
        if self._unjoined is not None and self._unjoined[0] is not route:
            self._accept(self._unjoined[0], pose, measured_pair, now, execution_deadline, acknowledged_route)
        if self.route is None or not self._legs:
            return self._zero(self._idle_reason)
        self._deadline = execution_deadline(self.route)
        if self.route is self.feedback_path:
            self._deadline = min(self._deadline, self._feedback_until)
        if now >= self._deadline:
            # Preserve the revision for diagnostics. Once the motor observed
            # exhaustion, only a newly published revision may restore geometry.
            self._legs = ()
            self._idle_reason = "route_expired"
            return self._zero(self._idle_reason)
        dt = .05 if self._last_tick is None else max(0., min(.1, now - self._last_tick))
        self._last_tick = now
        while self._index < len(self._legs):
            leg = self._legs[self._index]
            s = leg.segment
            corner_error, fraction, _, yaw_error, on_route = leg.project(pose)
            if corner_error > self.route.clearance_m:
                return self._zero("route_departure")
            self._fraction = max(self._fraction, fraction)
            linear = bool(s.distance)
            positive_unit = (self.model.circumference_m/60. if linear else
                             abs(self.model.motion(-1.,1.)[1] if s.angle>0 else self.model.motion(1.,-1.)[1]))
            # The motor accepts integer RPM. An endpoint inside the stopping
            # distance of the smallest command cannot be approached further.
            quantum = positive_unit*(_BRAKE_RESERVE_S + .5/self.braking)
            if not segment_reached(s, self._fraction, quantum):
                break
            self._index += 1
            self._fraction = 0.
        else:
            # The geometric endpoint stays consumed even if a later pose
            # projects a few millimetres back onto the last arc.
            completed = self.route
            self._legs = ()
            self._idle_reason = "route_complete"
            command = self._zero(self._idle_reason)
            # _zero may install a newer arrival hold in the same tick.
            self.completed_route = completed
            return command

        if linear:
            unit = self.model.circumference_m / 60.
            v = math.copysign(self.max_rpm * unit, s.distance)
            # Correct modest lateral/heading error without cutting across future legs.
            lateral = (-(pose.x-on_route.x)*math.sin(on_route.yaw)
                       + (pose.y-on_route.y)*math.cos(on_route.yaw))
            correction = yaw_error / .35 - math.copysign(1., v)*lateral/.12
            w = v * (s.angle / s.distance + math.copysign(1., v)*correction)
        else:
            unit = abs(self.model.motion(-1., 1.)[1] if s.angle > 0 else self.model.motion(1., -1.)[1])
            v = 0.
            w = math.copysign(unit * min(9., self.max_rpm), s.angle)
        desired = self.model.wheels(v, w)
        peak = max(abs(r) for r in desired)
        if not peak:
            return self._zero("route_below_resolution")
        # Translation and yaw are proportional to peak RPM along this curve.
        progress_per_rpm = abs(self.model.motion(*desired)[0 if linear else 1]) / peak
        if progress_per_rpm <= 0.:
            return self._zero("route_below_resolution")
        available = self.execution_leg(self._index).remaining(self._fraction)[0 if linear else 1]
        reaction = _BRAKE_RESERVE_S
        stopping_limit = self.braking * (math.sqrt(reaction**2 + 2.*available /
                                        (progress_per_rpm * self.braking)) - reaction)
        lease_limit = self.braking * max(0., self._deadline - now - BRAKE_REACTION_S)
        # The axle must shed its previous motion at the end of an actual
        # pivot/translation or reversal, including a slow motor's response.
        # Compatible legs share one terminal budget, including straight joins.
        measured_rate = self.model.motion(*measured_pair)[0 if linear else 1]
        closing_rate = max(0., measured_rate * math.copysign(1., s.distance if linear else s.angle))
        terminal_limit = max(1., (available - .30*closing_rate) / (.55 * progress_per_rpm))
        speed_limit = self.route.speed_limit_rpm or self.max_rpm
        peak_limit = min(self.max_rpm, speed_limit, stopping_limit, lease_limit, terminal_limit)
        if peak_limit < 1.:
            return self._zero("braking_for_expiry" if lease_limit < 1. else "braking_for_endpoint")
        scale = min(1., peak_limit/peak)
        target = tuple(r*scale for r in desired)
        current = self._setpoint if self._setpoint is not None else measured_pair
        # Brake the existing pair together while a wheel still has significant
        # measured motion in the opposite direction. Holding just that wheel at
        # zero while accelerating its peer would introduce an unplanned pivot.
        if self._arrival is not None or self._braking_for_join or any(
                goal*measured < 0 and abs(measured)>1. for goal, measured in zip(target, measured_pair)):
            target = (0., 0.)
        fraction = 1.
        for old, goal in zip(current, target):
            rate = self.acceleration if abs(goal) > abs(old) else self.braking
            if goal != old:
                fraction = min(fraction, rate*dt / abs(goal-old))
        # A common interpolation factor preserves the planned curvature when
        # starting or changing magnitude. Ramping each wheel independently
        # produces a straight launch on a requested arc.
        new = tuple(old+fraction*(goal-old) for old, goal in zip(current, target))
        # The normal ramp may leave a residual speed after a sudden reduction
        # of the time/distance budget. A hold never extends that budget.
        if self._arrival is not None or self._braking_for_join:
            new_peak = max(map(abs, new))
            capped = math.floor(peak_limit)
            if new_peak > capped:
                new = tuple(r*capped/new_peak for r in new)
        self._setpoint = new
        pair = tuple(round(max(-self.max_rpm, min(self.max_rpm, r))) for r in new)
        if self._arrival is not None:
            return self._command(pair, "following_distance_braking") if any(pair) else self._zero("following_distance")
        if self._braking_for_join:
            return self._command(pair, "wheel_transition")
        return self._command(pair, "tracking" if any(pair) else "wheel_transition")
