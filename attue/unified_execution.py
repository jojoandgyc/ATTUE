"""Track a versioned map route on measured axle poses. No sensor or motor I/O."""
from dataclasses import dataclass, replace
import math

from .planner import Footprint, Pose, Segment
from .swept_geometry import BRAKE_REACTION_S, MEASURED_BODY


# The planner expands the measured chassis around its nominal path by the
# same tracking allowance the follower uses for a real axle pose. A heading
# error sweeps the long front overhang even when the axle centre is on path.
ROUTE_CLEARANCE_M = .10
FORWARD_CRUISE_RPM = 100
FORWARD_CRUISE_STAGES = (24, 35, 45, 65)
_STAGED_SWEEP_M = (.0, .45, .60, .85)
_FORWARD_CURVATURE_RAD_M = .20
_BRAKE_RESERVE_S = BRAKE_REACTION_S + .15  # includes one fresh wheel-feedback interval


def gentle_forward_arc(segment):
    """Allow forward arcs with a radius of at least five metres."""
    return segment.distance > 0. and abs(segment.angle) <= _FORWARD_CURVATURE_RAD_M*segment.distance


def forward_cruise_route(route):
    """Only one sufficiently long, unrestricted follow arc can earn cruise evidence."""
    return (route is not None and route.mode == 'follow' and len(route.segments) == 1
            and route.speed_limit_rpm is None and route.reason in ('follow_station', 'global_first_leg')
            and route.segments[0].distance >= _STAGED_SWEEP_M[1] and gentle_forward_arc(route.segments[0]))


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
    # Oldest capture used to place this route relative to the axle.
    pose_reference_at: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "segments", tuple(self.segments))
        tracking_body(self.clearance_m)
        if self.pose_reference_at is not None and not math.isfinite(self.pose_reference_at):
            raise ValueError("invalid route pose reference")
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
        # Keep the existing along-route reference and progress ordering. At
        # that reference use the displacement of the actual rigid chassis:
        # translation and rotation can move a particular corner in opposite
        # directions. Their sum of magnitudes is only an upper bound.
        selected = min((error(frac) for frac in options), key=lambda item: (item[0], item[1]))
        _, fraction, distance, yaw_error, reference = selected
        if not distance or not yaw_error:
            return selected
        dx, dy = pose.x-reference.x, pose.y-reference.y
        dc = math.cos(pose.yaw)-math.cos(reference.yaw)
        ds = math.sin(pose.yaw)-math.sin(reference.yaw)
        corner_error = max(math.hypot(dx+dc*x-ds*y, dy+ds*x+dc*y)
                           for x in (-MEASURED_BODY.rear, MEASURED_BODY.front)
                           for y in (-MEASURED_BODY.width*.5, MEASURED_BODY.width*.5))
        return corner_error, fraction, distance, yaw_error, reference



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
        score, frac, _, _, reference = leg.project(pose)
        if score <= clearance_m and (best is None or score < best[0] - 1e-5):
            best = (score, index, frac, reference)
    return None if best is None else best[1:]


def route_join(route, pose):
    """Find the reachable segment and fraction from a measured axle pose."""
    joined = _join(_route_legs(route), pose, route.clearance_m)
    return None if joined is None else joined[:2]


def route_remainder(route, pose):
    """Project onto the path. Preserve exact planned curve geometry after the join."""
    join = _join(_route_legs(route), pose, route.clearance_m)
    if join is None:
        return None
    i, fraction, reference = join
    s = route.segments[i]
    first = (Segment((1.-fraction)*s.distance, (1.-fraction)*s.angle),) if fraction < 1. else ()
    return reference, first + route.segments[i+1:]


def route_leg_remainder(route, pose, index, floor):
    """Return the rest of the already executing leg without joining another leg."""
    for i, leg in enumerate(_route_legs(route)):
        if i != index:
            continue
        error, fraction, _, _, reference = leg.project(pose)
        if error > route.clearance_m or fraction + 1e-5 < floor or fraction >= 1.:
            return None
        segment = leg.segment
        return reference, Segment(
            (1.-fraction)*segment.distance, (1.-fraction)*segment.angle), fraction
    return None


class RouteFollower:
    """Single control-loop owner. Every tick takes a pose in the route's epoch.

    No new publication preserves the path. A hazard withdrawal takes effect
    immediately. Ordinary arrival slows along the path while it still has valid
    motion evidence and room to brake. Progress comes from the measured pose.
    """
    def __init__(self, model, *, max_rpm, accel_rpm_s, brake_rpm_s, gap_pose_error=None,
                 forward_cruise_rpm=None, straight_cruise_deadline=None, forward_follow_accel_scale=1.,
                 forward_follow_pace=None):
        if not all(math.isfinite(v) and v > 0 for v in (max_rpm, accel_rpm_s, brake_rpm_s, forward_follow_accel_scale)):
            raise ValueError("positive wheel limits required")
        self.model = model
        self.max_rpm = min(max_rpm, model.max_rpm)
        self.forward_cruise_rpm = (self.max_rpm if forward_cruise_rpm is None else
                                   min(FORWARD_CRUISE_RPM, forward_cruise_rpm, model.max_rpm))
        self._straight_cruise_deadline = straight_cruise_deadline
        self._forward_follow_pace = forward_follow_pace
        self.acceleration = accel_rpm_s
        self.forward_acceleration = accel_rpm_s * forward_follow_accel_scale
        self.braking = brake_rpm_s
        self._gap_pose_error = gap_pose_error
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
                and self._residual_fits(leg, pose, wheels, self.feedback_path.clearance_m, now,
                                        pose_error=self.route_pose_error(self.feedback_path)))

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

    def route_pose_error(self, route):
        if self._gap_pose_error is None or route is None:
            return 0.
        reference = route.pose_reference_at if route.pose_reference_at is not None else route.source_stamp
        error = self._gap_pose_error(route.epoch, reference)
        return error if math.isfinite(error) and error >= 0. else math.inf

    def _residual_fits(self, leg, pose, wheels, clearance, now, *, feedback_horizon=.15, pose_error=0.):
        # Compare the measured stopping arc with simultaneous progress along
        # this checked leg. On a concentric pivot or a matching translation
        # their common motion consumes path length, not tracking clearance.
        _, fraction, centre_error, yaw_error, _ = leg.project(pose)
        s = leg.segment
        velocity, wheel_yaw = self.model.motion(*wheels)
        horizon = feedback_horizon + BRAKE_REACTION_S + max(map(abs, wheels))/(2.*self.braking)
        if pose_error:
            if pose_error >= clearance:
                return False
            # The axle may already be ahead by the position error. On a pivot
            # reserve the corresponding angular error at the farthest corner.
            angle_error = 2.*math.asin(pose_error/(2.*MEASURED_BODY.radius))
            fraction += pose_error/abs(s.distance) if s.distance else angle_error/abs(s.angle)
            # Heading uncertainty can also displace the axle as the wheels coast.
            clearance -= pose_error*(1. + abs(velocity)*horizon/MEASURED_BODY.radius)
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

    def gap_motion_fits(self, route, index, pose, pairs, now, error, *, legs=None):
        """Check the coast of both measured and commanded wheels on this checked curve."""
        legs = self._legs if legs is None else legs
        if not 0 <= index < len(legs):
            return False
        leg = legs[index]
        distance, angle = leg.segment.distance, leg.segment.angle
        # Consecutive pieces of the same geometric arc have no physical stop
        # at their shared endpoint. Never extend a sweep across a change of curve.
        for following in legs[index+1:]:
            next_arc = following.segment
            if distance:
                if (next_arc.distance * distance <= 0.
                        or not math.isclose(next_arc.angle/next_arc.distance, angle/distance,
                                            rel_tol=0., abs_tol=1.e-12)):
                    break
            elif next_arc.distance or next_arc.angle*angle <= 0.:
                break
            if abs(angle+next_arc.angle) >= math.tau:
                break
            distance += next_arc.distance
            angle += next_arc.angle
        if (distance, angle) != (leg.segment.distance, leg.segment.angle):
            leg = _Leg(leg.start, Segment(distance, angle))
        return all(
            self._residual_fits(leg, pose, pair, route.clearance_m, now, pose_error=error) for pair in pairs)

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

    def can_keep_equivalent_offer(self, offer, acknowledged, now, execution_deadline,
                                  *, pose=None, measured=None, pair=None):
        """Keep the original receipt while both routes still cover the same motion."""
        active = self.route
        if (execution_deadline is None or active is None or active is not acknowledged or not self._legs
                or self._seen != active.revision or self._unjoined is not None
                or self._arrival is not None or self._braking_for_join or self._rejoin_route is not None
                or self.feedback_path is not None or offer is None or offer.revision <= active.revision
                or offer.source_cap != active.source_cap or offer.map_revision < active.map_revision):
            return False
        retained_until = execution_deadline(active)
        if now >= retained_until or retained_until != execution_deadline(offer):
            return False
        if replace(active, revision=offer.revision) == offer:
            return True
        # A freshly mapped search pivot can begin at a later axle pose yet
        # end at exactly the same heading. Keep A only while both checked
        # sweeps still contain the actual axle, wheels and stopping motion.
        if (pose is None or measured is None or not pair or pair[0] != -pair[1] or not pair[0]
                or active.reason != 'search_heading' or active.mode != 'search' or active.source_goal is None
                or len(active.segments) != 1 or len(offer.segments) != 1
                or replace(active, revision=offer.revision, map_revision=offer.map_revision,
                           start=offer.start, segments=offer.segments) != offer):
            return False
        old, new = self._legs[0], _Leg(offer.start, offer.segments[0])
        target_heading_change = _wrap(offer.start.yaw + new.segment.angle - active.start.yaw - old.segment.angle)
        if (old.segment.distance or new.segment.distance or old.segment.angle*new.segment.angle <= 0.
                or abs(target_heading_change) > 1.e-8
                or any(w*v <= 0. for w, v in zip(measured, pair))
                or self.model.motion(*pair)[1]*new.segment.angle <= 0.):
            return False
        old_error, old_fraction, *_ = old.project(pose)
        new_error, new_fraction, *_ = new.project(pose)
        old_turn = old.segment.angle * (1. - old_fraction)
        new_turn = new.segment.angle * (1. - new_fraction)
        if (max(old_error, new_error) > active.clearance_m or old_fraction + 1.e-8 < self._fraction
                or not math.isclose(old_turn, new_turn, abs_tol=1.e-8, rel_tol=0.)
                or self.route_pose_error(active) or self.route_pose_error(offer)):
            return False
        return all(self._residual_fits(leg, pose, wheels, active.clearance_m, now)
                   for leg in (old, new) for wheels in (measured, pair))

    def cruise_until(self, route, now, pose, acknowledged_route, measured, acknowledged_pair, *, requested_peak=None):
        peak = max(self.forward_cruise_rpm if requested_peak is None else requested_peak,
                   *map(abs, measured), *map(abs, acknowledged_pair))
        stop_distance = peak*self.model.circumference_m/60. * (_BRAKE_RESERVE_S + peak/(2.*self.braking))
        if self.forward_cruise_rpm in FORWARD_CRUISE_STAGES[1:] and peak > FORWARD_CRUISE_STAGES[0]:
            minimum = _STAGED_SWEEP_M[-1]
            for lower, upper, near, far in zip(FORWARD_CRUISE_STAGES, FORWARD_CRUISE_STAGES[1:],
                                               _STAGED_SWEEP_M, _STAGED_SWEEP_M[1:]):
                if peak <= upper:
                    minimum = near+(far-near)*(peak-lower)/(upper-lower)
                    break
            stop_distance = max(stop_distance, minimum)
        return self._straight_cruise_deadline(route, now, pose, acknowledged_route, stop_distance)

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
            if (not self._braking_for_join and not self.route_pose_error(route)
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
        pose_error = self.route_pose_error(route)
        join = _join(legs, pose, route.clearance_m - pose_error)
        if join is not None and pose_error and not self.gap_motion_fits(
                route, join[0], pose, (measured_pair, self._setpoint or measured_pair), now, pose_error, legs=legs):
            join = None
        if join is None:
            if restricted:
                self.stop("route_restricted")
                self._braking_for_join = True
            elif self.route is None:
                self._idle_reason = "route_unreachable"
            self._unjoined = (route, pose)
            return
        index, fraction, _ = join
        if fraction >= 1. and index + 1 < len(legs):
            index, fraction = index + 1, 0.
        wheels = self._leg_wheels(legs[index].segment)
        opposing = any(goal*old < 0 and abs(old) > 1. for motion in (measured_pair, self._setpoint or measured_pair)
                       for goal, old in zip(wheels, motion))
        rejoining = self._braking_for_join or self._rejoin_route is not None or self.feedback_path is not None
        if opposing or (rejoining and (deadline-now <= BRAKE_REACTION_S+1./self.braking
                        or not self._residual_fits(legs[index], pose, measured_pair, route.clearance_m, now,
                                                   pose_error=pose_error))):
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

    def crossover_pair(self, offered, pose, measured, acknowledged, now, deadline, *,
                       brake_step=None, requested=None):
        """Join a pivot and a forward arc by bringing only the changing wheel to neutral."""
        active = self.route
        if (not self._braking_for_join or self._arrival or not self._unjoined or not acknowledged
                or self.feedback_path is not None or self._rejoin_route is not None
                or active is None or offered is None or self._index != 0 or len(self._legs) != 1
                or not offered.segments or active.revision >= offered.revision
                or offered.restriction_revision > active.revision
                or (active.goal_generation is not None and offered.goal_generation is not None
                    and active.goal_generation != offered.goal_generation)
                or (active.session_id, active.epoch, active.target_session) !=
                   (offered.session_id, offered.epoch, offered.target_session)):
            return None
        departing = self._legs[0]
        entering = _Leg(offered.start, offered.segments[0])
        a, b = departing.segment, entering.segment
        if (a.angle*b.angle <= 0. or bool(a.distance) == bool(b.distance)
                or min(a.distance, b.distance) < 0.):
            return None
        # Both arcs turn the same way. The outer wheel continues forward while
        # the inner one goes to neutral; reversing it needs a subsequent sample.
        outer = 1 if a.angle > 0. else 0
        inner = 1 - outer
        leaving, arriving = self._leg_wheels(a), self._leg_wheels(b)
        if (leaving[inner]*arriving[inner] >= 0. or acknowledged[outer] <= 0
                or measured[outer] < -1. or leaving[inner]*acknowledged[inner] < 0.
                or (measured[inner]*leaving[inner] < 0. and abs(measured[inner]) > 1.)):
            return None
        if requested is None:
            pair = list(acknowledged)
            pair[inner] = round(math.copysign(max(0., abs(pair[inner])-brake_step), pair[inner]))
            requested = tuple(pair)
        if (requested[outer] != acknowledged[outer] or requested[inner]*acknowledged[inner] < 0
                or abs(requested[inner]) > abs(acknowledged[inner])):
            return None
        until = min(deadline(active), deadline(offered))
        peak = max(*map(abs, measured), *map(abs, acknowledged))
        if (min(active.speed_limit_rpm or self.max_rpm, offered.speed_limit_rpm or self.max_rpm) < peak
                or now + _BRAKE_RESERVE_S + peak/self.braking >= until):
            return None
        for route, leg in ((active, departing), (offered, entering)):
            error = self.route_pose_error(route)
            if not all(self._residual_fits(leg, pose, pair, route.clearance_m, now, pose_error=error)
                       for pair in (measured, acknowledged, requested)):
                return None
        return requested, until

    def execution_leg(self, index):
        """Snapshot the checked arc and compatible suffix when a pair is acknowledged."""
        if 0 <= index < len(self._legs):
            return _ExecutionLeg(self._legs[index], *self._continuation[index])
        return None

    def execution_budget(self, measured_pair, acknowledged_pair, *, serial_handoff_s=0., location=None,
                         pose_error=0.):
        """Estimate when the faster of actual and acknowledged motion needs to brake."""
        checked, fraction = location if location is not None else (self.execution_leg(self._index), self._fraction)
        if checked is None:
            return None
        travel, turn = checked.remaining(fraction)
        if pose_error:
            travel = max(0., travel-pose_error)
            turn = max(0., turn-2.*math.asin(min(1.,pose_error/(2.*MEASURED_BODY.radius))))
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
             acknowledged_route=None, acknowledged_pair=None, route_update_deadline=None):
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
        pose_error = self.route_pose_error(self.route)
        while self._index < len(self._legs):
            leg = self._legs[self._index]
            s = leg.segment
            corner_error, fraction, _, yaw_error, on_route = leg.project(pose)
            if corner_error > self.route.clearance_m:
                return self._zero("route_departure")
            if pose_error and corner_error + pose_error >= self.route.clearance_m:
                return self._zero("wheel_gap_pose_uncertain")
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

        cruise_until = -math.inf
        forward_tracking = (acknowledged_route is not None and self._arrival is None and not self._braking_for_join
                and self._rejoin_route is None and self._unjoined is None and not pose_error
                and self.feedback_path is None and acknowledged_pair and min(acknowledged_pair) > 0
                and min(measured_pair) >= 0 and gentle_forward_arc(s))
        acceleration = self.acceleration
        if (forward_tracking and min(measured_pair) > 0 and self.route.mode == 'follow'
                and self.route.reason in ('follow_station', 'global_first_leg')
                and self.route.speed_limit_rpm is None and self.route is acknowledged_route
                and getattr(self.route.source_goal, 'evidence_kind', None) == 'metric'):
            acceleration = self.forward_acceleration
        if (forward_tracking and forward_cruise_route(self.route)
                and self.forward_cruise_rpm > self.max_rpm and self._straight_cruise_deadline is not None):
            # Only the next ramped pair can reach the wire during this tick. On a
            # collinear handoff, reserve its stop inside the already observed arc.
            next_peak = min(self.forward_cruise_rpm, math.ceil(max(acknowledged_pair) + acceleration*dt))
            cruise_until = min(self._deadline, self.cruise_until(self.route, now, pose, acknowledged_route,
                                                                 measured_pair, acknowledged_pair,
                                                                 requested_peak=next_peak))
        cruising = cruise_until-now > _BRAKE_RESERVE_S
        motion_limit = self.forward_cruise_rpm if cruising else self.max_rpm
        pace = (self._forward_follow_pace(self.route, now, pose)
                if forward_tracking and self._forward_follow_pace is not None else None)
        if linear:
            unit = self.model.circumference_m / 60.
            v = math.copysign(motion_limit * unit, s.distance)
            if pace is not None:
                v = min(v, pace)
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
        if pose_error:
            along_error = pose_error if linear else 2.*math.asin(pose_error/(2.*MEASURED_BODY.radius))
            available = max(0., available-along_error)
        reaction = _BRAKE_RESERVE_S
        stopping_limit = self.braking * (math.sqrt(reaction**2 + 2.*available /
                                        (progress_per_rpm * self.braking)) - reaction)
        lease_limit = self.braking * max(0., self._deadline - now - BRAKE_REACTION_S)
        # A scheduling timeout alone must not slow a moving pair on the same reviewed arc.
        # Hold at most the last hardware ACK. Project both it and actual wheel motion through
        # braking; the physical endpoint, tracking envelope and any live restriction still apply.
        if (self.route is acknowledged_route and acknowledged_pair and any(acknowledged_pair)
                and self._arrival is None and not self._braking_for_join
                and route_update_deadline is not None and self._deadline > route_update_deadline(self.route)
                and lease_limit < max(map(abs, acknowledged_pair))
                and self.gap_motion_fits(self.route, self._index, pose, (measured_pair, acknowledged_pair),
                                         now, pose_error)):
            lease_limit = max(map(abs, acknowledged_pair))
        # The axle must shed its previous motion at the end of an actual
        # pivot/translation or reversal, including a slow motor's response.
        # Compatible legs share one terminal budget, including straight joins.
        measured_rate = self.model.motion(*measured_pair)[0 if linear else 1]
        closing_rate = max(0., measured_rate * math.copysign(1., s.distance if linear else s.angle))
        terminal_limit = max(1., (available - .30*closing_rate) / (.55 * progress_per_rpm))
        speed_limit = self.route.speed_limit_rpm or motion_limit
        if cruising:
            # The next decision can order braking when evidence expires. Reserve
            # the entire stop along observed geometry before releasing this pair.
            # The write itself must finish within the original capture/goal lease.
            spatial_peak = min(motion_limit, speed_limit, stopping_limit, terminal_limit, peak)
            trial = tuple(round(r*spatial_peak/peak) for r in desired)
            if (min(trial) > 0 and self.gap_motion_fits(self.route, self._index, pose,
                    (measured_pair, acknowledged_pair, trial), now, 0.)):
                lease_limit = motion_limit
                self._deadline = cruise_until
            else:
                motion_limit = self.max_rpm
        peak_limit = min(motion_limit, speed_limit, stopping_limit, lease_limit, terminal_limit)
        if peak_limit < 1.:
            return self._zero("braking_for_expiry" if lease_limit < 1. else "braking_for_endpoint")
        if (self._braking_for_join and self.route is acknowledged_route and acknowledged_pair
                and max(map(abs, acknowledged_pair)) <= min(lease_limit, motion_limit, speed_limit)):
            crossover = self.crossover_pair(route, pose, measured_pair, acknowledged_pair, now,
                                            execution_deadline, brake_step=dt*self.braking)
            if crossover is not None:
                pair, until = crossover
                progress_rate = abs(self.model.motion(*pair)[0 if linear else 1])
                if progress_rate <= progress_per_rpm * peak_limit:
                    self._deadline = min(self._deadline, until)
                    self._setpoint = pair
                    return self._command(pair, "wheel_crossover")
        scale = min(1., peak_limit/peak)
        target = tuple(r*scale for r in desired)
        current = (acknowledged_pair if cruising else
                   self._setpoint if self._setpoint is not None else measured_pair)
        # Brake the existing pair together while a wheel still has significant
        # measured motion in the opposite direction. Holding just that wheel at
        # zero while accelerating its peer would introduce an unplanned pivot.
        if self._arrival is not None or self._braking_for_join or any(
                goal*measured < 0 and abs(measured)>1. for goal, measured in zip(target, measured_pair)):
            target = (0., 0.)
        # Extra forward slew starts at the last paired write, and applies only
        # while both wheel targets are still building in the same direction.
        if acceleration != self.acceleration:
            if all(goal >= ack for goal, ack in zip(target, acknowledged_pair)):
                current = acknowledged_pair
            else:
                acceleration = self.acceleration
        fraction = 1.
        for old, goal in zip(current, target):
            rate = acceleration if abs(goal) > abs(old) else self.braking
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
        # Scale both wheels together if a straight authorization was withdrawn.
        # Ramps and send pacing may only use a currently authorized pair.
        scale = min(1., motion_limit / max(1., *map(abs, new)))
        self._setpoint = tuple(r*scale for r in new)
        pair = tuple(round(r) for r in self._setpoint)
        if max(map(abs, pair)) > self.max_rpm and not self.gap_motion_fits(
                self.route, self._index, pose, (measured_pair, acknowledged_pair, pair), now, 0.):
            return self._zero("braking_for_endpoint")
        if pose_error and not self.gap_motion_fits(self.route, self._index, pose,
                                                   (measured_pair, pair), now, pose_error):
            return self._zero("wheel_gap_pose_uncertain")
        if self._arrival is not None:
            return self._command(pair, "following_distance_braking") if any(pair) else self._zero("following_distance")
        if self._braking_for_join:
            return self._command(pair, "wheel_transition")
        return self._command(pair, "tracking" if any(pair) else "wheel_transition")
