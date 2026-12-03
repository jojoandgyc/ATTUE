"""Validate short current-view routes and the actual wheel braking sweep."""
from dataclasses import dataclass
import math

import numpy as np

from .planner import Pose, Segment
from .source_sweep import patch_evidence
from .spatial_frames import compose_planar, inverse_planar
from .swept_geometry import BRAKE_REACTION_S, MEASURED_BODY, braking_horizon, first_contact
from .unified_execution import ExecutionBudget, GlobalRoute, route_leg_remainder, segment_join


NEAR_DEPTH_MAX_AGE_S = .75
PERSON_CONTACT_S = .8
STATIC_CONTACT_S = 12.
CONTINUATION_RPM = 12.
# Metres on a translating leg; radians on a pivot.
MIN_NEAR_TRAVEL = .03


def _occupied(frame):
    occupied = np.asarray(frame.cells) == 1
    if frame.static is not None:
        occupied |= frame.static == 1
    if frame.dynamic is not None:
        occupied |= np.asarray(frame.dynamic, dtype=bool)
    return occupied


@dataclass(frozen=True)
class RouteProgress:
    route: GlobalRoute | None
    pose: Pose
    segment: int
    fraction: float
    feedback_at: float
    velocity: float
    yaw_rate: float
    peak_rpm: float
    braking_rpm_s: float
    acknowledged_motion: tuple[float, float, float] | None = None
    scope: tuple | None = None
    execution_budget: ExecutionBudget | None = None


@dataclass(frozen=True, eq=False)
class NearContact:
    frame: object
    row: int
    column: int
    expires_at: float

    @classmethod
    def measured(cls, frame, row, column, *, ordinary_until=None):
        # Static and dynamic are independent observations at the same ground
        # cell. A person can stand in front of a wall at a different height.
        if frame.static is not None and frame.static[row, column] == 1:
            until = frame.stamp + STATIC_CONTACT_S
        elif ordinary_until is None:
            until = frame.stamp + PERSON_CONTACT_S
        elif ((frame.dynamic is not None and frame.dynamic[row, column])
              or (frame.person_edges is not None and
                  np.any((frame.person_edges.cells == (row, column)).all(axis=1)))):
            until = min(ordinary_until, frame.stamp + PERSON_CONTACT_S)
        else:
            until = ordinary_until
        return cls(frame, row, column, until)

    def cleared_by(self, newer):
        old = self.frame
        if old.resolution != newer.resolution or newer.stamp <= old.stamp:
            return False
        size = old.resolution
        x = np.array([old.origin[0]+(self.column+.5)*size])
        y = np.array([old.origin[1]+(self.row+.5)*size])
        cells = np.where(_occupied(newer), 1, newer.cells)
        free, = patch_evidence(cells, newer.origin, size, old.pose, newer.pose, x, y, size/2, size/2)
        return free == 0

    def blocks(self, pose, segments, clearance):
        frame = self.frame
        inv = inverse_planar(frame.pose)
        def patch(r0, r1, c0, c1):
            if r0 <= self.row < r1 and c0 <= self.column < c1:
                mask = np.zeros((r1-r0, c1-c0), dtype=bool)
                mask[self.row-r0, self.column-c0] = True
                return mask
            return None
        for arc in segments:
            local = compose_planar(inv, (pose.x,pose.y,pose.yaw))
            hit = first_contact(patch, frame.cells.shape, frame.origin, frame.resolution, local,
                                arc.distance, arc.angle, 1., clearance=clearance, inspect_visible_portion=True)
            if isinstance(hit, tuple):
                return True
            pose = arc.advance(pose)
        return False


@dataclass(frozen=True)
class Continuation:
    original: GlobalRoute
    index: int
    fraction: float
    start: Pose
    segment: Segment


def check_continuation(progress, original, index, floor, frame, retained, now, *,
                       station=None, retained_contact=None, check_leg=None):
    """Check the remainder of the acknowledged leg with fresh observations."""
    if not 0. <= now-progress.feedback_at <= .15:
        return None, "wheel_feedback_unavailable", None
    remainder = route_leg_remainder(original, progress.pose, index, floor)
    if remainder is None:
        return None, "route_join_unavailable", None
    start, segment, fraction = remainder
    if station is not None and segment.distance:
        along = ((station[0]-start.x)*math.cos(start.yaw)
                 + (station[1]-start.y)*math.sin(start.yaw))
        if along*math.copysign(1., segment.distance) <= .08:
            return None, "following_distance", None
        scale = min(1., abs(along/segment.distance))
        segment = Segment(segment.distance*scale, segment.angle*scale)
    check = check_local_leg if check_leg is None else check_leg
    checked, reason, contact = check(progress, start, segment, frame, retained, now,
                                    clearance=original.clearance_m, retained_contact=retained_contact)
    if checked is None:
        return None, reason, contact
    return Continuation(original, index, fraction, start, checked), reason, contact


def _retained_positives(source, occupied, newer, sweeps, clearance):
    """Keep recent obstacle cells near the motion until a new view clears them."""
    res = source.resolution
    ox, oy = source.origin
    boxes = []
    for (px, py, _), arc in sweeps:
        # Same broad-phase radius for all cells, including partial cells on its edge.
        radius = MEASURED_BODY.radius + 2.*clearance + abs(arc.distance) + 2.*res
        boxes.append((px, py, radius))
    if not boxes:
        return None
    c0 = max(0, math.floor((min(x-r for x, _, r in boxes)-ox)/res))
    r0 = max(0, math.floor((min(y-r for _, y, r in boxes)-oy)/res))
    c1 = max(0, math.floor((max(x+r for x, _, r in boxes)-ox)/res)+1)
    r1 = max(0, math.floor((max(y+r for _, y, r in boxes)-oy)/res)+1)
    rows, cols = np.nonzero(occupied[r0:r1, c0:c1])
    if not rows.size:
        return None
    rows += r0
    cols += c0
    x = ox+(cols+.5)*res
    y = oy+(rows+.5)*res
    nearby = np.zeros(rows.shape, dtype=bool)
    for px, py, radius in boxes:
        nearby |= (np.abs(x-px) <= radius) & (np.abs(y-py) <= radius)
    if not nearby.any():
        return None
    rows, cols, x, y = rows[nearby], cols[nearby], x[nearby], y[nearby]
    verdict = np.full(rows.shape, -1, dtype=np.int8)
    for index, (other, cells) in enumerate(newer):
        undecided = verdict < 0
        if not undecided.any():
            break
        if cells is None:
            cells = np.where(_occupied(other), 1, other.cells)
            newer[index] = other, cells
        if source.pose == other.pose and source.origin == other.origin and occupied.shape == cells.shape:
            verdict[undecided] = cells[rows[undecided], cols[undecided]]
        else:
            verdict[undecided] = patch_evidence(cells, other.origin, res, source.pose, other.pose,
                                                x[undecided], y[undecided], res/2., res/2.)
    keep = verdict != 0
    if not keep.any():
        return None
    mask = np.zeros(occupied.shape, dtype=bool)
    mask[rows[keep], cols[keep]] = True
    return mask


def _recent_motion_contact(sources, frame, sweeps, brake_count, clearance, now):
    """Check previous hits in their original sensor frame, even outside the new raster."""
    history = sorted((s for s in sources if s.resolution == frame.resolution
                      and s.stamp < frame.stamp and 0. <= now-s.stamp < NEAR_DEPTH_MAX_AGE_S),
                     key=lambda s: s.stamp, reverse=True)[:3]
    # Many frames contain only distant returns. Resolve the three observation
    # layers only if a previous, nearby positive actually needs to be cleared.
    newer = [(frame, None)]
    for source in history:
        occupied = _occupied(source)
        inverse = inverse_planar(source.pose)
        local_sweeps = [(compose_planar(inverse, (pose.x, pose.y, pose.yaw)), arc) for pose, arc in sweeps]
        mask = _retained_positives(source, occupied, newer, local_sweeps, clearance)
        if mask is not None:
            for index, (pose, arc) in enumerate(local_sweeps):
                if not arc.distance and not arc.angle and index < brake_count:
                    continue
                hit = first_contact(lambda r0,r1,c0,c1: mask[r0:r1,c0:c1], mask.shape,
                                    source.origin, source.resolution, pose, arc.distance, arc.angle, 1.,
                                    clearance=clearance, inspect_visible_portion=True)
                if isinstance(hit, tuple):
                    row, col = hit[:2]
                    reason = "near_braking_obstructed" if index < brake_count else "retained_route_obstructed"
                    return reason, NearContact.measured(source, row, col,
                                                        ordinary_until=source.stamp+NEAR_DEPTH_MAX_AGE_S)
        newer.append((source, None))
    return None


def bounded_local_segment(segment):
    """The near-field lookahead along the original curvature."""
    scale = min(1., .30 / abs(segment.distance)) if segment.distance else 1.
    if segment.angle:
        scale = min(scale, .25 / abs(segment.angle))
    return Segment(segment.distance*scale, segment.angle*scale)


def wheels_support_direction(progress, segment):
    """Check both measured and acknowledged motion against a bounded near leg."""
    for velocity, yaw, _ in _actual_motion(progress):
        if ((segment.distance and velocity*segment.distance < -1.e-5)
                or (not segment.distance and (abs(velocity) > .015 or yaw*segment.angle < -1.e-5))):
            return False
    return True


def check_local_leg(progress, start, segment, frame, retained, now, *,
                    clearance, retained_contact=None, sources=(), braking_only=False):
    """Check one short forward, reverse or pivot leg from the latest actual pose."""
    if not 0. <= now-progress.feedback_at <= .15:
        return None, "wheel_feedback_unavailable", None
    if not 0. <= now-frame.stamp < NEAR_DEPTH_MAX_AGE_S:
        return None, "near_depth_expired", None
    segment = bounded_local_segment(segment)
    if not wheels_support_direction(progress, segment):
        return None, "wheel_direction_changed", None
    brakes = []
    for velocity, yaw, peak in _actual_motion(progress):
        horizon = braking_horizon(peak, progress.braking_rpm_s) + .10
        brakes.append(Segment(velocity*horizon, yaw*horizon))
    inv = inverse_planar(frame.pose)
    occupied = _occupied(frame)
    sweeps = [(progress.pose, arc) for arc in brakes]
    if not braking_only:
        sweeps.append((start, segment))
    for index, (pose, arc) in enumerate(sweeps):
        local = compose_planar(inv, (pose.x, pose.y, pose.yaw))
        hit = first_contact(lambda r0, r1, c0, c1: occupied[r0:r1, c0:c1],
                            occupied.shape, frame.origin, frame.resolution,
                            local, arc.distance, arc.angle, 1., clearance=clearance,
                            inspect_visible_portion=True)
        if isinstance(hit, tuple):
            row, column = hit[:2]
            witness = NearContact.measured(frame, row, column)
            reason = "near_braking_obstructed" if index < len(brakes) else "near_route_obstructed"
            return None, reason, witness
        if hit == "invalid_execution_geometry":
            return None, hit, None
    for pose, arc in sweeps:
        if (retained is not None and not retained.safe(pose, arc)) or (retained_contact is not None
                and now < retained_contact.expires_at
                and retained_contact.blocks(pose, (arc,), clearance)):
            return None, "retained_route_obstructed", None
    if sources:
        previous_hit = _recent_motion_contact(sources, frame, sweeps, len(brakes), clearance, now)
        if previous_hit is not None:
            reason, witness = previous_hit
            return None, reason, witness
    if not frame.has_depth_returns:
        return None, "near_space_unobserved", None
    reach = abs(segment.distance if segment.distance else segment.angle)
    braking = max(abs(arc.distance if segment.distance else arc.angle) for arc in brakes)
    if reach < max(MIN_NEAR_TRAVEL, braking):
        return None, "insufficient_braking_distance", None
    return segment, "verified", None


def _actual_motion(progress):
    measured = (progress.velocity, progress.yaw_rate, progress.peak_rpm)
    acknowledged = progress.acknowledged_motion
    return (measured, acknowledged) if acknowledged is not None and acknowledged != measured else (measured,)


def small_progress_update(before, latest, clearance):
    if (latest is None or latest.route is not before.route or latest.scope != before.scope
            or latest.segment != before.segment or latest.fraction < before.fraction
            or latest.feedback_at < before.feedback_at or latest.braking_rpm_s <= 0.):
        return False
    shift = math.hypot(latest.pose.x-before.pose.x, latest.pose.y-before.pose.y)
    shift += 2.*MEASURED_BODY.radius*abs(math.sin((latest.pose.yaw-before.pose.yaw)/2.))
    return shift <= clearance


def checked_leg_join(before, latest, start, leg, clearance):
    """Accept a small pose update on the original, fixed route geometry."""
    if not small_progress_update(before, latest, clearance):
        return None
    error, fraction = segment_join(start, leg, latest.pose)
    if error > clearance:
        return None
    remaining = 1.-fraction
    if remaining*abs(leg.distance or leg.angle) < MIN_NEAR_TRAVEL:
        return None
    return error, remaining


def braking_within_leg(latest, leg, join):
    """A brake following the checked arc needs no additional cell queries."""
    error, remaining = join
    for velocity, yaw, peak in _actual_motion(latest):
        if not all(map(math.isfinite, (velocity, yaw, peak))) or peak < 0.:
            return False
        if velocity == 0. and yaw == 0.:
            continue
        horizon = braking_horizon(peak, latest.braking_rpm_s) + .10
        travel, turn = velocity*horizon, yaw*horizon
        portion = travel/leg.distance if leg.distance else turn/leg.angle
        if (error > 1.e-8 or not 0. <= portion <= remaining
                or abs(travel-portion*leg.distance) > 1.e-8
                or abs(turn-portion*leg.angle) > 1.e-8):
            return False
    return True


def near_braking_contact(progress, frame, now, clearance, *, retained_contact=None):
    """Check a fresh measured obstruction even when a replacement is unnecessary."""
    if (not 0. <= now-progress.feedback_at <= .15
            or not 0. <= now-frame.stamp < NEAR_DEPTH_MAX_AGE_S):
        return None
    local = compose_planar(inverse_planar(frame.pose), (progress.pose.x, progress.pose.y, progress.pose.yaw))
    occupied = _occupied(frame)
    braking = []
    for velocity, yaw, peak in _actual_motion(progress):
        if not peak:
            continue
        horizon = braking_horizon(peak, progress.braking_rpm_s) + .10
        braking.append(Segment(velocity*horizon, yaw*horizon))
        hit = first_contact(lambda r0,r1,c0,c1: occupied[r0:r1,c0:c1], occupied.shape,
                            frame.origin, frame.resolution, local, velocity, yaw, horizon,
                            clearance=clearance, inspect_visible_portion=True)
        if isinstance(hit, tuple):
            row, column = hit[:2]
            return NearContact.measured(frame, row, column)
    if (braking and retained_contact is not None and now < retained_contact.expires_at
            and retained_contact.blocks(progress.pose, braking, clearance)):
        return retained_contact
    return None


def continuation_deadline(frame, progress, goal):
    deadline = min(frame.stamp+NEAR_DEPTH_MAX_AGE_S, goal.valid_until)
    peak = progress.peak_rpm
    if progress.acknowledged_motion is not None:
        peak = max(peak, progress.acknowledged_motion[2])
    reserve = BRAKE_REACTION_S + .10 + peak/progress.braking_rpm_s
    return deadline, reserve
