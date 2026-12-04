"""Validate short current-view routes and the actual wheel braking sweep."""
from dataclasses import dataclass
import math

import numpy as np

from .evidence_map import change_frame, cleared_by_depth, occupied_cells
from .planner import Pose, Segment
from .source_sweep import patch_evidence
from .spatial_frames import apply_planar, compose_planar, inverse_planar
from .swept_geometry import BRAKE_REACTION_S, MEASURED_BODY, braking_horizon, first_contact
from .unified_execution import ExecutionBudget, GlobalRoute, route_leg_remainder, segment_join


NEAR_DEPTH_MAX_AGE_S = .75
# One unchanged, acknowledged wheel pair can bridge a late encoder read.
# Its age is always measured from the original encoder sample.
LATE_FEEDBACK_HOLD_S = .25
PERSON_CONTACT_S = .8
STATIC_CONTACT_S = 12.
CONTINUATION_RPM = 12.
# Metres on a translating leg; radians on a pivot.
MIN_NEAR_TRAVEL = .03
NEAR_LOOKAHEAD_M = .30
METRIC_APPROACH_LOOKAHEAD_M = 1.60


def _occupied(frame, region=None):
    prepared = getattr(frame, "occupied_raster", None)
    if prepared is not None:
        return prepared.mask if region is None else prepared.mask[region]
    return occupied_cells(frame.cells, frame.static, frame.dynamic, region)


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

    @property
    def world_center(self):
        grid = self.frame
        return apply_planar(grid.pose, (grid.origin[0] + (self.column + .5) * grid.resolution,
                                        grid.origin[1] + (self.row + .5) * grid.resolution))

    def trace_fields(self):
        frame = self.frame
        cell = self.row, self.column
        layers = []
        if frame.static is not None and frame.static[cell] == 1:
            layers.append("static")
        if frame.dynamic is not None and frame.dynamic[cell]:
            layers.append("dynamic")
        if frame.person_edges is not None and np.any((frame.person_edges.cells == cell).all(axis=1)):
            layers.append("person_edge")
        return dict(cap=frame.cap, exposure=frame.stamp, cell_rc=tuple(map(int, cell)),
                    world_xy_m=self.world_center, resolution_m=frame.resolution,
                    layers=layers or ["current_unclassified"], expires_at=self.expires_at)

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
        return self.clearance_evidence(newer) is not None

    def clearance_evidence(self, newer, *, check_height=False):
        """Identify the newer observation that releases this particular witness."""
        old = self.frame
        if old.resolution != newer.resolution or newer.stamp <= old.stamp:
            return None
        size = old.resolution
        x = np.array([old.origin[0]+(self.column+.5)*size])
        y = np.array([old.origin[1]+(self.row+.5)*size])
        # An equal-size rotated cell can overlap only the 3x3 neighbourhood
        # of its projected centre. This check can run under the planner lock.
        u, v = apply_planar(inverse_planar(newer.pose), self.world_center)
        col = math.floor((u-newer.origin[0])/size)
        row = math.floor((v-newer.origin[1])/size)
        h, w = newer.cells.shape
        c0, c1 = max(0, col-1), min(w, col+2)
        r0, r1 = max(0, row-1), min(h, row+2)
        if c0 >= c1 or r0 >= r1:
            return None
        observed = newer.observed_cells[r0:r1, c0:c1]
        cells = observed.copy()
        cells[newer.cells[r0:r1, c0:c1] == 1] = 1
        if newer.static is not None:
            cells[newer.static[r0:r1, c0:c1] == 1] = 1
        if newer.dynamic is not None:
            cells[newer.dynamic[r0:r1, c0:c1].astype(bool, copy=False)] = 1
        origin = (newer.origin[0]+c0*size, newer.origin[1]+r0*size)
        occupancy, = patch_evidence(cells, origin, size, old.pose, newer.pose, x, y, size/2, size/2)
        if occupancy == 0:
            return "new_full_evidence_free"
        if occupancy == 1 or not check_height or newer.edge_depth is None:
            return None
        # Only the fusion worker compares depth images. Quick publication
        # checks keep their original small 2-D patch and never retain an image.
        cell = (self.row, self.column)
        samples = old.static_depth_samples
        if (samples is None or old.static is None or old.static[cell] != 1
                or (old.dynamic is not None and old.dynamic[cell])
                or (old.person_edges is not None and np.any((old.person_edges.cells == cell).all(axis=1)))):
            return None
        groups = np.flatnonzero((samples.cells == cell).all(axis=1))
        if len(groups) != 1:
            return None
        index = groups[0]
        start = int(samples.counts[:index].sum())
        points = samples.points[start:start + samples.counts[index]]
        depth, camera, mount = newer.edge_depth
        if len(points) and cleared_by_depth(change_frame(points, old.pose), newer.pose, camera, mount,
                                            depth, full_patch=True).all():
            return "registered_depth_behind_contact"
        return None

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
            cells = np.where(_occupied(other), 1, other.observed_cells)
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


def bounded_local_segment(segment, max_distance=NEAR_LOOKAHEAD_M):
    """Limit both travel and turn along the requested curve."""
    scale = min(1., max_distance / abs(segment.distance)) if segment.distance else 1.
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
                    clearance, retained_contact=None, sources=(), braking_only=False,
                    max_distance=NEAR_LOOKAHEAD_M):
    """Check one short forward, reverse or pivot leg from the latest actual pose."""
    if not 0. <= now-progress.feedback_at <= .15:
        return None, "wheel_feedback_unavailable", None
    if not 0. <= now-frame.stamp < NEAR_DEPTH_MAX_AGE_S:
        return None, "near_depth_expired", None
    segment = bounded_local_segment(segment, max_distance)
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
                            inspect_visible_portion=max_distance <= NEAR_LOOKAHEAD_M)
        if isinstance(hit, tuple):
            row, column = hit[:2]
            witness = NearContact.measured(frame, row, column)
            reason = "near_braking_obstructed" if index < len(brakes) else "near_route_obstructed"
            return None, reason, witness
        if hit == "invalid_execution_geometry":
            return None, hit, None
        if hit == "outside_map" and max_distance > NEAR_LOOKAHEAD_M:
            return None, "near_sweep_outside_map", None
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


def continuation_reserve(progress, *, reserve_write=True):
    peak = progress.peak_rpm
    if progress.acknowledged_motion is not None:
        peak = max(peak, progress.acknowledged_motion[2])
    return BRAKE_REACTION_S + peak/progress.braking_rpm_s + (.10 if reserve_write else 0.)


def continuation_deadline(frame, progress, goal):
    return min(frame.stamp + NEAR_DEPTH_MAX_AGE_S, goal.valid_until), continuation_reserve(progress)
