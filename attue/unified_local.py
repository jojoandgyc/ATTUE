"""Route checks in the axle frame of a live depth exposure."""
import math

import numpy as np

from . import raster_native
from .planner import Pose, Segment
from .spatial_frames import apply_planar, compose_planar, inverse_planar
from .swept_geometry import MEASURED_BODY, arc_hulls, braking_horizon, first_contact, sweep_steps, sweep_world_bounds
from .unified_continuation import (
    NEAR_DEPTH_MAX_AGE_S, PERSON_CONTACT_S, NearContact, _actual_motion, _occupied, _retained_positives,
    check_local_leg as check_current_leg, checked_leg_join, near_braking_contact, wheels_support_direction,
)
from .unified_execution import route_remainder, segment_join, tracking_body


def _hit_on_sweeps(mask, frame, sweeps, clearance):
    res = frame.resolution
    ox, oy = frame.origin
    for pose, arc in sweeps:
        # In this exposure's axes the box bounds every substep of this arc.
        # Returns alongside it need no per-substep polygon checks.
        xmin, ymin, xmax, ymax = sweep_world_bounds(((Pose(*pose), arc),), clearance)
        c0, c1 = math.floor((xmin-ox)/res-1.e-9), math.floor((xmax-ox)/res+1.e-9)+1
        r0, r1 = math.floor((ymin-oy)/res-1.e-9), math.floor((ymax-oy)/res+1.e-9)+1
        if mask[max(0,r0):max(0,r1), max(0,c0):max(0,c1)].any():
            hit = first_contact(lambda r0,r1,c0,c1: mask[r0:r1,c0:c1], mask.shape,
                                frame.origin, res, pose, arc.distance, arc.angle, 1.,
                                clearance=clearance, inspect_visible_portion=True)
            if isinstance(hit, tuple):
                return hit[:2]
    return None


def braking_sweeps(progress, now, *, coast_s=0.):
    sweeps = []
    if progress is not None and 0. <= now-progress.feedback_at <= max(.15, coast_s):
        for velocity, yaw, peak in _actual_motion(progress):
            if velocity or yaw:
                horizon = coast_s + braking_horizon(peak, progress.braking_rpm_s) + .10
                sweeps.append((progress.pose, Segment(velocity*horizon, yaw*horizon)))
    return tuple(sweeps)


def remaining_near_contact(frame, newer, sweeps, clearance):
    """A later full frame cleared the first hit; check the other cells on the same motion."""
    inverse = inverse_planar(frame.pose)
    local = [(compose_planar(inverse, (at.x, at.y, at.yaw)), leg) for at, leg in sweeps]
    kept = _retained_positives(frame, _occupied(frame), [(newer, None)], local, clearance)
    other = _hit_on_sweeps(kept, frame, local, clearance) if kept is not None else None
    return NearContact.measured(frame, *other) if other is not None else None


def route_sweeps(rest, brakes):
    sweeps = list(brakes)
    if rest is not None:
        start, legs = rest
        for leg in legs:
            sweeps.append((start, leg))
            start = leg.advance(start)
    return sweeps


def _measured_blind_floor(frame, local_sweeps, clearance, floor_frames, cancelled=None):
    """Fill only observed portions of the one-metre front-camera blind zone."""
    unknown = frame.observed_cells < 0
    if not floor_frames:
        return unknown
    xmin, ymin, xmax, ymax = sweep_world_bounds(local_sweeps, clearance)
    resolution = frame.resolution
    # Include straddling cells in the candidate patch, but a historical free
    # cell has to be wholly inside the near blind zone in this exposure.
    ox, oy = frame.origin
    r0, c0 = max(0, math.floor((ymin-oy)/resolution)-1), max(0, math.floor((xmin-ox)/resolution)-1)
    c1 = min(math.floor((MEASURED_BODY.front+1.-ox)/resolution), math.ceil((xmax-ox)/resolution)+1)
    r1 = math.ceil((ymax-oy)/resolution)+1
    if c1 <= c0 or r1 <= r0:
        return unknown
    rows, cols = np.nonzero(unknown[r0:r1,c0:c1])
    rows += r0
    cols += c0
    start_body = tracking_body(clearance)
    x0, y0 = ox+cols*resolution, oy+rows*resolution
    # The downstream sweeper excludes the same initial chassis. Do not
    # reproject floor behind or under its footprint just to discard it.
    needed = ((x0 < -start_body.rear-1.e-8) | (x0+resolution > start_body.front+1.e-8)
              | (y0 < -.5*start_body.width-1.e-8) | (y0+resolution > .5*start_body.width+1.e-8))
    rows, cols = rows[needed], cols[needed]
    for old in reversed(floor_frames):
        if not len(rows):
            break
        if cancelled is not None and cancelled():
            return None
        tx, ty, angle = compose_planar(inverse_planar(old.pose), frame.pose)
        c, s = math.cos(angle), math.sin(angle)
        x, y = ox+(cols+.5)*resolution, oy+(rows+.5)*resolution
        u, v = (tx+c*x-s*y-old.origin[0])/resolution, (ty+s*x+c*y-old.origin[1])/resolution
        codes = old.observed_cells
        if old.static is not None or old.dynamic is not None:
            codes = codes.copy()
            if old.static is not None:
                codes[old.static == 1] = 1
            if old.dynamic is not None:
                codes[np.asarray(old.dynamic, dtype=bool)] = 1
        # All overlapping source cells must be measured free. A newer
        # measured hit also prevents any older observation from filling it.
        support = raster_native.conservative_floor(codes, u, v, angle)
        free = support == 0
        unknown[rows[free], cols[free]] = False
        rows, cols = rows[support < 0], cols[support < 0]
    return unknown


def raw_supports_rolling_sweeps(frame, sweeps, clearance, *, require_measured_free=False, floor_frames=(),
                               cancelled=None):
    """Check the unfused full raster for a rolling edge already supported by history.

    The raster extent must contain the route and both wheel stopping envelopes.
    Unknown cells add no obstacle evidence. A missing depth source cannot renew
    the edge, even if a producer supplied synthetic free cells.
    """
    if frame is None or not sweeps or not frame.has_depth_returns:
        return False
    inverse = inverse_planar(frame.pose)
    occupied = _occupied(frame)

    def patch(r0, r1, c0, c1):
        return occupied[r0:r1, c0:c1]

    for start, leg in sweeps:
        if cancelled is not None and cancelled():
            return False
        local = compose_planar(inverse, (start.x, start.y, start.yaw))
        hit = first_contact(patch, occupied.shape, frame.origin, frame.resolution,
                            local, leg.distance, leg.angle, 1., clearance=clearance)
        if hit is not None:
            return False
        if require_measured_free:
            missing = _measured_blind_floor(frame, [(Pose(*local), leg)], clearance, floor_frames, cancelled)
            if missing is None or first_contact(lambda r0,r1,c0,c1: missing[r0:r1,c0:c1], occupied.shape,
                             frame.origin, frame.resolution, local, leg.distance, leg.angle, 1.,
                             clearance=clearance, newly_swept=True,
                             newly_swept_start_body=tracking_body(clearance)) is not None:
                return False
    return True


def _braking_bounds(motion, now, clearance):
    brakes = braking_sweeps(motion, now) or ((motion.pose, Segment(0., 0.)),)
    # The historical grid checks a rectangular tracking allowance on all
    # sides, including its corners, with a 2 mm sweep subdivision tolerance.
    return sweep_world_bounds(brakes, math.sqrt(2.) * (clearance + .002))


def clear_braking_window(motion, now, clearance, geometry, raw, views):
    """Certify a small box for changing wheel samples outside the publication lock."""
    x0, y0, x1, y1 = _braking_bounds(motion, now, clearance)
    pad = raw.resolution
    bounds = x0-pad, y0-pad, x1+pad, y1+pad
    x0, y0, x1, y1 = bounds
    # Retain the full rolling raster's coverage requirement, including its
    # boundary on a turned camera. History only vetoes measured obstacles.
    inverse = inverse_planar(raw.pose)
    rows, cols = raw.cells.shape
    for x in (x0, x1):
        for y in (y0, y1):
            rx, ry = apply_planar(inverse, (x, y))
            if not (raw.origin[0]+1.e-8 < rx < raw.origin[0]+cols*pad-1.e-8
                    and raw.origin[1]+1.e-8 < ry < raw.origin[1]+rows*pad-1.e-8):
                return None
    if not geometry.grid.box_clear((x0+x1)*.5-geometry.origin[0], (y0+y1)*.5-geometry.origin[1],
                                   0., (x1-x0)*.5, (y1-y0)*.5):
        return None
    if not clear_outside_sweeps(raw, bounds, 16384):
        return None
    if all(frame is raw or clear_outside_sweeps(frame, bounds, 16384) for frame, _ in views):
        return bounds
    return None


def joins_checked_suffix(path, before, after, now, bounds):
    if (after is None or after.acknowledged_motion is None or not 0. <= now-after.feedback_at <= .15
            or not wheels_support_direction(after, path.segments[0])):
        return False
    arc = path.segments[0]
    join = checked_leg_join(before, after, path.start, arc, path.clearance_m)
    if join is None:
        return False
    _, previous = segment_join(path.start, arc, before.pose)
    if join[1] > 1. - previous:
        return False
    x0, y0, x1, y1 = _braking_bounds(after, now, path.clearance_m)
    return bounds[0] <= x0 and bounds[1] <= y0 and x1 <= bounds[2] and y1 <= bounds[3]


class SweptCellProof:
    """Half-planes of the same continuous chassis hulls as first_contact, in world coordinates."""
    def __init__(self, sweeps, clearance):
        polygons, pads = [], []
        for start, arc in sweeps:
            steps = sweep_steps(arc.distance, arc.angle)
            if len(polygons) + steps > 128:
                break
            for _, hull, pad in arc_hulls(start, arc, steps, MEASURED_BODY, clearance=clearance):
                # A hull contains at most the two chassis rectangles' eight vertices.
                polygons.append(np.pad(hull, ((0, 8-len(hull)), (0, 0)), mode='edge'))
                pads.append(pad)
        else:
            if polygons:
                self.vertices = np.asarray(polygons)
                self.pad = np.asarray(pads)
                edges = np.roll(self.vertices, -1, axis=1) - self.vertices
                # Repeated final vertices add zero normals, which cannot separate a cell.
                normals = np.stack((edges[:,:,1], -edges[:,:,0]), axis=-1)
                length = np.linalg.norm(normals, axis=-1)
                self.nx = normals[:,:,0] / np.maximum(length, 1.e-20)
                self.ny = normals[:,:,1] / np.maximum(length, 1.e-20)
                self.support = self.nx*self.vertices[:,:,0] + self.ny*self.vertices[:,:,1]
                # A route-aligned box cheaply excludes a dense roadside wall.
                # Every hull vertex contains a chassis rectangle corner, so
                # its interior angle is at least a right angle. Expanding
                # each supporting edge by pad moves a vertex by at most √2 pad.
                yaw = sweeps[0][0].yaw
                self.c, self.s = math.cos(yaw), math.sin(yaw)
                vx, vy = self.vertices[:,:,0], self.vertices[:,:,1]
                ax, ay = self.c*vx+self.s*vy, self.c*vy-self.s*vx
                margin = math.sqrt(2.)*self.pad[:,None] + 1.e-8
                self.bounds = ((ax-margin).min(), (ay-margin).min(),
                               (ax+margin).max(), (ay+margin).max())
                return
        self.vertices = None

    def disjoint(self, frame, rows, cols):
        if self.vertices is None:
            return False
        px, py, yaw = frame.pose
        c, s = math.cos(yaw), math.sin(yaw)
        size = frame.resolution
        x = frame.origin[0] + (cols+.5)*size
        y = frame.origin[1] + (rows+.5)*size
        wx, wy = px+c*x-s*y, py+s*x+c*y
        ax, ay = self.c*wx+self.s*wy, self.c*wy-self.s*wx
        half = .5*size*(abs(c*self.c+s*self.s) + abs(c*self.s-s*self.c))
        xmin, ymin, xmax, ymax = self.bounds
        inside = (ax >= xmin-half) & (ax <= xmax+half) & (ay >= ymin-half) & (ay <= ymax+half)
        if not inside.any():
            return True
        if np.count_nonzero(inside)*len(self.vertices) > 1024:
            return False
        wx, wy = wx[inside,None,None], wy[inside,None,None]
        support = .5*size*(np.abs(c*self.nx+s*self.ny) + np.abs(c*self.ny-s*self.nx))
        separated = np.any(wx*self.nx + wy*self.ny >
                           self.support + support + self.pad[:,None] + 1.e-8, axis=2)
        return bool(separated.all())


def clear_outside_sweeps(frame, bounds, cell_budget, proof=None):
    """Prove a new raster disjoint using a bounded reduction on the original cells."""
    if bounds is None:
        return True
    xmin, ymin, xmax, ymax = bounds
    px, py, yaw = frame.pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = (xmin+xmax)/2.-px, (ymin+ymax)/2.-py
    hx, hy = (xmax-xmin)/2., (ymax-ymin)/2.
    x, y = c*dx+s*dy-frame.origin[0], -s*dx+c*dy-frame.origin[1]
    rx, ry = abs(c)*hx+abs(s)*hy, abs(s)*hx+abs(c)*hy
    return _clear_raster_box(frame, x-rx, y-ry, x+rx, y+ry, cell_budget, proof)


def _clear_raster_box(frame, xmin, ymin, xmax, ymax, cell_budget, proof=None):
    """Bounds in metres from the exposure raster's lower corner."""
    res = frame.resolution
    rows, cols = frame.cells.shape
    c0, c1 = max(0, math.floor(xmin/res-1.e-9)), min(cols, math.floor(xmax/res+1.e-9)+1)
    r0, r1 = max(0, math.floor(ymin/res-1.e-9)), min(rows, math.floor(ymax/res+1.e-9)+1)
    if c1 <= c0 or r1 <= r0:
        return True
    # Ingress already enclosed every actual occupied cell (all layers).
    # A disjoint half-open raster box needs no array read, including when
    # many retained frames are checked against the same changing brake arc.
    positive = getattr(frame, 'occupied_bounds', None)
    if positive is not None:
        if not positive:
            return True
        left, top, right, bottom = positive
        if c1 <= left or right <= c0 or r1 <= top or bottom <= r0:
            return True
    if (r1-r0)*(c1-c0) > cell_budget:
        return False
    region = (slice(r0, r1), slice(c0, c1))
    occupied = frame.cells[region] == 1
    if frame.static is not None:
        occupied |= frame.static[region] == 1
    if frame.dynamic is not None:
        occupied |= np.asarray(frame.dynamic[region], dtype=bool)
    if not occupied.any():
        return True
    if proof is None:
        return False
    rows, cols = np.nonzero(occupied)
    return proof.disjoint(frame, rows+r0, cols+c0)


def _retained_occupancy(frame, now, ordinary_until):
    if now >= ordinary_until:
        # A classified static return can coexist with a person in the same cell.
        return ((frame.static == 1) if frame.static is not None
                else np.zeros(frame.cells.shape, dtype=bool))
    occupied = _occupied(frame)
    if frame.dynamic is not None and now >= frame.stamp + PERSON_CONTACT_S:
        person_only = np.asarray(frame.dynamic, dtype=bool)
        if frame.static is not None:
            person_only = person_only & (frame.static != 1)
        occupied &= ~person_only
    if frame.person_edges is not None and now >= frame.stamp + PERSON_CONTACT_S:
        rows, cols = frame.person_edges.cells.T
        occupied[rows, cols] = False  # exclusively ambiguous in this exposure
    return occupied


def pending_route_contact(route, pose, progress, views, now, *, checked=(), checked_brakes=False,
                          brakes=None, prepared_sweeps=None):
    """Apply newest conclusive cells to the proposed tail and both stopping envelopes."""
    if brakes is None:
        brakes = braking_sweeps(progress, now)
    stops = () if checked_brakes else brakes
    tested = {id(frame) for frame in checked}
    if not stops and all(id(frame) in tested for frame, _ in views):
        return None
    if prepared_sweeps is None:
        rest = route_remainder(route, pose)
        if not rest or not rest[1]:
            return None
        sweeps = route_sweeps(rest, brakes)
        bounds = sweep_world_bounds(sweeps, route.clearance_m)
    else:
        # The publisher has already projected the remainder at this pass's
        # exact pose and included the measured and acknowledged brakes.
        sweeps, bounds = prepared_sweeps
    newer = []
    for frame, ordinary_until in sorted(views, key=lambda item: item[0].stamp, reverse=True):
        remaining = stops if id(frame) in tested else sweeps
        if not remaining or clear_outside_sweeps(frame, bounds, frame.cells.size):
            newer.append((frame, ordinary_until))
            continue
        inverse = inverse_planar(frame.pose)
        local = [(compose_planar(inverse,(at.x,at.y,at.yaw)), arc) for at,arc in remaining]
        # Taking a world AABB and rotating it back can enclose a long strip
        # of wall beside the road. Bound the actual arcs in the raster axes
        # before resolving the temporal occupancy of the entire exposure.
        xmin, ymin, xmax, ymax = sweep_world_bounds([(Pose(*at), arc) for at, arc in local],
                                                     route.clearance_m)
        ox, oy = frame.origin
        if _clear_raster_box(frame, xmin-ox, ymin-oy, xmax-ox, ymax-oy, frame.cells.size):
            newer.append((frame, ordinary_until))
            continue
        occupied = _retained_occupancy(frame, now, ordinary_until)
        if occupied.any():
            hit = _hit_on_sweeps(occupied, frame, local, route.clearance_m)
            if hit is not None:
                comparable = []
                for other, until in newer:
                    if other.stamp <= frame.stamp or other.resolution != frame.resolution:
                        continue
                    # An expired person return becomes unknown, so it cannot
                    # hide an intervening measured clearance or certify free space.
                    free = (other.observed_cells == 0) & ~_occupied(other)
                    cells = np.where(_retained_occupancy(other, now, until), 1, np.where(free, 0, -1))
                    comparable.append((other, cells))
                if comparable:
                    # Several cells may block the route. Clearing the first hit
                    # alone cannot discharge unseen neighbours from the same exposure.
                    kept = _retained_positives(frame, occupied, comparable, local, route.clearance_m)
                    hit = None if kept is None else _hit_on_sweeps(kept, frame, local, route.clearance_m)
                if hit is not None:
                    r,c = hit
                    return NearContact.measured(frame, r, c, ordinary_until=ordinary_until)
        newer.append((frame, ordinary_until))
    return None


def recheck_join_braking(progress, start, remainder, frame, retained, now, **kwargs):
    """Only the new measured/ACK braking footprint needs a second depth check.

    The nominal remainder stays on the previously validated curve. A new
    check which would shorten it cannot certify the original offer.
    """
    checked, reason, contact = check_current_leg(progress, start, remainder, frame, retained, now,
                                                 braking_only=True, **kwargs)
    return checked == remainder, reason, contact


def review_committed_view(route, pose, progress, frame, now, *, max_map_age=NEAR_DEPTH_MAX_AGE_S):
    """Review an existing global path against a prepared capture before history fusion.

    Check the measured and acknowledged stopping envelope and entry direction,
    then look for positive obstacles along the whole remainder.
    This function can neither issue a new path nor extend its geometric end.
    """
    if not route.segments or not 0. <= now-frame.stamp < max_map_age:
        return "unavailable", None
    rest = route_remainder(route, pose)
    if rest is None or not rest[1]:
        return "unavailable", None
    start, legs = rest
    evidence = False
    if progress is not None:
        braking_hit = near_braking_contact(progress, frame, now, route.clearance_m)
        if braking_hit is not None:
            return "braking_blocked", braking_hit
        checked, reason, hit = check_current_leg(progress, start, legs[0], frame, None,
                                                  now, clearance=route.clearance_m)
        if hit is not None:
            return ("braking_blocked" if reason == "near_braking_obstructed" else "blocked"), hit
        evidence = checked is not None
    return review_remaining_contacts(start, legs, frame, route.clearance_m, evidence)


def review_remaining_contacts(start, legs, frame, clearance, evidence):
    """Inspect the whole fixed remainder after the braking and entry checks."""
    inverse = inverse_planar(frame.pose)
    occupied = _occupied(frame)
    for leg in legs:
        local = compose_planar(inverse, (start.x, start.y, start.yaw))
        hit = first_contact(lambda r0, r1, c0, c1: occupied[r0:r1, c0:c1], occupied.shape,
                            frame.origin, frame.resolution, local, leg.distance, leg.angle, 1.,
                            clearance=clearance, inspect_visible_portion=True)
        if isinstance(hit, tuple):
            row, col = hit[:2]
            return "blocked", NearContact.measured(frame, row, col)
        if hit == "invalid_execution_geometry":
            evidence = False
        start = leg.advance(start)
    return ("clear" if evidence else "unavailable"), None
