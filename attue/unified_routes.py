"""Global route publication. The publication worker owns every committed revision.

The solver reads immutable world-grid snapshots. Its results go back through
the map worker, including when a newer depth frame arrived during a search.
There is no occupancy access from the wheel writer.
"""
from collections import deque
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field, replace
from heapq import heappop, heappush
import math
import threading
import time

import cv2
import numpy as np

from .exploration_route import _frontier_goals
from .history_map import HistoryMap
from .evidence_map import OccupiedRaster, indices, occupied_bounds
from .live_control import CONTROL_PERIOD_S
from .live_mapping import HOST_PAIR_TOLERANCE_S, MAX_PAIR_SKEW_US
from .person_edge_history import PersonEdgeHistory
from .planner import Grid, Pose, Segment, body_box, swept_clear
from .spatial_frames import apply_planar, inverse_planar
from .source_sweep import patch_evidence
from .swept_geometry import BRAKE_REACTION_S, MEASURED_BODY, braking_horizon
from .unified_continuation import (
    LATE_FEEDBACK_HOLD_S, NEAR_DEPTH_MAX_AGE_S, NearContact, RouteProgress, _occupied, bounded_local_segment, braking_within_leg, check_continuation, checked_leg_join,
    continuation_deadline, continuation_reserve, near_braking_contact, wheels_support_direction, PERSON_CONTACT_S, STATIC_CONTACT_S,
    NEAR_LOOKAHEAD_M, METRIC_APPROACH_LOOKAHEAD_M,
)
from .unified_execution import (GlobalRoute, ROUTE_CLEARANCE_M, forward_cruise_route,
                                route_leg_remainder, route_remainder, segment_join, segment_reached, tracking_body)
from .unified_world import FOLLOW_COURSE_MAX_AGE_S
from .static_depth_history import StaticDepthHistory, StaticDepthSamples
from .unified_local import (braking_sweeps, check_current_leg, clear_braking_window, clear_outside_sweeps,
                            joins_checked_suffix, pending_route_contact, raw_supports_rolling_sweeps,
                            recheck_join_braking, remaining_near_contact, review_committed_view, review_remaining_contacts, route_sweeps,
                            SweptCellProof, sweep_world_bounds)


TAU = 2. * math.pi
NO_PERSON = (1.e9, 1.e9)
MAP_VALID_S = 1.5
HISTORY_FUSION_INTERVAL_S = .20
MIN_MOVING_ROUTE_LEASE_S = BRAKE_REACTION_S + CONTROL_PERIOD_S
DETOUR_BUDGET_S = .12
MAX_PUBLICATION_PASSES = 4
MAX_NEW_VIEWS_PER_COMMIT = 4
_NO_MOTION_CHECK = object()


@dataclass(frozen=True)
class RouteMap:
    """Exposure-aligned axle grid. Producers relinquish mutation after submit."""
    cells: object
    origin: tuple
    resolution: float
    pose: tuple
    stamp: float
    cap: int
    static: object = None
    dynamic: object = None
    source_depth_valid: bool | None = None
    hub_ready_at: float | None = field(default=None, repr=False, compare=False)
    grid_started_at: float | None = field(default=None, repr=False, compare=False)
    grid_finished_at: float | None = field(default=None, repr=False, compare=False)
    projection_cpu_ms: float | None = field(default=None, repr=False, compare=False)
    person_edges: object = field(default=None, repr=False, compare=False)
    # Original registered depth, intrinsics and mount for historical fusion.
    edge_depth: tuple | None = field(default=None, repr=False, compare=False)
    # Preserve sensor evidence when an operator-confirmed start strip overlays cells.
    measured_cells: object = field(default=None, repr=False, compare=False)
    occupied_raster: OccupiedRaster | None = field(default=None, repr=False, compare=False)
    static_depth_samples: StaticDepthSamples | None = field(default=None, repr=False, compare=False)
    occupied_bounds: tuple | None = field(init=False, repr=False, compare=False, default=None)

    def __post_init__(self):
        if self.occupied_raster is not None and not self.occupied_raster.matches(self.cells, self.static, self.dynamic):
            object.__setattr__(self, "occupied_raster", None)

    @property
    def observed_cells(self):
        return self.cells if self.measured_cells is None else self.measured_cells

    def prepare_contact_bounds(self):
        """At ingress, seal the bounds of every positive cell in this immutable snapshot."""
        if self.occupied_bounds is None:
            bounds = (occupied_bounds(_occupied(self)) if self.occupied_raster is None
                      else self.occupied_raster.bounds)
            object.__setattr__(self, 'occupied_bounds', bounds)

    @property
    def has_depth_returns(self):
        """Allow returns outside the raster; grid-only callers use measured cells."""
        if self.source_depth_valid is not None:
            return self.source_depth_valid
        return bool(np.any(np.asarray(self.cells) >= 0)
                    or (self.static is not None and np.any(self.static == 1))
                    or (self.dynamic is not None and np.any(self.dynamic)))


def _pose(value):
    return value if isinstance(value, Pose) else Pose(*value)


def _wrapped(yaw):
    return math.remainder(yaw, TAU)


def _same_motion(before, after):
    # Timestamps and the replanning budget do not change swept geometry.
    return before is after or (before is not None and after is not None
                               and after.feedback_at >= before.feedback_at
                               and replace(after, feedback_at=before.feedback_at,
                                           execution_budget=before.execution_budget) == before)


def _confirmed_still(motion):
    return (motion is not None and motion.acknowledged_motion == (0., 0., 0.)
            and motion.velocity == 0. and motion.yaw_rate == 0. and motion.peak_rpm == 0.)


@dataclass(frozen=True)
class _AwaitedWheels:
    sampled_at: float
    deadline: float
    direction: Segment | None

    def ready(self, progress, now):
        if progress is None or now >= self.deadline or not 0. <= now-progress.feedback_at <= .15:
            return False
        if self.direction is None:
            return progress.feedback_at > self.sampled_at
        # A paired ACK can change direction while the measured sample is still fresh.
        return progress.feedback_at >= self.sampled_at and wheels_support_direction(progress, self.direction)


def _adds_occupied(checked, other):
    if other is None or other is checked or (checked is not None and other.stamp < checked.stamp):
        return False
    occupied = _occupied(other)
    if not occupied.any():
        return False
    return (checked is None or other.pose != checked.pose or other.origin != checked.origin
            or other.resolution != checked.resolution or other.cells.shape != checked.cells.shape
            or np.any(occupied & ~_occupied(checked)))


@dataclass(frozen=True)
class _Geometry:
    cells: object
    origin: tuple
    resolution: float
    grid: Grid
    revision: int
    stamp: float
    clearance: float = ROUTE_CLEARANCE_M
    observed: bool = True
    retained_contact: NearContact | None = None

    # Present only when a wheel gap extended an older hit into other cells.
    measured_grid: Grid | None = None
    # Advisory geometry for comparing a heading. Every executable sweep uses grid.
    direction_grid: Grid | None = None

    def measured_history(self):
        return self if self.measured_grid is None else replace(self, grid=self.measured_grid, measured_grid=None)

    def for_solve(self, pose, contact, now):
        # The witness belongs to the exposure that measured it. Keep it
        # alongside this immutable solve, at the existing tracking clearance.
        if contact is not None and now >= contact.expires_at:
            contact = None
        geometry = self.for_pose(pose)
        return geometry if geometry.retained_contact is contact else replace(geometry, retained_contact=contact)

    def for_pose(self, pose, maximum=ROUTE_CLEARANCE_M):
        # If the nominal route begins alongside a measured wall, the tracker
        # can use a smaller geometric join tolerance, checked by both sides.
        lp = self.local(pose)
        clearance = maximum
        if maximum > .03 and not self.grid.box_clear(*body_box(lp,tracking_body(maximum))):
            clearance = .03
        return self if self.clearance == clearance else replace(self, clearance=clearance)

    def local(self, pose):
        return Pose(pose.x-self.origin[0], pose.y-self.origin[1], pose.yaw)

    def safe(self, start, leg):
        if self.retained_contact is not None and self.retained_contact.blocks(start, (leg,), self.clearance):
            return False
        # swept_clear uses positive path length for its envelope. Checking
        # a reverse primitive backwards covers exactly the same chassis sweep.
        if leg.distance < 0:
            start = leg.advance(start)
            leg = Segment(-leg.distance, -leg.angle)
        return swept_clear(self.grid, self.local(start), leg, tracking_body(self.clearance), NO_PERSON, 0.)


class _MeasuredGrid(Grid):
    def box_clear(self, *box):
        # A rolling map boundary or unobserved cell is not a measured obstacle.
        return not any(kind == 'occupied' for kind, _, _ in self.box_contacts(*box))


class _MapHistory:
    """Single-writer rolling map. Transient people have independent timestamps."""
    def __init__(self, resolution, size=16., *, wheel_world=None):
        self.wheel_world = wheel_world
        self.static = HistoryMap(resolution, STATIC_CONTACT_S, size, conservative_free=False)
        self.dynamic = HistoryMap(resolution, PERSON_CONTACT_S, size, conservative_free=False)
        self.person_edges = PersonEdgeHistory(resolution, PERSON_CONTACT_S, STATIC_CONTACT_S)
        self.static_depth = StaticDepthHistory(STATIC_CONTACT_S)
        self.last_transient = -math.inf
        self.cancelled = None
        self.fusion_timings = None

    def fork(self):
        pending = copy(self)
        pending.static = self.static.fork()
        pending.dynamic = self.dynamic.fork()
        pending.person_edges = self.person_edges.fork()
        pending.static_depth = copy(self.static_depth)
        return pending

    @staticmethod
    def _direction_grid(collision, single_view, frame, origin, resolution):
        if single_view is None:
            return None
        # A classified edge can project to one XYZ voxel in history while
        # its current measured source square touches several world cells.
        # Protect that full area even if it overlaps a previous uncertain hit.
        r, c = np.unravel_index(single_view, collision.shape)
        current = patch_evidence(_occupied(frame), frame.origin, resolution, (0., 0., 0.), frame.pose,
                                 origin[0]+(c+.5)*resolution, origin[1]+(r+.5)*resolution,
                                 resolution/2, resolution/2)
        historical_only = single_view[current != 1]
        if not historical_only.size:
            return None
        direction = collision.astype(np.int8)
        direction.flat[historical_only] = -1
        return _MeasuredGrid.from_cells(direction, resolution)

    def _collision_cells(self, world, origin, pose, stamp, epoch, bridges, oldest_hit):
        """Allow for relative pose error only around surviving older hits.

        Build a temporary collision envelope. The measurement history and its
        timestamps stay intact, and reobserved or expired cells shed the margin.
        """
        occupied = world == 1
        if not bridges:
            return occupied
        rows, cols = np.nonzero(oldest_hit < bridges[-1].end_s)
        if not len(rows):
            return occupied
        res = self.static.resolution
        radii = np.hypot(origin[0]+(cols+.5)*res-pose[0], origin[1]+(rows+.5)*res-pose[1]) + .71*res
        first_gap = np.searchsorted([gap.end_s for gap in bridges], oldest_hit[rows, cols], side="right")
        pad_cells = np.zeros(len(rows), dtype=np.int32)
        for i in np.unique(first_gap):
            move, yaw = self.wheel_world.gap_map_error(epoch, bridges[i].start_s, stamp)
            if not math.isfinite(move + yaw):
                # A different epoch won the race. The worker discards this revision.
                return np.ones_like(occupied)
            selected = first_gap == i
            chord = 2.*math.sin(min(math.pi, yaw)*.5)
            pad_cells[selected] = np.minimum(max(world.shape), np.ceil((move+radii[selected]*chord)/res))
        # Group only the positive cells, using a few bounded distance buckets.
        # Newer hits do not inherit error from gaps before their own exposure.
        sizes = np.unique(pad_cells[pad_cells > 0])
        if not len(sizes):
            return occupied
        previous = 0
        for group in np.array_split(sizes, min(8, len(sizes))):
            cells = group[-1]
            selected = (previous < pad_cells) & (pad_cells <= cells)
            previous = cells
            seeds = np.zeros(world.shape, np.uint8)
            seeds[rows[selected], cols[selected]] = 1
            kernel = np.ones((2*cells+1, 2*cells+1), np.uint8)
            occupied |= cv2.dilate(seeds, kernel).astype(bool)
        return occupied

    def update(self, frame, epoch, revision):
        cancelled = self.cancelled
        if cancelled is not None and cancelled():
            return None
        cells = np.asarray(frame.cells)
        transient = frame.dynamic
        if transient is None:
            transient = np.zeros(cells.shape, bool)
        else:
            transient = np.asarray(transient, bool)
        # The raster distinguishes person-only hits from cells where another
        # measured surface coexists. Keep that surface when semantics are explicit.
        stable = cells if frame.static is None else np.asarray(frame.static)
        if frame.static is None and transient.any():
            stable = np.where(transient, -1, stable).astype(np.int8)
        unclassified = (cells == 1) & (stable != 1)
        edges = frame.person_edges
        if edges is not None:
            # These hits retain their height so later depth can clear a sleeve
            # without erasing an independently observed leg in that column.
            row, col = edges.cells.T
            unclassified[row, col] = False
        hits = transient | unclassified
        if np.any(hits):
            self.last_transient = frame.stamp
        pp = _pose(frame.pose)
        pose = (pp.x, pp.y, pp.yaw)
        bridges = (self.wheel_world.recent_wheel_bridges(epoch, frame.stamp-self.static.ttl, frame.stamp)
                   if self.wheel_world is not None else ())
        stable = self.static_depth.update(frame, stable, epoch,
                                          last_uncertain_at=bridges[-1].end_s if bridges else -math.inf)
        layers = [(self.static, stable)]
        if frame.stamp-self.last_transient <= self.dynamic.ttl:
            occupied = np.where(hits, 1, np.where(cells >= 0, 0, -1)).astype(np.int8)
            layers.append((self.dynamic, occupied))
        HistoryMap.update_layers(frame.stamp, pose, layers, frame.origin, epoch, cancelled=cancelled,
                                 timings=self.fusion_timings)
        if cancelled is not None and cancelled():
            return None
        res = self.static.resolution
        oldest_hit = np.full((self.static.side, self.static.side), np.inf) if bridges else None
        world, origin = self.static.world_window(frame.stamp, oldest_hit=oldest_hit)
        if len(layers) > 1:
            transient_world, _ = self.dynamic.world_window(frame.stamp, oldest_hit=oldest_hit)
            world[transient_world==1] = 1
        depth, geom, mount = frame.edge_depth or (None, None, None)
        if self.fusion_timings is not None:
            started, cpu_started = time.perf_counter(), time.thread_time()
        samples = edges.points if edges is not None else None
        edge_points, edge_times = self.person_edges.update(frame.stamp, epoch, pose, samples, depth=depth, geom=geom,
                                                          mount=mount, with_stamps=True)
        if len(edge_points):
            row, col, inside = indices(edge_points, origin, res, world.shape, return_mask=True)
            world[row, col] = 1
            if oldest_hit is not None:
                np.minimum.at(oldest_hit, (row, col), edge_times[inside])
        single_view = self.static_depth.overlay(world, origin, res, oldest_hit)
        if self.fusion_timings is not None:
            self.fusion_timings.update(static_points_cleared_by_depth=self.static_depth.cleared,
                                       person_edge_cells=0 if edges is None else len(edges.cells),
                                       person_edge_voxels=len(edge_points),
                                       person_edge_cleared_by_depth=self.person_edges.cleared_count,
                                       person_edge_wall_ms=(time.perf_counter()-started)*1000.,
                                       person_edge_thread_cpu_ms=(time.thread_time()-cpu_started)*1000.)
        collision_cells = self._collision_cells(world, origin, pose, frame.stamp, epoch, bridges, oldest_hit)
        grid = _MeasuredGrid.from_cells(collision_cells, res)
        measured = (_MeasuredGrid.from_cells(world == 1, res)
                    if bridges and np.any(collision_cells & (world != 1)) else None)
        direction = self._direction_grid(collision_cells, single_view, frame, origin, res)
        world.setflags(write=False)
        return _Geometry(world, origin, res, grid, revision, frame.stamp,
                         observed=frame.has_depth_returns, measured_grid=measured, direction_grid=direction)


def _to_point(start, xy, heading=None, *, reverse=False, align=.045, stop=.04):
    """Constant-curvature arrival where feasible; bounded heading change otherwise."""
    dx, dy = xy[0]-start.x, xy[1]-start.y
    distance = math.hypot(dx, dy)
    segments = []
    yaw = start.yaw
    if distance > stop:
        course = math.atan2(dy, dx)
        delta = _wrapped(course-yaw)
        sign = -1. if reverse and abs(delta) > math.radians(115.) else 1.
        if sign < 0:
            delta = _wrapped(delta-math.pi)
        if abs(delta) <= math.radians(40.):
            length = distance if abs(delta) < 1.e-6 else distance*delta/math.sin(delta)
            segments.append(Segment(sign*length, 2.*delta))
            yaw += 2.*delta
        else:
            segments.extend((Segment(0., delta), Segment(sign*distance, 0.)))
            yaw += delta
    if heading is not None and abs(_wrapped(heading-yaw)) > align:
        segments.append(Segment(0., _wrapped(heading-yaw)))
    return tuple(segments)


def _clear_prefix(geometry, start, segments):
    return _swept_prefix(geometry.safe, start, segments)


def _camera_sight(goal, pose):
    x, y = apply_planar(inverse_planar((pose.x, pose.y, pose.yaw)), goal.target_xy)
    x -= goal.camera_xy[0]
    y -= goal.camera_xy[1]
    return abs(math.atan2(y, x)), math.hypot(x, y)


def _unsupported_follow_turn(goal, start, legs):
    """A turn away from the person needs a checked departure after the pivot."""
    if not legs or legs[0].distance or goal is None or goal.mode != 'follow' or goal.target_xy is None:
        return False
    ahead, side = apply_planar(inverse_planar((start.x, start.y, start.yaw)), goal.station_xy)
    if math.hypot(ahead, side) <= .08:
        # At the desired station the heading is itself the objective. No
        # departure is planned or required for this final alignment.
        return False
    before, _ = _camera_sight(goal, start)
    after, _ = _camera_sight(goal, legs[0].advance(start))
    if after <= before + 1.e-8:
        return False
    # Require continuous travel out of the turn beyond the same arrival
    # tolerance used by _to_point. A 1 cm clipped edge or a turn back in
    # place does not establish an exit. A rearward station may need reverse.
    travel = 0.
    for leg in legs[1:]:
        if not leg.distance:
            if travel or leg.angle * legs[0].angle <= 0.:
                break
        else:
            if travel * leg.distance < 0.:
                break
            travel += leg.distance
            if travel > .08 or (ahead < -.08 and travel < -.08):
                return False
    return True


def _swept_prefix(safe, start, segments):
    """Truncate at a measured contact, including between two path samples."""
    prefix = []
    for leg in segments:
        if safe(start, leg):
            prefix.append(leg)
            start = leg.advance(start)
            continue
        low, high = 0., 1.
        for _ in range(9):
            middle = .5*(low+high)
            if safe(start, Segment(leg.distance*middle, leg.angle*middle)):
                low = middle
            else:
                high = middle
        if abs(leg.distance)*low > .01 or abs(leg.angle)*low > .02:
            prefix.append(Segment(leg.distance*low, leg.angle*low))
        return tuple(prefix), False
    return tuple(prefix), True


def _path_clear(geometry, start, segments):
    for leg in segments:
        if not geometry.safe(start, leg):
            return False
        start = leg.advance(start)
    return True


def _guide_grid(geometry):
    scale = max(1, round(.15/geometry.resolution))
    a = geometry.cells != 1
    rows, cols = a.shape
    padded = np.pad(a, ((0, -rows%scale),(0, -cols%scale)), constant_values=False)
    free = padded.reshape(padded.shape[0]//scale,scale,padded.shape[1]//scale,scale).all(axis=(1,3))
    step = geometry.resolution*scale
    contact = geometry.retained_contact
    if contact is not None:
        # Mark coarse cells overlapping the original, potentially rotated square.
        # Final arc sweeps use the original square, even outside the history window.
        x, y = contact.world_center
        x -= geometry.origin[0]
        y -= geometry.origin[1]
        yaw = contact.frame.pose[2]
        c, s = math.cos(yaw), math.sin(yaw)
        half = contact.frame.resolution / 2.
        extent = half * (abs(c) + abs(s))
        col0, col1 = max(0, math.floor((x-extent)/step)), min(free.shape[1], math.ceil((x+extent)/step))
        row0, row1 = max(0, math.floor((y-extent)/step)), min(free.shape[0], math.ceil((y+extent)/step))
        if row0 < row1 and col0 < col1:
            rows, cols = np.ogrid[row0:row1, col0:col1]
            dx, dy = (cols+.5)*step-x, (rows+.5)*step-y
            radius = half + step*(abs(c)+abs(s))*.5
            free[row0:row1, col0:col1] &= ~((abs(c*dx+s*dy) < radius) & (abs(-s*dx+c*dy) < radius))
    distances = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 3)*step
    return free, distances, step


def _guide(geometry, start, xy, clearance, guide_grid, interrupted):
    """A coarse global 8-connected guide. Actual chassis sweeps are checked separately."""
    free, distances, step = guide_grid
    walk = distances > clearance
    def cell(x, y):
        return (math.floor((x-geometry.origin[0])/step), math.floor((y-geometry.origin[1])/step))
    def inside(node):
        return 0<=node[0]<walk.shape[1] and 0<=node[1]<walk.shape[0]
    first, goal = cell(start.x, start.y), cell(*xy)
    if not inside(first) or not inside(goal):
        return ()
    # Permit a checked entry/exit for an axle close to a measured obstacle.
    # The clearance alone cannot describe its long asymmetric footprint.
    if not (free[first[1],first[0]] and free[goal[1],goal[0]]):
        return ()
    walk[first[1],first[0]] = walk[goal[1],goal[0]] = True
    # The clearance ring can isolate a real but too-close endpoint. Reject
    # disconnected endpoints before the Python search exhausts the whole grid.
    _, components = cv2.connectedComponents(walk.astype(np.uint8), connectivity=8)
    if components[first[1],first[0]] != components[goal[1],goal[0]]:
        return ()
    parent, costs = {}, {first:0.}
    pending = [(math.dist(first,goal), 0., first)]
    diagonal = math.sqrt(2.)
    moves = ((-1,0,1.),(0,1,1.),(1,0,1.),(0,-1,1.),
             (-1,1,diagonal),(-1,-1,diagonal),(1,-1,diagonal),(1,1,diagonal))
    examined = 0
    while pending:
        if examined % 32 == 0 and interrupted():
            return ()
        examined += 1
        _, cost, at = heappop(pending)
        if costs[at] != cost:
            continue
        if at == goal:
            path = [at]
            while path[-1] != first:
                path.append(parent[path[-1]])
            # Keep only turns in the polyline; eliminate long runs of lattice samples.
            path.reverse()
            points = [path[j] for j in range(1,len(path)-1)
                      if (path[j][0]-path[j-1][0],path[j][1]-path[j-1][1]) !=
                         (path[j+1][0]-path[j][0],path[j+1][1]-path[j][1])]
            return tuple((geometry.origin[0]+(x+.5)*step, geometry.origin[1]+(y+.5)*step)
                         for x,y in points) + (xy,)
        for dx,dy,step_cost in moves:
            nxt = (at[0]+dx, at[1]+dy)
            if not inside(nxt) or not walk[nxt[1],nxt[0]]:
                continue
            new = cost + step_cost
            if new >= costs.get(nxt, math.inf):
                continue
            costs[nxt], parent[nxt] = new, at
            heappush(pending,(new+math.dist(nxt,goal),new,nxt))
    return ()


def _detour(geometry, start, xy, heading, guide_grid, interrupted):
    for clearance in (MEASURED_BODY.radius+.10, MEASURED_BODY.width*.5+.10):
        if interrupted():
            return ()
        points = _guide(geometry, start, xy, clearance, guide_grid, interrupted)
        segments, pose, index = [], start, 0
        while index < len(points):
            for j in range(len(points)-1, index-1, -1):
                if interrupted():
                    return ()
                legs = _to_point(pose, points[j], heading if j==len(points)-1 else None)
                if _path_clear(geometry, pose, legs):
                    segments.extend(legs)
                    for leg in legs:
                        pose = leg.advance(pose)
                    index = j+1
                    break
            else:
                break
        if points and index == len(points):
            return tuple(segments)
    return ()


def _approach_before_side_turn(geometry, pose, goal, ideal_prefix, alternate, xy, heading):
    """Keep making progress toward the station if the checked bypass remains reachable."""
    if not ideal_prefix or ideal_prefix[0].distance <= .08 or len(alternate) < 2 or alternate[0].distance:
        return alternate
    lead = bounded_local_segment(ideal_prefix[0])
    join = lead.advance(pose)
    if (math.dist((join.x, join.y), goal.station_xy) >= math.dist((pose.x, pose.y), goal.station_xy)
            or not geometry.safe(pose, lead)):
        return alternate
    # Committing a clipped straight ahead of a wall can remove the room
    # needed to swing the vehicle's long front overhang. Verify the entire
    # connection from the new axle pose before changing the checked bypass.
    tail = _to_point(join, xy, heading, reverse=True, stop=.08, align=.08)
    return (lead, *tail) if _path_clear(geometry, join, tail) else alternate


def _pivot_cost(goal, pose, legs, coast_yaw):
    """Total steering including residual turn, and camera bearing at departure."""
    turn = legs[0]
    after = turn.advance(pose)
    sight, _ = _camera_sight(goal, after)
    if len(legs) > 1 and legs[1].distance > 0.:
        ahead = bounded_local_segment(legs[1]).advance(after)
        sight = max(sight, _camera_sight(goal, ahead)[0])
    return abs(turn.angle - coast_yaw) + sum(abs(leg.angle) for leg in legs[1:]) + sight


def _side_station(goal, delta):
    dx, dy = (g-t for g,t in zip(goal.station_xy, goal.target_xy))
    c, s = math.cos(delta), math.sin(delta)
    return ((goal.target_xy[0]+c*dx-s*dy, goal.target_xy[1]+s*dx+c*dy), goal.heading+delta)


def _follow_bypass(geometry, pose, goal, bypass, coast_yaw, interrupted, direct, ideal_prefix,
                   stations, *, inner_station=None):
    """Prefer verified forward travel when an unconfirmed hit forces a large pivot."""
    refined = _rolling_departure(geometry, pose, goal, bypass, coast_yaw, interrupted,
                                 inner_station=inner_station)
    direction_grid = geometry.direction_grid
    if (direction_grid is None or goal.mode != 'follow' or not refined or refined[0].distance
            or abs(refined[0].angle) < .35 or not direct or direct[0].distance <= 0.
            or not ideal_prefix or ideal_prefix[0].distance <= 0.):
        return refined
    # The direction-only grid explains why the direct sweep failed. It can
    # never certify a leg. Retained contacts apply to this comparison as well.
    if not _path_clear(replace(geometry, grid=direction_grid), pose, direct):
        return refined
    first = direct[0]
    lookahead = min(first.distance, NEAR_LOOKAHEAD_M)
    if lookahead < NEAR_LOOKAHEAD_M / 2:
        return refined
    curvature = first.angle / first.distance
    # Before turning in place, try a small steering change and a complete
    # translating connection to the ideal or nearest intermediate ring station.
    # Mirror an existing bend. On a straight course, preserve measured yaw
    # momentum or, when stationary, the side of the already checked bypass.
    preferred = first.angle if abs(first.angle) > 1.e-6 else coast_yaw or refined[0].angle
    steer = math.copysign(.175, preferred)  # half the side-station spacing
    inner_stations = (stations[0], _side_station(goal, steer), _side_station(goal, -steer))
    sight_limit = max(_camera_sight(goal, pose)[0], _camera_sight(goal, refined[0].advance(pose))[0])
    for angle in (steer, -steer):
        if interrupted is not None and interrupted():
            return refined
        lead = Segment(lookahead, angle)
        join = lead.advance(pose)
        if (_camera_sight(goal, join)[0] > sight_limit + 1.e-8
                or math.dist((join.x, join.y), goal.station_xy) >= math.dist((pose.x, pose.y), goal.station_xy)
                or not geometry.safe(pose, lead)):
            continue
        for xy, heading in inner_stations:
            tail = _to_point(join, xy, heading, stop=.08, align=.08)
            if tail and tail[0].distance > .08 and _path_clear(geometry, join, tail):
                return (lead, *tail)
    # A partial direct approach is useful only if a complete escape to a
    # standoff station is still available after it. Leave a grid cell before
    # the clipping boundary and avoid a series of shrinking centimetre steps.
    travel = min(lookahead, ideal_prefix[0].distance - geometry.resolution)
    if travel < NEAR_LOOKAHEAD_M / 2:
        return refined
    lead = Segment(travel, curvature * travel)
    join = lead.advance(pose)
    if (math.dist((join.x, join.y), goal.station_xy) >= math.dist((pose.x, pose.y), goal.station_xy)
            or not geometry.safe(pose, lead)):
        return refined
    for xy, heading in stations:
        if interrupted is not None and interrupted():
            break
        tail = _to_point(join, xy, heading, stop=.08, align=.08)
        if (any(leg.distance > .08 for leg in tail) and not _unsupported_follow_turn(goal, join, tail)
                and _path_clear(geometry, join, tail)):
            return (lead, *tail)
    return refined


def _rolling_departure(geometry, pose, goal, route, coast_yaw, interrupted=None, *, inner_station=None):
    """Trade some of a side pivot for a checked arc to the same exit pose."""
    if (goal.mode != 'follow' or len(route) < 2 or route[0].distance
            or route[1].distance <= .08 or goal.target_xy is None):
        return route
    turn, depart = route[:2]
    after = turn.advance(pose)
    if _camera_sight(goal, after)[0] <= _camera_sight(goal, pose)[0] and turn.angle * coast_yaw >= 0.:
        return route
    exit_pose = depart.advance(after)
    suffix = route[2:]
    if suffix and not suffix[0].distance:
        exit_pose = suffix[0].advance(exit_pose)
        suffix = suffix[1:]
    exits = [((exit_pose.x, exit_pose.y), exit_pose.yaw)]
    if inner_station is not None and not suffix:
        exits.append(inner_station)
    best, cost = route, _pivot_cost(goal, pose, route, coast_yaw)
    # At most six alternative connections. Every accepted curve reaches the
    # checked waypoint or another complete station on the same standoff ring.
    for portion in (.5, 2./3., .75):
        if interrupted is not None and interrupted():
            break
        pivot = Segment(0., portion * turn.angle)
        start = pivot.advance(pose)
        for xy, heading in exits:
            tail = _to_point(start, xy, heading, align=1.e-8)
            if not tail or tail[0].distance <= .08:
                continue
            connection = (pivot, *tail)
            trial = (*connection, *suffix)
            score = _pivot_cost(goal, pose, trial, coast_yaw)
            if score < cost and _path_clear(geometry, pose, connection):
                best, cost = trial, score
    return best


def _heading_route(goal, pose, geometry):
    legs = _near_goal_legs(goal, pose)
    prefix, clear = _clear_prefix(geometry, pose, legs)
    if goal.mode == 'align':
        reason = 'blocked' if not clear else 'heading' if legs else 'reached'
        return prefix, f'edge_alignment_{reason}', None
    reason = 'sweep_blocked' if not clear else 'heading' if legs else 'heading_reached'
    return prefix, f'search_{reason}', None


def _solve(goal, pose, geometry, visited, *, publish_prefix=None, interrupted=None,
           local_candidate=None, coast_yaw=0.):
    geometry = geometry.for_pose(pose)
    if goal.mode == 'follow' and goal.evidence_kind in ('provisional_range', 'last_metric_course'):
        direct = _near_goal_legs(goal, pose)
        if not direct:
            reason = ('last_course_unavailable' if goal.evidence_kind == 'last_metric_course'
                      else 'provisional_station_reached')
            return (), reason, None
        prefix, clear = _clear_prefix(geometry, pose, direct)
        if not prefix or _unsupported_follow_turn(goal, pose, prefix):
            return (), 'no_reachable_route', None
        return prefix, 'follow_station' if clear else 'measured_route_limit', None
    if goal.mode in ('search', 'align'):
        return _heading_route(goal, pose, geometry)
    candidates = []
    if goal.mode == 'explore':
        local_pose = geometry.local(pose)
        local_seen = tuple((x-geometry.origin[0],y-geometry.origin[1]) for x,y in visited)
        target = tuple(x-o for x,o in zip(goal.target_xy,geometry.origin))
        for choice in _frontier_goals(geometry.grid, geometry.cells, local_pose, target,
                                      MEASURED_BODY, local_seen, 8):
            candidates.append(((choice.xy[0]+geometry.origin[0], choice.xy[1]+geometry.origin[1]),
                               choice.yaw))
        if not candidates:
            # If there is no observed frontier, inspect the last credible station once.
            if any(math.dist(goal.station_xy, previous)<.45 for previous in visited):
                return (), 'exploration_observations_exhausted', None
            candidates.append((goal.station_xy,goal.heading))
    else:
        candidates.append((goal.station_xy, goal.heading))
        # The ideal station can be occupied. Nearby positions on the same
        # camera-to-person distance ring allow the car to keep facing the person.
        footprint = Segment(0., 0.)
        if not geometry.safe(pose, footprint):
            if geometry.measured_grid is not None and geometry.measured_history().safe(pose, footprint):
                return (), 'wheel_gap_local_review', None
            return (), 'measured_chassis_contact', None
        for delta in (.35,-.35,.7,-.7):
            candidates.append(_side_station(goal, delta))
    best = ()
    # A different station on the same follow-distance ring may be reachable
    # directly. Check all those sweeps before spending time on a detour.
    direct, ideal_prefix = (), ()
    pivot_fallback = None
    dx, dy = goal.station_xy[0]-pose.x, goal.station_xy[1]-pose.y
    station_ahead = dx*math.cos(pose.yaw) + dy*math.sin(pose.yaw) > .08
    for index, (xy, heading) in enumerate(candidates):
        legs = _to_point(pose, xy, heading, reverse=goal.mode=='follow',
                         stop=.08 if goal.mode=='follow' else .12,
                         align=.08 if goal.mode=='follow' else .09)
        if best:
            clear = _path_clear(geometry, pose, legs)
        else:
            best, clear = _clear_prefix(geometry, pose, legs)
            if _unsupported_follow_turn(goal, pose, best):
                # Continue evaluating partial alternatives as well as full bypasses.
                best = ()
        if index == 0:
            direct, ideal_prefix = legs, best
        if clear:
            if _unsupported_follow_turn(goal, pose, legs):
                continue
            if index and goal.mode == 'follow':
                legs = _approach_before_side_turn(geometry, pose, goal, ideal_prefix, legs, xy, heading)
                if station_ahead and legs and not legs[0].distance:
                    cost = _pivot_cost(goal, pose, legs, coast_yaw)
                    if pivot_fallback is None or cost < pivot_fallback[0]:
                        pivot_fallback = (cost, legs, heading)
                    continue
                if pivot_fallback is not None and legs:
                    end = legs[0].advance(pose)
                    if legs[0].distance < 0. or dx*(end.x-pose.x) + dy*(end.y-pose.y) <= 0.:
                        continue
            reason = ('following_distance' if not legs and goal.mode=='follow' else
                      'observation_position' if goal.mode=='explore' else 'follow_station')
            return legs, reason, xy if goal.mode=='explore' else None
    if pivot_fallback is not None:
        _, legs, heading = pivot_fallback
        inner = _side_station(goal, .5 * _wrapped(heading-goal.heading))
        return _follow_bypass(geometry, pose, goal, legs, coast_yaw, interrupted,
                              direct, ideal_prefix, candidates, inner_station=inner), 'follow_station', None
    # A local curve is an optional first edge in the global search. Check it
    # in this map, then connect all the way to a station before accepting it.
    # A missing or blocked hint leaves the ordinary detour search available.
    if (local_candidate is not None and goal.mode == 'follow'
            and all(map(math.isfinite, (local_candidate.distance, local_candidate.angle)))
            and (abs(local_candidate.distance) > .01 or abs(local_candidate.angle) > .02)
            and geometry.safe(pose, local_candidate)):
        join = local_candidate.advance(pose)
        for xy, heading in candidates:
            tail = _to_point(join, xy, heading, reverse=True, stop=.08, align=.08)
            if not _unsupported_follow_turn(goal, pose, (local_candidate, *tail)) and _path_clear(geometry, join, tail):
                return (local_candidate, *tail), 'follow_station', None
    fallback = best, 'measured_route_limit' if best else 'no_reachable_route', None
    if best and publish_prefix is not None:
        publish_prefix(fallback)
    if interrupted is None:
        interrupted = lambda: False
    guide_grid = None
    for xy,heading in candidates:
        if interrupted():
            break
        if guide_grid is None:
            guide_grid = _guide_grid(geometry)
        detour = _detour(geometry, pose, xy, heading, guide_grid, interrupted)
        if detour and not _unsupported_follow_turn(goal, pose, detour) and not interrupted():
            detour = _follow_bypass(geometry, pose, goal, detour, coast_yaw, interrupted,
                                    direct, ideal_prefix, candidates)
            return detour, 'obstacle_detour', xy if goal.mode=='explore' else None
    return fallback


@dataclass(frozen=True)
class _Input:
    scope: tuple
    serial: int
    goal: object
    pose: Pose
    generation: int
    goal_generation: int
    paired_rgb_at: float | None = None


@dataclass(frozen=True)
class _Job:
    data: _Input
    geometry: _Geometry
    fence: int
    visited: tuple
    queued_at: float = 0.


@dataclass(frozen=True)
class _Answer:
    job: _Job
    legs: tuple
    reason: str
    destination: tuple | None
    preliminary: bool = False
    checked_windows: tuple = ()
    view_contact: NearContact | None = None
    ready_at: float | None = None


def _same_destination(old, new, pose):
    if old is None or new is None:
        return False
    if (old.identity != new.identity or old.evidence_kind != new.evidence_kind
            and 'provisional_range' in (old.evidence_kind, new.evidence_kind)):
        return False
    if old.mode != new.mode:
        # A visible bearing and an observed loss can name the same turn.
        # A station approach, a reversal and a frontier search are distinct objectives.
        if 'explore' in (old.mode, new.mode):
            return False
        a, b = _near_goal_legs(old, pose), _near_goal_legs(new, pose)
        return (len(a) == len(b) == 1 and not a[0].distance and not b[0].distance
                and a[0].angle*b[0].angle > 0. and abs(a[0].angle-b[0].angle) < .22)
    if old is new:
        return True
    if old.mode in ('align', 'search'):
        a, b = _wrapped(old.heading-pose.yaw), _wrapped(new.heading-pose.yaw)
        return (a*b > 0. or max(abs(a),abs(b)) <= .045) and abs(_wrapped(a-b)) < .22
    if (math.dist(old.station_xy,new.station_xy)>=.25 or
            abs(_wrapped(old.heading-new.heading))>=.22):
        return False
    if old.mode=='follow':
        c,s = math.cos(pose.yaw),math.sin(pose.yaw)
        def along(pt):
            return (pt[0]-pose.x)*c+(pt[1]-pose.y)*s
        a,b = along(old.station_xy),along(new.station_xy)
        if a*b<0 and min(abs(a),abs(b))>.04:
            return False
    return True


def _same_capture_range_upgrade(old, new):
    if (old is None or old.identity is None or old.identity != new.identity or old.epoch != new.epoch
            or old.cap != new.cap or new.cap <= 0
            or new.mode != 'follow' or new.target_xy is None
            or not 0. < old.evidence_at-new.evidence_at <= MAX_PAIR_SKEW_US*1.e-6 + HOST_PAIR_TOLERANCE_S):
        return False
    if new.evidence_kind == 'provisional_range':
        return old.mode == 'search' and old.evidence_kind == 'candidate_pending'
    return new.evidence_kind == 'metric' and (old.mode, old.evidence_kind) in (
        ('align', 'visible_bearing'), ('search', 'candidate_pending'), ('search', 'range_pending'))


def _route_has_newer_goal(route, data):
    # A paired range selection advances goal authority even when its depth exposure precedes RGB.
    return (route is not None and route.source_stamp > data.goal.evidence_at
            and not (data.paired_rgb_at == route.source_stamp
                     and route.goal_generation is not None and route.goal_generation < data.goal_generation
                     and _same_capture_range_upgrade(route.source_goal, data.goal)))


def _supports_station_arc(route, goal, pose):
    """May the current finite arc finish while a farther station is being solved?"""
    if goal.evidence_kind != 'metric' or goal.target_xy is None:
        return False
    rest = route_remainder(route, pose)
    if not rest or not rest[1]:
        return False
    join, (arc,) = rest
    end = arc.advance(join)
    if (not arc.distance or abs(arc.angle) >= .22
            or math.dist((end.x, end.y), route.source_goal.station_xy) > route.clearance_m):
        return False
    # Only an actual station approach qualifies. The new station must lie
    # past its endpoint in the driving direction and inside the terminal
    # tangent corridor. A detour or a sideways/reversed objective needs a new path.
    along, lateral = apply_planar(inverse_planar((end.x, end.y, end.yaw)), goal.station_xy)
    sign = math.copysign(1., arc.distance)
    if sign * along <= 0. or abs(lateral) > route.clearance_m:
        return False
    # Fresh metric geometry gives both the camera bearing and desired range.
    # The validated curve must bring the range towards its setpoint and keep
    # the person facing the camera, including on a reversing curve.
    bearing, distance = _camera_sight(goal, pose)
    if bearing >= math.pi / 2.:
        return False
    middle_bearing, middle_distance = _camera_sight(goal, arc.advance(join, .5))
    end_bearing, end_distance = _camera_sight(goal, end)
    _, desired_distance = _camera_sight(goal, Pose(*goal.station_xy, goal.heading))
    return (max(middle_bearing, end_bearing) <= max(bearing, .08)
            and sign * (distance - middle_distance) > 0.
            and sign * (middle_distance - end_distance) > 0.
            and sign * (end_distance - desired_distance) >= 0.)


def _supports_remaining_route(route, goal, pose):
    """A newer goal may cover the finite distance or turn left on a checked route."""
    source = route.source_goal
    if (source is None or goal is None or source.identity != goal.identity or
            source.evidence_kind != goal.evidence_kind and
            'provisional_range' in (source.evidence_kind, goal.evidence_kind)):
        return False
    if source.course_velocity is not None and goal.course_velocity is None:
        # Motion prediction may extend the stopping corridor beyond the station
        # of a standing person. Let a new finite path recover the ordinary station.
        return False
    if (source.mode in ('align', 'search', 'follow') and goal.mode in ('align', 'search', 'follow')
            and route.segments and all(not leg.distance for leg in route.segments)):
        desired = _near_goal_legs(goal, pose)
        if not desired:
            return False
        if not desired[0].distance:
            rest = route_remainder(route, pose)
            if not rest or not rest[1]:
                return False
            turn = desired[0].angle
            return (all(leg.angle * turn > 0. for leg in rest[1])
                    and abs(sum(leg.angle for leg in rest[1])) <= abs(turn) + 1.e-8)
    if source.mode != goal.mode:
        return _same_destination(source, goal, pose)
    if source.mode == "follow" and goal.evidence_at > source.evidence_at:
        axle = (pose.x, pose.y)
        if math.dist(axle, goal.station_xy) <= .08 < math.dist(axle, source.station_xy):
            return False
        if (route.reason == 'global_first_leg' and len(route.segments) == 1
                and route.segments[0].distance > NEAR_LOOKAHEAD_M+1.e-8):
            # Even a small inward goal update can move the station behind
            # the old endpoint. Only renew travel still serving the new goal.
            if goal.evidence_kind != 'metric' or goal.target_xy is None:
                return False
            rest = route_remainder(route, pose)
            if not rest or not rest[1]:
                return False
            join, (remaining,) = rest
            desired = _near_goal_legs(goal, join)
            return bool(desired and _serves_first_edge(remaining, desired[0], route.clearance_m))
        if (math.dist(axle, goal.station_xy) <= .08 and abs(_wrapped(goal.heading-pose.yaw)) <= .08
                < abs(_wrapped(source.heading-pose.yaw))):
            return False
    if _same_destination(source, goal, pose):
        return True
    if (source.mode != "follow" or goal.evidence_at <= source.evidence_at
            or len(route.segments) != 1
            or abs(_wrapped(source.heading - goal.heading)) >= .22):
        return False
    leg = route.segments[0]
    if not leg.distance:
        return False
    if abs(leg.angle) > 1.e-6:
        return _supports_station_arc(route, goal, pose)
    dx = goal.station_xy[0] - source.station_xy[0]
    dy = goal.station_xy[1] - source.station_xy[1]
    c, s = math.cos(route.start.yaw), math.sin(route.start.yaw)
    return (math.copysign(1., leg.distance) * (dx*c + dy*s) > 0.
            and abs(dy*c - dx*s) <= route.clearance_m)


def _near_goal_legs(goal, pose):
    if goal.mode == "follow":
        legs = _to_point(pose, goal.station_xy, goal.heading, reverse=True, stop=.08, align=.08)
        if goal.evidence_kind == 'last_metric_course':
            # Carry the confirmed approach; a delayed replan must not initiate
            # a pivot or reverse to recover an already passed station.
            return legs[:1] if legs and legs[0].distance > 0. else ()
        if goal.evidence_kind == 'provisional_range' and legs:
            return (bounded_local_segment(legs[0]),)
        return legs
    if goal.mode in ('search', 'align'):
        turn = _wrapped(goal.heading-pose.yaw)
        return (Segment(0., turn),) if abs(turn) > .045 else ()
    # Exploration requires the global solver to select a reachable observation station.
    return ()


def _check_station_prefix(goal, progress, start, desired, frame, history, now, *,
                          clearance, retained_contact, sources, allow_extension):
    # Developing an approach from a confirmed position requires an actual
    # depth raster. Preserve the short edge for bearing-only, reverse, gap
    # recovery, and legacy grid-only sources without capture provenance.
    if (allow_extension and goal is not None and goal.mode == 'follow'
            and goal.evidence_kind == 'metric' and goal.target_xy is not None
            and now < goal.valid_until and frame.source_depth_valid is True and history is not None
            and desired.distance > NEAR_LOOKAHEAD_M):
        length = bounded_local_segment(desired, METRIC_APPROACH_LOOKAHEAD_M).distance
        # At most two longer sweeps. A far wall can shorten this offer while
        # the original checked entry remains available to the publisher.
        for limit in (length, length*.5):
            if limit <= NEAR_LOOKAHEAD_M+1.e-8:
                break
            edge, reason, hit = check_current_leg(
                progress, start, desired, frame, history, now, max_distance=limit,
                clearance=clearance, retained_contact=retained_contact, sources=sources)
            if edge is not None or reason not in ('near_route_obstructed', 'retained_route_obstructed',
                                                  'near_sweep_outside_map'):
                return edge, reason, hit
    return check_current_leg(progress, start, desired, frame, history, now, clearance=clearance,
                             retained_contact=retained_contact, sources=sources)


def _same_curve_prefix(prefix, desired):
    # Both segments start at the same pose. A verified prefix of the desired
    # arc covers its own brake sweep, including for reverse and pivot motion.
    if not desired.distance:
        return (not prefix.distance and prefix.angle * desired.angle > 0.
                and abs(prefix.angle) <= abs(desired.angle) + 1.e-8)
    ratio = prefix.distance / desired.distance
    return (0. < ratio <= 1. + 1.e-8
            and math.isclose(prefix.angle, ratio * desired.angle, abs_tol=1.e-8))


def _serves_first_edge(checked, desired, clearance):
    """A small goal correction may keep the already swept, fixed curve."""
    if _same_curve_prefix(checked, desired):
        return True
    if not checked.distance or not desired.distance:
        return (not checked.distance and not desired.distance and checked.angle*desired.angle > 0.
                and abs(checked.angle) <= abs(desired.angle) + .015)
    portion = checked.distance/desired.distance
    if not 0. < portion <= 1.:
        return False
    angle = portion*desired.angle
    if angle*checked.angle < 0. and max(abs(angle), abs(checked.angle)) > .045:
        return False
    # On equal-length arcs, centreline displacement is bounded by travel
    # times the heading difference. Include the farthest body corner as well.
    error = abs(checked.angle-angle)*(abs(checked.distance)+MEASURED_BODY.radius)
    return error <= min(.04, clearance)


def _trim_for_new_station(edge, desired, previous, current, clearance):
    """Retain only the part of a checked forward curve that still serves a new station."""
    if (not desired or min(edge.distance, desired[0].distance) <= 0.
            or previous is None or current is None or previous.identity != current.identity
            or previous.mode != 'follow' or current.mode != 'follow'
            or previous.evidence_kind != 'metric' or current.evidence_kind != 'metric'
            or current.evidence_at <= previous.evidence_at):
        return None
    length = desired[0].distance
    if length < edge.distance:
        prefix = Segment(length, edge.angle * (length / edge.distance))
        if _serves_first_edge(prefix, desired[0], clearance):
            return prefix
    elif _serves_first_edge(edge, desired[0], clearance):
        return None
    # The two stations can agree near the axle while their distant ends
    # diverge. The publisher rechecks this finite prefix and the current brakes.
    prefix = bounded_local_segment(edge)
    if prefix.distance < edge.distance and _serves_first_edge(prefix, desired[0], clearance):
        return prefix
    return None


def _supports_moving_remainder(route, goal, pose):
    if _supports_remaining_route(route, goal, pose):
        return True
    # A 30 cm first leg normally ends well before either station. Compare the
    # part being driven against the new approach, even if the person walked farther.
    source = route.source_goal
    if (source is None or route.reason != 'global_first_leg' or len(route.segments) != 1
            or source.mode != 'follow' or goal.mode != 'follow' or source.identity != goal.identity
            or source.evidence_kind != 'metric' or goal.evidence_kind != 'metric'
            or goal.evidence_at <= source.evidence_at or goal.target_xy is None
            or not route.segments[0].distance):
        return False
    rest = route_remainder(route, pose)
    if not rest or not rest[1]:
        return False
    join, (arc,) = rest
    desired = _near_goal_legs(goal, join)
    return bool(desired and _serves_first_edge(arc, desired[0], route.clearance_m))


def _can_join_after_stop(previous, goal, path, motion, now):
    """A confirmed STOP can leave measured motion along a newly checked follow arc."""
    if motion.acknowledged_motion != (0., 0., 0.):
        return False
    if not motion.peak_rpm:
        return True
    source = previous.source_goal
    if (source is None or goal.mode != 'follow' or source.mode != 'follow'
            or source.identity != goal.identity or source.evidence_kind != 'metric'
            or goal.evidence_kind != 'metric' or not path.segments[0].distance):
        return False
    rest = route_remainder(path, motion.pose)
    brakes = braking_sweeps(motion, now)
    if not rest or not rest[1] or not brakes:
        return False
    # Only the measured sweep remains after a paired STOP. Its travel and
    # turn must fit the same forward or reverse arc from the current join.
    _, arc = brakes[0]
    return bool(arc.distance and _serves_first_edge(arc, rest[1][0], path.clearance_m))


def _overlaps_follow_arc(route, goal, remaining, motion, candidate, *, cover_remaining=False):
    """Compare the shared part of two translational paths at the measured axle."""
    leg = candidate.segment
    if (route.mode != 'follow' or goal.mode != 'follow' or not leg.distance
            or remaining.distance * leg.distance <= 0. or not wheels_support_direction(motion, leg)):
        return False
    clearance = min(route.clearance_m, candidate.clearance)
    error, fraction = segment_join(candidate.start, leg, motion.pose)
    if error > clearance or segment_reached(leg, fraction):
        return False
    upcoming = Segment(leg.distance*(1.-fraction), leg.angle*(1.-fraction))
    if cover_remaining and abs(upcoming.distance) + 1.e-8 < abs(remaining.distance):
        return False
    short, long = sorted((remaining, upcoming), key=lambda arc: abs(arc.distance))
    return _serves_first_edge(short, long, clearance)


def _renewable_follow_arc(route):
    """One unrestricted world-space arc whose entire remainder can be checked on a new scan."""
    return (route is not None and route.mode == 'follow' and len(route.segments) == 1
            and bool(route.segments[0].distance) and route.revision != route.restriction_revision
            and (route.reason == 'global_first_leg'
                 or (route.reason == 'follow_station' and route.source_goal is not None
                     and route.source_goal.evidence_kind == 'metric')))


def _keeps_rolling_prefix(current, remaining, until, path, goal, motion, now):
    """Keep usable travel when a compatible follow offer loses execution time."""
    if (current.mode != 'follow' or current.reason not in ('global_first_leg', 'follow_station')
            or current.revision == current.restriction_revision or path.mode != 'follow'
            or path.reason != 'follow_station' or path.valid_until >= until or not remaining.distance
            or path.clearance_m < current.clearance_m
            or (path.speed_limit_rpm is not None and
                (current.speed_limit_rpm is None or path.speed_limit_rpm < current.speed_limit_rpm))
            or motion is None or motion.acknowledged_motion is None or motion.braking_rpm_s <= 0.
            or not _supports_remaining_route(current, goal, motion.pose)):
        return False
    same_map_arcs = (current.reason == 'follow_station' and current.map_revision == path.map_revision
                     and len(current.segments) == len(path.segments) == 1)
    peak = max(motion.peak_rpm, motion.acknowledged_motion[2])
    duration = path.valid_until - now
    brake_time = BRAKE_REACTION_S + peak / motion.braking_rpm_s
    if duration <= 0. or until - now <= BRAKE_REACTION_S or (not same_map_arcs and duration >= brake_time):
        return False
    if until - path.valid_until < CONTROL_PERIOD_S:
        return False
    full = route_remainder(path, motion.pose)
    if not full or not full[1] or not wheels_support_direction(motion, remaining):
        return False
    offered = full[1][0]
    clearance = min(current.clearance_m, path.clearance_m)
    horizon = duration + brake_time
    speed = max(abs(motion.velocity), abs(motion.acknowledged_motion[0]))
    if same_map_arcs:
        # Full arcs generated from different axle poses can reach the same
        # station with slightly different lengths and curvatures. Compare the
        # course the wheels can use during the retained lease. Respect a nearer
        # endpoint beyond the follower's normal segment-completion tolerance.
        portion = offered.distance / remaining.distance
        if portion <= 0. or (portion < 1. and not segment_reached(remaining, portion)):
            return False
        travel = max(abs(bounded_local_segment(remaining).distance), speed * (until - now + brake_time))
        distance = math.copysign(min(travel, abs(remaining.distance), abs(offered.distance)), remaining.distance)
        overlap = Segment(distance, remaining.angle * distance / remaining.distance)
        return (speed * horizon < abs(remaining.distance)
                and _serves_first_edge(overlap, offered, clearance))
    yaw_rate = max(abs(motion.yaw_rate), abs(motion.acknowledged_motion[1]))
    return (_serves_first_edge(remaining, offered, clearance) and speed*horizon < abs(remaining.distance)
            and (not remaining.angle or yaw_rate*horizon < abs(remaining.angle)))


@dataclass(frozen=True)
class _NearReview:
    route: GlobalRoute
    frame: RouteMap
    progress: object
    start: Pose
    legs: tuple
    deadline: float


@dataclass(frozen=True)
class _MovingReview:
    route: GlobalRoute
    valid_until: float
    fraction: float
    contact: NearContact | None
    bounds: tuple
    sweep: SweptCellProof | None = None
    brake_window: tuple | None = None

    def clears(self, frame):
        return (clear_outside_sweeps(frame, self.bounds, 16384, self.sweep)
                and clear_outside_sweeps(frame, self.brake_window, 16384))


@dataclass(frozen=True)
class _StraightReview:
    route: GlobalRoute
    frame: RouteMap
    geometry: _Geometry
    fraction: float
    start: Pose
    segment: Segment
    bounds: tuple
    sweep: SweptCellProof
    waiting_offer: GlobalRoute | None = None

    @staticmethod
    def same_forward_goal(old, offer):
        return (forward_cruise_route(offer) and old.goal_generation == offer.goal_generation
                and old.target_session == offer.target_session and (old.session_id, old.epoch) == (offer.session_id, offer.epoch)
                and offer.restriction_revision <= old.revision and offer.clearance_m == old.clearance_m)

    @staticmethod
    def possible_extension(old, offer):
        return (_StraightReview.same_forward_goal(old, offer)
                and len(old.segments) == len(offer.segments) == 1 and offer.segments[0].distance > 0.
                and abs(old.segments[0].angle) <= 1.e-8 and abs(offer.segments[0].angle) <= 1.e-8)

    def covers_extension(self, offer, pose, stop_distance):
        old = self.route
        if not self.possible_extension(old, offer):
            return False
        before = route_leg_remainder(old, pose, 0, self.fraction)
        after = route_leg_remainder(offer, pose, 0, 0.)
        if before is None or after is None:
            return False
        p, a, _ = before
        q, b, _ = after
        # The extension is not part of the measured certificate. The complete
        # stopping envelope must still fit entirely on its old, collinear side.
        return (stop_distance < a.distance <= b.distance+1.e-7 and math.hypot(p.x-q.x,p.y-q.y) < 1.e-7
                and abs(_wrapped(p.yaw-q.yaw)) < 1.e-7)


@dataclass(frozen=True)
class _StoppedReview:
    route: GlobalRoute
    data: _Input
    frame: RouteMap
    motion: RouteProgress | None
    pose: Pose
    deadline: float
    source: str
    fence: int


@dataclass(frozen=True)
class _CheckedRemainder:
    request: _StoppedReview
    start: Pose
    legs: tuple
    blocker: NearContact | None
    geometry: _Geometry | None
    contact: NearContact | None
    raw: RouteMap | None
    near: RouteMap | None
    wheels: RouteProgress


@dataclass(frozen=True)
class _LocalCandidate:
    data: _Input
    frame: RouteMap
    start: Pose
    segment: Segment
    deadline: float
    fence: int
    motion: RouteProgress
    geometry: _Geometry | None
    clearance: float
    contact: NearContact | None
    ready_at: float | None = None

    def for_job(self, job, now):
        if (now >= self.deadline or self.fence != job.fence
                or self.data.scope != job.data.scope or self.data.generation != job.data.generation
                or not _same_destination(self.data.goal, job.data.goal, job.data.pose)):
            return None
        error, fraction = segment_join(self.start, self.segment, job.data.pose)
        if error > job.geometry.clearance or fraction >= 1.:
            return None
        left = 1. - fraction
        return Segment(self.segment.distance * left, self.segment.angle * left)


class _FirstLegTiming:
    """Non-overlapping wall times for one attempt, including repeated reviews."""
    def __init__(self):
        self.start = self.last = time.perf_counter()
        self.cpu = time.thread_time()
        self.passes = 0
        self.max_views = 0
        self.stages = {}

    def mark(self, stage):
        now = time.perf_counter()
        self.stages[stage] = self.stages.get(stage, 0.) + (now-self.last)*1000.
        self.last = now

    def fields(self):
        self.mark('finalize_ms')
        elapsed = self.last - self.start
        if elapsed < CONTROL_PERIOD_S:
            return {}
        return {'attempt_timing': dict(self.stages, wall_ms=elapsed*1000.,
                                       thread_cpu_ms=(time.thread_time()-self.cpu)*1000.,
                                       review_passes=self.passes, max_views=self.max_views)}


class UnifiedRoutePlanner:
    """Bounded map and solver mailboxes. Map restrictions outrank pending solves."""
    def __init__(self, on_route=None, *, clock=time.monotonic, trace=None, wheel_world=None):
        self._wheel_world = wheel_world
        self.clock, self.on_route, self.trace = clock, on_route, trace
        self._cv = threading.Condition()
        self._motion_exchange = threading.Lock()
        self._near_ready = threading.Event()
        self._near_waiting_wheels = None
        self._edge_waiting_wheels = None
        self._global_replan = self._motion_review = self._raw_request = self._goal_generation = 0
        self._raw_frame = None
        self._delivery_horizon = DETOUR_BUDGET_S + .05
        self._requested_route = self._request_basis = None
        self._solve_latency = deque(maxlen=24)
        self._input = self._job = self._answer = self._latest = None
        self._serial = self._revision = self._map_revision = self._fence = self._generation = 0
        self._world_serial = 0
        self._scope = self._key = None
        self._withdrawn_at = -math.inf
        self._retired = set()
        self._offered = []
        self._maps = deque()
        self._physical_epoch = self._geometry = None
        self._map_stamp = -math.inf
        self._map_started_at = -math.inf
        self._map_building = False
        self._near_map = self._local_candidate = self._motion = None
        self._awaiting_first_leg_depth = None
        self._last_goal_input = self._withdrawal = self._obstruction = None
        self._route_evidence = {}
        self._review_job = self._review_result = None
        self._near_verified = self._moving_review = None
        self.straight_cruise_enabled = False
        self._straight_review = None
        self._last_cruise_log_at = -math.inf
        self._near_received_at = None
        self._recent_near = deque()
        self._recent_raw = deque()
        self._near_contact = None
        self._seen_map = 0
        self._executing = 0
        self._completed_revision = -1
        self._stopped = False
        self._threads = []
        self.error = None

    def _trace_map(self, phase, frame, epoch, *, revision=None, **fields):
        if self.trace is not None:
            self.trace("attue_route_map", phase=phase, cap=frame.cap, epoch=epoch,
                       map_revision=revision, exposure=frame.stamp, t=self.clock(), **fields)

    def _set_near_contact(self, contact, reason, evidence=None):
        """Under _cv, replace the retained measurement and wake the route publisher."""
        previous = self._near_contact
        if contact is previous or (contact is not None and previous is not None
                                   and contact.frame is previous.frame and contact.row == previous.row
                                   and contact.column == previous.column and contact.expires_at == previous.expires_at):
            return previous
        self._near_contact = contact
        if contact is None and self._obstruction is not None and self._obstruction[1] is previous:
            self._obstruction = None
        self._global_replan += 1
        self._cv.notify_all()
        if self.trace is not None:
            now = self.clock()
            if contact is None:
                phase = "expired" if now >= previous.expires_at else "cleared"
                subject = previous
            else:
                phase = "retained" if previous is None else "replaced"
                subject = contact
            prior = previous.trace_fields() if phase == "replaced" else None
            if prior is not None:
                prior["end_reason"] = "retention_elapsed" if now >= previous.expires_at else "superseded"
            self.trace("attue_near_contact", phase=phase, t=now, epoch=self._physical_epoch,
                       reason="retention_elapsed" if phase == "expired" else reason, **subject.trace_fields(),
                       previous=prior, evidence_cap=evidence.cap if evidence is not None else None,
                       evidence_exposure=evidence.stamp if evidence is not None else None)
        return contact

    def _trace_plan(self, phase, data, geometry=None, **fields):
        if self.trace is not None:
            goal = data.goal
            self.trace("attue_route_plan", phase=phase, cap=goal.cap if goal else None,
                       session=data.scope[0], epoch=data.scope[1], input_serial=data.serial,
                       target_exposure=goal.evidence_at if goal else None,
                       map_revision=geometry.revision if geometry else None,
                       map_exposure=geometry.stamp if geometry else None,
                       t=self.clock(), **fields)

    def start(self):
        with self._cv:
            if self._threads or self._stopped:
                return
            for name, worker in (('attue-world-grid', self._raster_loop),
                                 ('attue-route-publication', self._map_loop),
                                 ('attue-remainder-review', self._stopped_review_loop),
                                 ('attue-near-candidate', self._near_loop),
                                 ('attue-global-route', self._solve_loop)):
                th = threading.Thread(name=name, target=self._run, args=(worker,), daemon=True)
                self._threads.append(th)
                th.start()

    def _run(self, worker):
        try:
            worker()
        except Exception as exc:
            with self._cv:
                self.error = exc
                if worker == self._map_loop:
                    self._fail_closed()
                self._cv.notify_all()

    def _fail_closed(self):
        try:
            if self._input is not None:
                self._publish(self._input, (), self._input.pose, 'route_model_failure',
                              self.clock(), self._map_revision, restrict=True)
        finally:
            self._stopped = True
            self._near_ready.set()
            self._cv.notify_all()

    def _bind_epoch(self, epoch):
        if self._physical_epoch is not None and epoch < self._physical_epoch:
            return False
        if epoch != self._physical_epoch:
            self._set_near_contact(None, "coordinate_epoch_changed")
            self._physical_epoch = epoch
            self._maps.clear()
            self._geometry = None
            self._map_stamp = -math.inf
            self._map_started_at = -math.inf
            self._raw_frame = self._near_map = self._local_candidate = self._obstruction = None
            self._awaiting_first_leg_depth = None
            self._route_evidence = {}
            self._near_verified = self._moving_review = None
            self._review_job = self._review_result = None
            self._recent_near.clear()
            self._recent_raw.clear()
            self._straight_review = None
            self._cv.notify_all()
        return True

    def _bind(self, scope):
        if scope in self._retired or not self._bind_epoch(scope[1]):
            return False
        if scope == self._scope:
            return True
        if self._scope is not None:
            self._retired.add(self._scope)
        self._scope = scope
        self._world_serial = 0
        self._withdrawn_at = -math.inf
        self._offered = []
        self._review_job = self._review_result = None
        self._key = self._latest = self._input = self._job = self._answer = None
        self._route_evidence = {}
        self._near_verified = self._moving_review = None
        self._local_candidate = self._last_goal_input = None
        self._awaiting_first_leg_depth = None
        self._goal_generation += 1
        self._withdrawal = self._obstruction = None
        self._generation += 1
        return True

    def submit(self, goal, route_map, *, session_id, epoch, pose, world_serial=None, paired_rgb_at=None):
        """Use the world delivery order for exact RGB-D upgrades and retain the original sensor times."""
        scope = (session_id, tuple(epoch))
        pose = _pose(pose)
        if goal is not None and goal.epoch != scope[1]:
            return
        with self._cv:
            if self._stopped or not self._bind(scope):
                return
            if world_serial is not None:
                if world_serial <= self._world_serial:
                    return
                self._world_serial = world_serial
            previous = self._input
            if goal is not None and goal.evidence_at <= self._withdrawn_at:
                goal = None
            last = self._last_goal_input
            range_upgrade = False
            if last and goal and goal.identity == last.goal.identity and goal.evidence_at < last.goal.evidence_at:
                range_upgrade = (world_serial is not None and previous is not None and previous.goal is last.goal
                                 and paired_rgb_at == last.goal.evidence_at
                                 and goal.evidence_at <= self.clock() < goal.valid_until
                                 and _same_capture_range_upgrade(last.goal, goal))
                if not range_upgrade:
                    goal = previous.goal if previous is not None else None
            if goal and (range_upgrade or last is None or last.goal.identity != goal.identity):
                self._goal_generation += 1
            key = None if goal is None else goal.identity
            if key != self._key or range_upgrade:
                self._key = key
                self._generation += 1
                self._job = self._answer = None
            if (previous is None or previous.goal!=goal or
                    math.hypot(pose.x-previous.pose.x,pose.y-previous.pose.y)>=.035 or
                    abs(_wrapped(pose.yaw-previous.pose.yaw))>=.04):
                source_rgb = paired_rgb_at if range_upgrade else None
                if (not range_upgrade and previous is not None and previous.paired_rgb_at is not None
                        and goal is not None and (goal.identity, goal.cap, goal.evidence_at, goal.evidence_kind) ==
                        (previous.goal.identity, previous.goal.cap, previous.goal.evidence_at, previous.goal.evidence_kind)):
                    source_rgb = previous.paired_rgb_at
                self._serial += 1
                self._input = _Input(scope, self._serial, goal, pose, self._generation, self._goal_generation, source_rgb)
                if goal is not None:
                    self._last_goal_input = self._input
                    for route in self._offered:
                        self._refresh_evidence(route)
                if range_upgrade:
                    self._trace_plan('same_capture_range_selected', self._input, paired_rgb_at=paired_rgb_at,
                                     world_serial=world_serial)
                if (goal is not None and (self._raw_frame is not None or self._near_map is not None) and self._latest is not None
                        and self._latest.segments and self._latest.revision > self._completed_revision
                        and self.clock() >= self.execution_deadline(self._latest)):
                    self._raw_request += 1
                self._near_ready.set()
                self._cv.notify_all()
        if route_map is not None:
            # Convenient for synchronous replay. Production supplies grids on
            # its depth thread and only goals/pose on its world-update thread.
            self.submit_map(route_map, epoch=epoch)

    def submit_map(self, route_map, *, epoch):
        """Keep at most one waiting raster so queued evidence does not age in batches.

        The front end retains the newest raw capture while this producer waits.
        Every raster already admitted here is still processed in order.
        """
        epoch = tuple(epoch)
        # Publication checks only use the raster. Keep the full depth buffer on the
        # bounded fusion job, so a retained raw contact cannot pin a camera image.
        publication_map = replace(route_map, edge_depth=None) if route_map.edge_depth is not None else route_map
        publication_map.prepare_contact_bounds()
        with self._cv:
            if self._stopped or not self._bind_epoch(epoch) or route_map.stamp<=self._map_stamp:
                self._trace_map("ignored", route_map, epoch, reason="closed_epoch_or_out_of_order")
                return False
            if not route_map.has_depth_returns:
                self._trace_map("ignored", route_map, epoch, reason="depth_source_unavailable")
                return False
            if (self.clock() < route_map.stamp+MAP_VALID_S and
                    (self._raw_frame is None or route_map.stamp > self._raw_frame.stamp)):
                # The same prepared raster can check an accepted path before history fusion finishes.
                if self._raw_frame is not None:
                    self._recent_raw.append(self._raw_frame)
                while self._recent_raw and self._recent_raw[0].stamp <= route_map.stamp - MAP_VALID_S:
                    self._recent_raw.popleft()
                self._check_cruise_observation(publication_map)
                self._check_moving_observation(publication_map)
                self._raw_frame = publication_map
                self._raw_request += 1
                self._cv.notify_all()
            if self._maps:
                self._trace_map("waiting", route_map, epoch, reason="map_queue_full")
            self._cv.wait_for(lambda: self._stopped or self._physical_epoch!=epoch or not self._maps)
            if self._stopped or self._physical_epoch!=epoch or route_map.stamp<=self._map_stamp:
                self._trace_map("ignored", route_map, epoch, reason="closed_epoch_or_out_of_order")
                return False
            queued_at = self.clock()
            if queued_at >= route_map.stamp+MAP_VALID_S:
                self._trace_map("ignored", route_map, epoch, reason="map_expired_before_queue",
                                age_ms=(queued_at-route_map.stamp)*1000.)
                return False
            self._map_stamp = route_map.stamp
            self._maps.append((route_map, queued_at))
            self._trace_map("queued", route_map, epoch, backlog=len(self._maps))
            self._cv.notify_all()
            return True

    def wait_for_map_slot(self):
        """Sample the latest prepared frame when the history worker is ready."""
        with self._cv:
            while not self._stopped:
                self._cv.wait_for(lambda: self._stopped or (not self._maps and not self._map_building))
                if self._stopped:
                    break
                remaining = self._map_started_at+HISTORY_FUSION_INTERVAL_S-self.clock()
                if remaining <= 0.:
                    return True
                self._cv.wait(remaining)
            return False

    def submit_near_map(self, frame, *, epoch):
        """Publish current evidence independently of the historical map worker."""
        frame.prepare_contact_bounds()
        with self._cv:
            if self._stopped or not self._bind_epoch(tuple(epoch)):
                return
            if self._near_map is None or frame.stamp > self._near_map.stamp:
                if not frame.has_depth_returns:
                    self._trace_map("near_local_waiting", frame, tuple(epoch), reason="depth_source_unavailable")
                    return
                if self._near_map is not None:
                    self._recent_near.append(self._near_map)
                while self._recent_near and self._recent_near[0].stamp <= frame.stamp - MAP_VALID_S:
                    self._recent_near.popleft()
                self._check_cruise_observation(frame)
                self._check_moving_observation(frame)
                self._near_map = frame
                self._near_received_at = self.clock()
                if self._can_review_stopped(self._latest, self._input, self._near_received_at):
                    self._raw_request += 1
                self._near_ready.set()
                self._cv.notify_all()

    def withdraw(self, session_id, epoch, pose, reason):
        with self._cv:
            scope = (session_id, tuple(epoch))
            if not self._bind(scope):
                return
            self._generation += 1
            self._serial += 1
            self._goal_generation += 1
            data = _Input(scope,self._serial,None,_pose(pose),self._generation,self._goal_generation)
            self._withdrawn_at = self.clock()
            self._input, self._job, self._answer, self._key = data, None, None, None
            self._last_goal_input = self._local_candidate = None
            self._awaiting_first_leg_depth = None
            self._review_job = self._review_result = None
            self._withdrawal = (data, reason)
            self._near_ready.set()
            self._cv.notify_all()
            if self._threads:
                self._cv.wait_for(lambda: self._withdrawal is None or self._stopped)

    def _publish(self, data, legs, start, reason, deadline, map_rev, *, restrict=False,
                 clearance=ROUTE_CLEARANCE_M, speed_limit=None, basis=None, remainder_of=None, environment_until=None,
                 checked_motion=_NO_MOTION_CHECK, pose_reference_at=None):
        revision = self._revision + 1
        fence = revision if restrict else self._fence
        prior, goal = self._latest, basis.source_goal if basis else data.goal
        if _unsupported_follow_turn(data.goal, start, legs):
            # A newer measured obstacle can remove the exit from a previously
            # complete bypass. Retire the blocked route; a delayed proposal
            # without its exit has no authority to replace a viable route.
            self._trace_plan('follow_turn_rejected', data, self._geometry,
                             reason='turn_has_no_checked_departure', restriction=restrict)
            if not restrict:
                return False
            legs, reason = (), 'near_route_obstructed'
        if basis is not None:
            remainder_of = basis
        goal_generation = basis.goal_generation if basis else data.goal_generation
        cap = getattr(goal, 'cap', getattr(prior, 'source_cap', 0))
        stamp = getattr(goal, 'evidence_at', getattr(prior, 'source_stamp', 0.))
        # Reissuing a suffix cannot promote its original spatial observations
        # to the current wheel frame. A new route uses its actual goal and scan.
        references = [stamp, getattr(goal, 'seen_at', stamp)]
        if pose_reference_at is not None:
            references.append(pose_reference_at)
        if remainder_of is not None:
            anchor = remainder_of.pose_reference_at
            references.append(remainder_of.source_stamp if anchor is None else anchor)
        identity = getattr(goal, 'identity', None)
        target_session = identity[0] if isinstance(identity,tuple) else getattr(prior,'target_session',0)
        route = GlobalRoute(*data.scope,revision,map_rev,start,legs,deadline,
                            getattr(goal,'mode','hold'),reason,fence,cap,stamp,target_session,
                            clearance,speed_limit, source_goal=goal, goal_generation=goal_generation,
                            pose_reference_at=min(references))
        observed = self._motion
        if (checked_motion is not _NO_MOTION_CHECK
                and not _same_motion(checked_motion, self._publication_motion(data, self.clock()))):
            return False
        # Order the last wheel update and route exchange. The control thread
        # shares only these reference assignments, never the publication lock.
        with self._motion_exchange:
            if checked_motion is not _NO_MOTION_CHECK and self._motion is not observed:
                return False
            if legs and remainder_of is not None and remainder_of.revision <= self._completed_revision:
                return False
            self._revision, self._fence, self._latest = revision, fence, route
        self._offered = [r for r in self._offered if
                         r.revision >= max(self._executing,self._fence) and
                         self.moving_deadline(r) > self.clock()]
        self._route_evidence = {r.revision: self._route_evidence[r.revision] for r in self._offered
                                if r.revision in self._route_evidence}
        if legs:
            self._offered.append(self._latest)
            if self._raw_frame is not None and self._raw_frame.stamp > (self._geometry.stamp if self._geometry else -math.inf):
                self._raw_request += 1
                self._cv.notify_all()
            if environment_until is None:
                environment_until = (self._geometry.stamp + MAP_VALID_S if self._geometry is not None
                                     and self._geometry.revision == map_rev and self._geometry.observed else deadline)
            self._route_evidence[self._revision] = (environment_until, deadline)
        # A callback is an optional nonblocking notification; polling is sufficient.
        if self.on_route is not None:
            self.on_route(self._latest)
        return True

    def latest(self):
        # The sole writer atomically exchanges a frozen route reference.
        return self._latest

    def execution_deadline(self, route):
        """Lock-free motor-side read of the evidence accepted for this exact route."""
        if (route is None or self._stopped or self._withdrawal is not None or self._obstruction is not None
                or self.error is not None
                or route.revision <= self._completed_revision or route.revision < self._fence
                or (route.session_id, route.epoch) != self._scope
                or route.epoch != self._physical_epoch):
            return -math.inf
        return self._route_evidence.get(route.revision, (0., route.valid_until))[1]

    def moving_deadline(self, route):
        """An accepted route can finish its checked remainder while the next plan is pending."""
        admitted = self.execution_deadline(route)
        review = self._moving_review
        if admitted == -math.inf or review is None or review.route is not route:
            return admitted
        motion, data = self._motion, self._input
        if (review.valid_until <= admitted or motion is None or motion.route is not route
                or motion.fraction + 1.e-5 < review.fraction
                or self._executing != route.revision or not motion.acknowledged_motion
                or not motion.acknowledged_motion[2] or self._near_contact is not review.contact
                or data is None or data.goal is None or data.goal_generation != route.goal_generation
                or not _supports_moving_remainder(route, data.goal, motion.pose)):
            return admitted
        return max(admitted, min(review.valid_until, data.goal.valid_until))

    def _record_moving_review(self, review):
        # A delayed review from an older capture cannot shorten a later one.
        prior = self._moving_review
        if (prior is None or prior.route is not review.route or prior.contact is not review.contact
                or review.valid_until > prior.valid_until
                or (review.valid_until == prior.valid_until and review.sweep is not None)):
            self._moving_review = review

    def _check_moving_observation(self, frame):
        review = self._moving_review
        if review is not None and (self.clock() >= review.valid_until or not review.clears(frame)):
            self._moving_review = None

    def forward_follow_pace(self, route, now, pose):
        """Use only the current, measured metric owner on a forward route."""
        data = self._input
        if (data is None or data.goal is None or data.goal_generation != route.goal_generation
                or not forward_cruise_route(route)):
            return None
        goal = data.goal
        age = now-goal.evidence_at
        if (goal.evidence_kind != 'metric' or goal.course_velocity is None or goal.target_xy is None
                or goal.mode != 'follow' or not 0. <= age < FOLLOW_COURSE_MAX_AGE_S):
            return None
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        x, y = goal.camera_xy
        camera_x, camera_y = pose.x+x*c-y*s, pose.y+x*s+y*c
        vx, vy = goal.course_velocity
        # Compensate delivery delay for the speed request only. Corridor checks
        # and the measured person point retain their real capture geometry.
        distance = math.hypot(goal.target_xy[0]+age*vx-camera_x, goal.target_xy[1]+age*vy-camera_y)
        forward = vx*c + vy*s
        return max(0., forward + .8*(distance-goal.follow_distance_m))

    def straight_cruise_deadline(self, route, now, pose, acknowledged, stop_distance):
        """Read the forward corridor review without querying grid cells on the wheel writer."""
        review, motion, data = self._straight_review, self._motion, self._input
        latest = self._latest
        if (review is None or acknowledged is None or latest is None or not latest.segments
                or self._near_contact is not None or self._executing != acknowledged.revision
                or motion is None or motion.route is not acknowledged or not 0. <= now-motion.feedback_at <= .15
                or not motion.acknowledged_motion or motion.acknowledged_motion[0] <= 0.
                or data is None or data.goal is None or data.goal.mode != 'follow'
                or data.goal.evidence_kind != 'metric' or data.goal_generation != route.goal_generation
                or not _supports_remaining_route(route, data.goal, motion.pose)):
            return -math.inf
        remaining = route_leg_remainder(review.route, pose, 0, review.fraction)
        if remaining is None or remaining[1].distance <= stop_distance:
            return -math.inf
        if route.source_goal.course_velocity is not None and self.forward_follow_pace(route, now, pose) is None:
            return -math.inf
        until = min(self.execution_deadline(route), self.execution_deadline(review.route), data.goal.valid_until,
                    review.frame.stamp+NEAR_DEPTH_MAX_AGE_S, review.geometry.stamp+MAP_VALID_S)
        if route is acknowledged is review.route and latest is review.waiting_offer:
            # A known offer can wait while we follow the checked curve. Its
            # geometry cannot inherit the grant and another offer reopens the check.
            return min(until, latest.valid_until)
        if route is not review.route or latest is not review.route or acknowledged is not review.route:
            for candidate in (acknowledged, route, latest):
                if candidate is not review.route and not review.covers_extension(candidate, pose, stop_distance):
                    return -math.inf
            until = min(until, review.route.valid_until, latest.valid_until)
        return until

    def _check_cruise_observation(self, frame):
        review = self._straight_review
        if (review is not None and (self.clock() >= review.frame.stamp+NEAR_DEPTH_MAX_AGE_S
                                    or not clear_outside_sweeps(frame, review.bounds, 16384, review.sweep))):
            self._straight_review = None

    def _review_straight_cruise(self, route, frame, raw, geometry, motion, goal, now, views=()):
        return self._assess_straight_cruise(route, frame, raw, geometry, motion, goal, now, views)[0]

    def _assess_straight_cruise(self, route, frame, raw, geometry, motion, goal, now, views, *, cancelled=None):
        """Use the existing sweeps once and keep the limiting observation for the field log."""
        if not forward_cruise_route(route) or motion.segment != 0:
            return None, 'route_geometry_or_speed_limit'
        if geometry is None or now >= geometry.stamp+MAP_VALID_S:
            return None, 'history_unavailable'
        if goal is None or goal.mode != 'follow' or goal.evidence_kind != 'metric' or now >= goal.valid_until:
            return None, 'metric_goal_unavailable'
        if (not 0. <= now-motion.feedback_at <= .15 or not motion.acknowledged_motion
                or motion.acknowledged_motion[0] <= 0.):
            return None, 'wheel_feedback_or_forward_ack'
        if not _supports_remaining_route(route, goal, motion.pose):
            return None, 'route_no_longer_matches_goal'
        remainder = route_leg_remainder(route, motion.pose, 0, motion.fraction)
        if not remainder:
            return None, 'axle_outside_route'
        start, arc, fraction = remainder
        sweeps = [(start, arc)]
        if not geometry.safe(start, arc):
            return None, 'history_sweep_blocked'
        if not raw_supports_rolling_sweeps(frame, sweeps, route.clearance_m, cancelled=cancelled):
            if cancelled is not None and cancelled():
                return None, 'cruise_inputs_superseded'
            return None, 'depth_corridor_unproved'
        if (raw is not None and raw.stamp > frame.stamp
                and not raw_supports_rolling_sweeps(raw, sweeps, route.clearance_m)):
            return None, 'newer_raster_sweep_unproved'
        bounds = sweep_world_bounds(sweeps, route.clearance_m)
        sweep = SweptCellProof(sweeps, route.clearance_m)
        # In particular, a recent near-only hit in a present depth hole may
        # not have reached fused history yet. Its original lifetime still applies.
        if any(view is not frame and now < expires and not clear_outside_sweeps(view, bounds, 16384, sweep)
               for view, expires in views):
            return None, 'retained_obstacle'
        return _StraightReview(route, frame, geometry, fraction, start, arc, bounds, sweep), 'reviewed'

    def feedback_resume_deadline(self, route, pose, now):
        """Read the current goal and path authority without waiting for the map worker."""
        data = self._input
        latest = self._latest
        if (data is None or data.goal is None or latest is None or not latest.segments
                or latest.revision < route.revision or route.goal_generation != data.goal_generation
                or not _supports_remaining_route(route, data.goal, pose)):
            return -math.inf
        current = self._input
        if current is None or current.goal is not data.goal or current.scope != data.scope:
            return -math.inf
        return min(data.goal.valid_until, self.execution_deadline(route))

    def _refresh_evidence(self, route, *, environment_until=None, checked_motion=None, held_route=None):
        prior = self._route_evidence.get(route.revision)
        data = self._last_goal_input
        if (prior is None or self.clock() >= prior[1] or route.revision < self._fence
                or route.revision <= self._completed_revision
                or data is None or route.goal_generation != data.goal_generation
                or (route.session_id, route.epoch) != data.scope or self._physical_epoch != route.epoch
                or route.source_goal is None or route.reason in ('near_route_continuation', 'near_local_route')):
            return
        depth_deadline = prior[0] if environment_until is None else max(prior[0], environment_until)
        deadline = prior[1]
        pose = data.pose if checked_motion is None else checked_motion.pose
        if _supports_remaining_route(route, data.goal, pose):
            deadline = max(deadline, min(depth_deadline, data.goal.valid_until))
        if checked_motion is None:
            self._route_evidence[route.revision] = (depth_deadline, deadline)
        else:
            with self._motion_exchange:
                at = self.clock()
                motion = self._publication_motion(data, at, held_route)
                if (at >= prior[1] or route.revision <= self._completed_revision
                        or motion is None or motion.route is not route or not _same_motion(checked_motion, motion)):
                    return
                # A fresh measurement and a moving ACK on this exact arc need
                # no new wheel write to extend its evidence. Keep the full
                # reaction and stop time of the faster measured/commanded wheel.
                rolling = (held_route is None and motion.peak_rpm > 0. and motion.acknowledged_motion is not None
                           and motion.acknowledged_motion[2] > 0.)
                if deadline-at > continuation_reserve(motion, reserve_write=not rolling):
                    self._route_evidence[route.revision] = (depth_deadline, deadline)

    def executing(self, revision):
        """Only acknowledged paired motion can retire earlier alternative paths."""
        if revision is not None:
            self._executing = max(self._executing, revision)

    def _can_review_stopped(self, route, data, now):
        motion = self._motion
        return (route is not None and bool(route.segments) and data is not None and data.goal is not None
                and self._withdrawal is None and self._obstruction is None
                and route.revision > self._completed_revision
                and route.revision != route.restriction_revision and route.revision >= self._fence
                and route.goal_generation == data.goal_generation and now < data.goal.valid_until
                and now >= self.execution_deadline(route) and motion is not None and motion.scope == data.scope
                and 0. <= now-motion.feedback_at <= .15 and motion.peak_rpm == 0.
                and motion.acknowledged_motion == (0., 0., 0.)
                and _supports_remaining_route(route, data.goal, motion.pose))

    def _publication_views(self, now):
        # A fused raster may have holes where a near-only capture saw a wall.
        # Keep those positives until a newer observation actually clears them.
        windows = {}
        for frames, lifetime in (((*self._recent_near, self._near_map), PERSON_CONTACT_S),
                                 ((*self._recent_raw, self._raw_frame), MAP_VALID_S)):
            for frame in frames:
                if frame is not None and 0. <= now-frame.stamp < MAP_VALID_S:
                    windows[id(frame)] = (frame, frame.stamp+lifetime)
        return tuple(windows.values())

    def _publication_motion(self, data, now, held_route=None):
        motion = self._motion
        if motion is not None:
            active = motion.route
            scope = motion.scope or ((active.session_id, active.epoch) if active else None)
            if scope == data.scope:
                age = now - motion.feedback_at
                if 0. <= age <= .15:
                    return motion
                # Only extend evidence on the same physically acknowledged edge.
                # A new route or wheel pair must still have current measurements.
                if (held_route is not None and active is held_route and .15 < age < LATE_FEEDBACK_HOLD_S
                        and motion.acknowledged_motion is not None and motion.acknowledged_motion[2] > 0.
                        and motion.execution_budget is not None
                        and motion.execution_budget.seconds_to_brake > LATE_FEEDBACK_HOLD_S
                        and wheels_support_direction(motion, held_route.segments[0])):
                    return motion
        return None

    def _route_within_wheel_margin(self, route, pose):
        if self._wheel_world is None:
            return True
        reference = route.pose_reference_at if route.pose_reference_at is not None else route.source_stamp
        error = self._wheel_world.gap_pose_error(route.epoch, reference)
        if not error:
            return True
        return error < route.clearance_m and self._joinable(route.start, route.segments, pose,
                                                          route.clearance_m-error)

    def _edge_checked_since_gap(self, route):
        return (route.reason == 'global_first_leg' and route.pose_reference_at is not None
                and self._wheel_world is not None and self._wheel_world.epoch == route.epoch
                and not self._wheel_world.recent_wheel_bridges(route.epoch, route.pose_reference_at))

    def _post_gap_edge(self, epoch, frame, now, motion, rest, clearance):
        """Verify the bounded edge and measured/acknowledged braking in one post-gap exposure."""
        if (self._wheel_world is None or motion is None or motion.acknowledged_motion is None
                or not 0. <= now-motion.feedback_at <= .15 or frame is None
                or not 0. <= now-frame.stamp < NEAR_DEPTH_MAX_AGE_S or not rest or len(rest[1]) != 1):
            return False
        leg, = rest[1]
        if abs(leg.distance) > .30+1.e-8 or abs(leg.angle) > .25+1.e-8:
            return False
        gaps = self._wheel_world.recent_wheel_bridges(epoch, now-STATIC_CONTACT_S)
        if not gaps or min(frame.stamp, motion.feedback_at) < gaps[-1].end_s:
            return False
        return raw_supports_rolling_sweeps(frame, route_sweeps(rest, braking_sweeps(motion, now)), clearance)

    def _gap_conflicts(self, epoch, pose, bounds, geometry, views, contact, now):
        """Allow a fresh local edge before fusion catches up if older hits are disjoint."""
        world = self._wheel_world
        if world is None or bounds is None or not world.recent_wheel_bridges(epoch, now-STATIC_CONTACT_S):
            return False
        xmin, ymin, xmax, ymax = bounds
        radius = math.hypot(max(abs(xmin-pose.x), abs(xmax-pose.x)),
                            max(abs(ymin-pose.y), abs(ymax-pose.y)))
        def margin(stamp):
            shift, angle = world.gap_map_error(epoch, stamp)
            return shift + 2.*(radius+shift)*math.sin(min(angle, math.pi)*.5)

        if geometry is not None:
            pad = margin(geometry.stamp)
            if not math.isfinite(pad):
                return True
            if pad and not geometry.grid.box_clear((xmin+xmax)*.5-geometry.origin[0],
                                                   (ymin+ymax)*.5-geometry.origin[1], 0.,
                                                   (xmax-xmin)*.5+pad, (ymax-ymin)*.5+pad):
                return True
        for view, until in views:
            if until <= now:
                continue
            pad = margin(view.stamp)
            if not math.isfinite(pad):
                return True
            if pad and not clear_outside_sweeps(view, (xmin-pad, ymin-pad, xmax+pad, ymax+pad), 16384):
                return True
        if contact is not None and now < contact.expires_at:
            pad = margin(contact.frame.stamp)
            if pad:
                x, y = contact.world_center
                pad += contact.frame.resolution * .71
                return xmin-pad <= x <= xmax+pad and ymin-pad <= y <= ymax+pad
        return False

    @contextmanager
    def _checked_publication(self, path, data, fence, checked_geometry, *, candidate=None, rolling_raw=None,
                             checked_windows=(), initial_contact=None, offer_first_leg=None, renewing=None,
                             held_route=None, recheck_first_edge=False, timing=None):
        """Yield under the commit lock after sweeping immutable evidence outside it.

        After a clear pass, only new exposures need a route sweep. Changed
        braking or join geometry is checked again. The pass limit gives
        withdrawals and new jobs a turn even when inputs change continuously.
        """
        checked_motion = None
        previous_sweep_pose = None
        for attempt in range(MAX_PUBLICATION_PASSES):
            # Only the global publisher checks this mailbox. A full-route
            # retry can yield to a usable first edge between sweep passes.
            # Give a direct arc on fresh raw depth its first pass without
            # interruption. A rejected first edge leaves the full answer available.
            if offer_first_leg is not None and (rolling_raw is None or attempt > 0) and offer_first_leg():
                with self._cv:
                    yield 'first_leg_published_first', None, None
                return
            if timing is not None:
                timing.mark('prepare_ms')
            with self._cv:
                if timing is not None:
                    timing.mark('exchange_lock_wait_ms')
                now = self.clock()
                if (self._stopped or self.error is not None or self._withdrawal or self._obstruction
                        or self._scope != data.scope or self._physical_epoch != data.scope[1]
                        or self._generation != data.generation or self._fence != fence):
                    yield 'authority_changed', None, None
                    return
                if now >= path.valid_until:
                    yield 'publication_evidence_expired', None, None
                    return
                geometry, contact = self._geometry, self._near_contact
                near, raw = self._near_map, self._raw_frame
                motion = self._publication_motion(data, now, held_route)
                pose = motion.pose if motion is not None else self._input.pose
                views = self._publication_views(now)
            if timing is not None:
                timing.mark('snapshot_ms')
                timing.passes += 1
                timing.max_views = max(timing.max_views, len(views))
            if contact is not initial_contact:
                self._trace_plan("deferred", data, geometry, reason="newer_contact_during_check")
                initial_contact = contact
            # At a confirmed standstill there is no braking arc. Review the
            # entire fixed first edge so a new pose can join anywhere on it.
            # Once the wheels move, their own remainder and braking sweeps apply.
            fixed_first_leg = candidate is not None and _confirmed_still(motion)
            # A solved turn and its translating exit are one fixed path.
            # At rest, check the full pivot from its planned origin: the next
            # measured pose may then join its already swept prefix just as a
            # local edge can. A moving axle still needs its own braking sweep.
            stopped_detour = (candidate is None and rolling_raw is None and held_route is None
                              and path.reason in ('follow_station', 'obstacle_detour')
                              and len(path.segments) >= 2 and not path.segments[0].distance
                              and path.segments[1].distance > 0. and _confirmed_still(motion)
                              and checked_leg_join(motion, motion, path.start, path.segments[0],
                                                   path.clearance_m) is not None)
            sweep_pose = path.start if fixed_first_leg or stopped_detour else pose
            rest = route_remainder(path, sweep_pose) if path.segments else None
            measured = replace(geometry, clearance=path.clearance_m) if geometry else None
            review_frame = candidate.frame if candidate is not None else None
            if (renewing is not None and motion is not None and motion.route is renewing
                    and self._edge_checked_since_gap(renewing)):
                review_frame = rolling_raw
            gap_review = (held_route is None
                          and self._post_gap_edge(data.scope[1], review_frame, now, motion, rest, path.clearance_m))
            if gap_review and measured is not None:
                measured = measured.measured_history()
            reason = None
            brakes = braking_sweeps(motion, now, coast_s=LATE_FEEDBACK_HOLD_S if held_route is not None else 0.)
            # The near/history workers clear the retained witness on a new observation.
            # A new solve against the same inputs must not undo a braking restriction
            # by reusing a free raster already present when that restriction was set.
            retained_contact = contact
            if path.segments and (not rest or not rest[1]):
                reason = 'route_join_unavailable'
            elif (path.reason == "following_distance" and measured is not None and geometry is not checked_geometry
                  and not measured.safe(path.start, Segment(0., 0.))):
                reason = 'history_obstructs_remainder'
            elif candidate is not None:
                join = (checked_leg_join(candidate.motion, motion, candidate.start, candidate.segment,
                                         path.clearance_m) if motion and motion.acknowledged_motion is not None else None)
                if join is None:
                    reason = 'wheel_join_changed'
                elif recheck_first_edge or (rolling_raw is candidate.frame and rest[1][0].distance > NEAR_LOOKAHEAD_M+1.e-8):
                    # Recheck the actual remainder and physical brake distance
                    # on the raster that authorizes this edge.
                    remainder = rest[1][0]
                    if remainder.distance > NEAR_LOOKAHEAD_M+1.e-8 and (
                            candidate.frame.source_depth_valid is not True or measured is None or measured.measured_grid is not None):
                        reason = 'near_extension_unobserved'
                    else:
                        checked, reason, _ = check_current_leg(
                            motion, rest[0], remainder, candidate.frame, measured, now,
                            clearance=path.clearance_m, max_distance=max(NEAR_LOOKAHEAD_M, remainder.distance))
                        reason = None if checked == remainder else reason
                elif motion is not candidate.motion and not braking_within_leg(motion, candidate.segment, join):
                    allowed, reason, _ = recheck_join_braking(
                        motion, rest[0], rest[1][0], candidate.frame, measured, now, clearance=path.clearance_m,
                        retained_contact=retained_contact, sources=tuple(view for view, _ in views),
                        max_distance=max(NEAR_LOOKAHEAD_M, candidate.segment.distance))
                    if allowed:
                        reason = None
            changed_join = previous_sweep_pose is not None and sweep_pose != previous_sweep_pose
            check_history = (geometry is not checked_geometry or changed_join or gap_review
                             or (candidate is not None and measured is not None and measured.measured_grid is not None))
            if reason is None and rest and measured and (
                    (check_history and not _path_clear(measured, *rest))
                    or any(not measured.safe(at, arc) for at, arc in brakes)):
                reason = 'history_obstructs_remainder'
            if reason is None and rest and retained_contact is not None and now < retained_contact.expires_at:
                if (retained_contact.blocks(*rest, path.clearance_m)
                        or any(retained_contact.blocks(at, (arc,), path.clearance_m) for at, arc in brakes)):
                    reason = 'near_obstacle_retained'
            sweeps = route_sweeps(rest, brakes) if reason is None else ()
            bounds = sweep_world_bounds(sweeps, path.clearance_m)
            if timing is not None:
                timing.mark('join_and_history_ms')
            if reason is None and rest:
                # Solver checks cover the entire original route. A different
                # join on a later pass can expose previously skipped sections.
                known = {(id(view), until) for view, until in checked_windows} if not changed_join else set()
                checked_views = () if gap_review else tuple(
                    view for view, until in views if (id(view), until) in known
                    or (candidate is not None and view is candidate.frame))
                hit = pending_route_contact(path, sweep_pose, motion, views, now, checked=checked_views,
                                            checked_brakes=bool(attempt and motion is checked_motion), brakes=brakes,
                                            prepared_sweeps=(sweeps, bounds))
                if hit is not None:
                    reason = 'new_depth_blocks_candidate'
            if timing is not None:
                timing.mark('near_views_ms')
            if (rolling_raw is not None and reason is None and not (gap_review and rolling_raw is review_frame)
                    and not raw_supports_rolling_sweeps(
                        rolling_raw, sweeps, path.clearance_m)):
                reason = 'full_depth_does_not_support_rolling_edge'
            if reason is None and not gap_review and self._gap_conflicts(data.scope[1], pose, bounds, geometry, views, contact, now):
                reason = 'older_obstacle_within_wheel_gap_margin'
            # Camera updates routinely land during a bypass sweep. Check their
            # occupied cells against its real shape on the first pass too.
            proof = (SweptCellProof(sweeps, path.clearance_m)
                     if reason is None and sweeps and (attempt or stopped_detour) else None)
            reviewed_windows = {(id(view), until) for view, until in views}
            brake_window = None
            if (held_route is None and reason is None and candidate is None and rolling_raw is not None and len(path.segments) == 1
                    and measured is not None and motion is not None and motion.acknowledged_motion is not None
                    and motion.braking_rpm_s > 0. and not _same_motion(motion, self._motion)
                    and (contact is None or contact.expires_at <= now)):
                brake_window = clear_braking_window(motion, now, path.clearance_m, measured, rolling_raw, views)
            if timing is not None:
                timing.mark('remaining_geometry_ms')
            with self._cv:
                if timing is not None:
                    timing.mark('exchange_lock_wait_ms')
                latest = self._input
                if (self._stopped or self.error is not None or self._withdrawal or self._obstruction
                        or latest is None or latest.scope != data.scope or self._physical_epoch != data.scope[1]
                        or latest.generation != data.generation or self._fence != fence):
                    yield 'authority_changed', geometry, motion
                    return
                same_views = self._near_map is near and self._raw_frame is raw
                delta = ()
                if not same_views and reason is None:
                    # Close the last-frame race even under a continuous camera stream.
                    # Inspect at most four small raster patches under the ingress
                    # lock. Ambiguous patches get the normal exact off-lock sweep.
                    delta = [view for view, until in self._publication_views(self.clock())
                             if (id(view), until) not in reviewed_windows]
                    same_views = len(delta) <= MAX_NEW_VIEWS_PER_COMMIT and all(
                        clear_outside_sweeps(view, bounds, 16384, proof) for view in delta)
                    if same_views and delta and self._wheel_world is not None:
                        same_views = not self._wheel_world.recent_wheel_bridges(
                            data.scope[1], min(view.stamp for view in delta))
                fresh = self._publication_motion(data, self.clock(), held_route)
                # Timestamp-only wheel updates certify the same fixed sweeps.
                same_motion = _same_motion(motion, fresh)
                if (not same_motion and (fixed_first_leg or stopped_detour) and reason is None
                        and _confirmed_still(fresh) and fresh.feedback_at >= motion.feedback_at):
                    baseline = candidate.motion if fixed_first_leg else motion
                    same_motion = checked_leg_join(baseline, fresh, path.start, path.segments[0],
                                                   path.clearance_m) is not None
                if (not same_motion and brake_window is not None and same_views and self._geometry is geometry
                        and self._near_contact is contact
                        and joins_checked_suffix(path, motion, fresh, self.clock(), brake_window)
                        and all(clear_outside_sweeps(view, brake_window, 16384) for view in delta)):
                    # The rest stays on the very same swept arc. Both new
                    # stopping sweeps fit the independently checked free box.
                    same_motion = True
                    self._trace_plan('direct_rolling_join_checked', data, geometry,
                                     source_cap=rolling_raw.cap, review_pass=attempt + 1)
                if timing is not None:
                    timing.mark('recheck_inputs_ms')
                if (self._geometry is geometry and self._near_contact is contact
                        and same_views and same_motion
                        and (fresh is not None or latest.pose == pose)):
                    if gap_review and (self.clock()-review_frame.stamp >= NEAR_DEPTH_MAX_AGE_S
                                       or self._wheel_world.epoch != data.scope[1]
                                       or self._wheel_world.recent_wheel_bridges(data.scope[1], review_frame.stamp)):
                        reason = 'wheel_gap_review_changed'
                    yield reason, geometry, fresh
                    return
                if candidate is not None and attempt + 1 == MAX_PUBLICATION_PASSES:
                    self._trace_plan("first_leg_review_exhausted", data, geometry,
                                     source_cap=candidate.frame.cap, passes=attempt + 1,
                                     history_changed=self._geometry is not geometry,
                                     retained_contact_changed=self._near_contact is not contact,
                                     unverified_new_depth=not same_views,
                                     wheel_update_requires_review=not same_motion,
                                     pose_changed_without_wheels=fresh is None and latest.pose != pose)
                if reason is None:
                    checked_geometry, checked_motion = geometry, motion
                    checked_windows = views
                else:
                    checked_windows = ()
                previous_sweep_pose = sweep_pose
        with self._cv:
            yield 'publication_inputs_busy', self._geometry, self._motion

    def _renewal_due(self, budget, deadline, now):
        # The delivery estimate includes the next control tick. The bus may
        # still need a feedback read and a complete wheel pair.
        return min(budget.seconds_to_brake, deadline-now) <= self._delivery_horizon + budget.serial_handoff_s

    def set_motion(self, progress, *, replan=False, completed=None):
        """Motor owner only exchanges samples and signals a worker, without the map lock."""
        with self._motion_exchange:
            prior, self._motion = self._motion, progress
            waiting = self._near_waiting_wheels
            retry_near = False
            if waiting is not None:
                now = self.clock()
                retry_near = waiting.ready(progress, now)
                if retry_near or now >= waiting.deadline:
                    self._near_waiting_wheels = None
            current = self._latest
            if (completed is not None and current is not None and progress is not None
                    and progress.scope == (completed.session_id, completed.epoch) == self._scope
                    and completed.epoch == self._physical_epoch and completed.segments
                    and 0. <= self.clock()-progress.feedback_at <= .15
                    and progress.acknowledged_motion == (0., 0., 0.)
                    and self._completed_revision < completed.revision
                    and (completed is current or completed.revision < current.revision)):
                self._completed_revision = completed.revision
                replan = replan or current is completed
        budget = getattr(progress, "execution_budget", None)
        route = progress.route if progress else None
        data = self._input
        basis = (data.serial, self._map_revision) if data is not None else None
        if (budget is not None and route is not None and route.revision != self._requested_route
                and self._request_basis != basis):
            if self._renewal_due(budget, self.execution_deadline(route), self.clock()):
                self._requested_route, self._request_basis = route.revision, basis
                replan = True
        if replan:
            self._global_replan += 1
        stopped = bool(progress and progress.peak_rpm == 0. and progress.acknowledged_motion == (0., 0., 0.)
                       and (prior is None or prior.peak_rpm != 0. or prior.acknowledged_motion != (0., 0., 0.)
                            or progress.feedback_at - prior.feedback_at > .15))
        changed = progress is not None and (prior is None or prior.scope != progress.scope
                                            or prior.route is not progress.route)
        if stopped or changed:
            self._motion_review += 1
        edge_wait = self._edge_waiting_wheels
        if replan or stopped or changed or (edge_wait is not None and edge_wait.ready(progress, self.clock())):
            # Never let a busy map lock or the optional candidate checker block the motor.
            # The publication worker also inspects these counters once per control period.
            if self._cv.acquire(blocking=False):
                try:
                    self._cv.notify_all()
                finally:
                    self._cv.release()
        if replan or stopped or changed or retry_near:
            self._near_ready.set()

    def _commit_near_moving_review(self, data, frame, progress, verified, geometry, contact, fence, views, now):
        route = verified.original
        if (len(route.segments) != 1 or verified.index != 0
                or verified.segment != Segment(route.segments[0].distance*(1.-verified.fraction),
                                               route.segments[0].angle*(1.-verified.fraction))):
            return
        deadline = frame.stamp+NEAR_DEPTH_MAX_AGE_S
        if min(deadline, data.goal.valid_until) <= self.moving_deadline(route):
            return
        brakes = braking_sweeps(progress, now)
        sweeps = route_sweeps((verified.start, (verified.segment,)), brakes)
        bounds = sweep_world_bounds(sweeps, route.clearance_m)
        # Give a newer wheel sample a small, independently clear box in which
        # to change its braking sweeps. The checked route itself stays fixed.
        brake_window = (clear_braking_window(progress, now, route.clearance_m, geometry, frame, views)
                        if geometry is not None and brakes else None)
        review = _MovingReview(route, deadline, verified.fraction, contact, bounds,
                               SweptCellProof(sweeps, route.clearance_m))
        # Keep recent positives in their original exposure. Fast disjoint
        # checks avoid the full temporal test when no retained hit can overlap.
        if (any(view is not frame and not review.clears(view) for view, _ in views)
                and pending_route_contact(route, verified.start, progress, views, now, checked=(frame,),
                                          checked_brakes=True, prepared_sweeps=(sweeps, bounds)) is not None):
            return
        checked = {id(view) for view, _ in views}
        with self._cv:
            now = self.clock()
            latest, motion = self._input, self._motion
            moving_until = self.moving_deadline(route)
            if (self._scope != data.scope or self._physical_epoch != data.scope[1]
                    or self._fence != fence or self._near_contact is not contact or self._geometry is not geometry
                    or latest is None or latest.goal is None or latest.generation != data.generation
                    or latest.goal_generation != route.goal_generation or self._executing != route.revision
                    or motion is None or motion.route is not route or motion.acknowledged_motion is None
                    or not motion.acknowledged_motion[2] or not 0. <= now-motion.feedback_at <= .15
                    or not now < moving_until < min(deadline, latest.goal.valid_until)
                    or not _supports_moving_remainder(route, latest.goal, motion.pose)):
                return
            # A capture that finished during this sweep contributes only an
            # obstruction check. Its later timestamp cannot renew this proof.
            delta = [view for view, _ in self._publication_views(now) if id(view) not in checked]
            earliest = min((view.stamp for view in delta), default=frame.stamp)
            if (len(delta) > MAX_NEW_VIEWS_PER_COMMIT or not all(review.clears(view) for view in delta)
                    or (self._wheel_world is not None and self._wheel_world.recent_wheel_bridges(
                        route.epoch, min(frame.stamp, earliest)))):
                return
            if not _same_motion(progress, motion):
                join = checked_leg_join(progress, motion, verified.start, verified.segment, route.clearance_m)
                if join is None or not wheels_support_direction(motion, verified.segment):
                    return
                if not braking_within_leg(motion, verified.segment, join):
                    if (brake_window is None or not joins_checked_suffix(route, progress, motion, now, brake_window)
                            or not all(clear_outside_sweeps(view, brake_window, 16384) for view in delta)):
                        return
                    review = replace(review, brake_window=brake_window)
            with self._motion_exchange:
                if self._motion is not motion:
                    return
                self._record_moving_review(review)
            self._trace_map("moving_route_review", frame, data.scope[1], revision=self._map_revision,
                            reason="renewed", route_revision=route.revision, deadline=deadline,
                            newer_views=len(delta), wheel_sample_at=motion.feedback_at)

    def _near_loop(self):
        while True:
            self._near_ready.wait()
            self._near_ready.clear()
            with self._cv:
                if self._stopped:
                    return
                data, frame, progress = self._input, self._near_map, self._motion
                if frame is None or data is None or progress is None:
                    continue
                active = progress.route
                scope = progress.scope or ((active.session_id, active.epoch) if active else None)
                now = self.clock()
                if scope != data.scope or data.scope[1] != self._physical_epoch:
                    continue
                if not 0 <= now-frame.stamp < NEAR_DEPTH_MAX_AGE_S:
                    self._trace_map("near_local_waiting", frame, scope[1], reason="near_depth_expired")
                    continue
                geometry, contact = self._geometry, self._near_contact
                goal, fence = data.goal, self._fence
                raw = self._raw_frame
                sources = tuple(self._recent_near)
                if raw is not None and raw.stamp < frame.stamp:
                    sources += (raw,)
                moving_until = self.moving_deadline(active)
                review_moving = (_renewable_follow_arc(active) and goal is not None
                                 and self._executing == active.revision
                                 and progress.acknowledged_motion is not None and progress.acknowledged_motion[2] > 0.
                                 and now < moving_until < min(frame.stamp+NEAR_DEPTH_MAX_AGE_S, goal.valid_until))
                review_views = self._publication_views(now) if review_moving else ()
                received_at = self._near_received_at
                # After publishing a first edge, feedback can still name the
                # previous route. Check the offered edge during that ACK gap too.
                offered = self._latest
                pending_views = ()
                if (offered is not None and offered is not active and offered.reason == "global_first_leg"
                        and self._executing < offered.revision and now < self.execution_deadline(offered)):
                    pending_views = self._publication_views(now)
            selected_at, wall, cpu = now, time.perf_counter(), time.thread_time()
            if pending_views:
                pending_hit = pending_route_contact(offered, progress.pose, progress, pending_views, now)
                if pending_hit is not None:
                    with self._cv:
                        if (self._latest is offered and self._physical_epoch == scope[1] and self._scope == scope
                                and self.clock() < pending_hit.expires_at
                                and (self._near_map is frame or not pending_hit.cleared_by(self._near_map))):
                            pending_hit = self._set_near_contact(pending_hit, "pending_route_obstructed", frame)
                            self._obstruction = (scope, pending_hit, progress.pose)
                            self._cv.notify_all()
                            continue
            cleared = contact if contact is not None and contact.cleared_by(frame) else None
            retained_contact = None if cleared is not None else contact
            clearance = active.clearance_m if active else ROUTE_CLEARANCE_M
            retained = replace(geometry, clearance=clearance) if geometry is not None else None
            hit = near_braking_contact(progress, frame, now, clearance, retained_contact=retained_contact)
            blocks_active = hit is not None
            verified = None
            if hit is None and active is not None and active.revision >= fence:
                # Check the executing arc even while another global route is offered or solving.
                def check_active(progress, start, segment, frame, retained, now, **fields):
                    return _check_station_prefix(
                        goal, progress, start, segment, frame, retained, now, sources=sources, **fields,
                        allow_extension=((active.reason == 'global_first_leg' or review_moving)
                                         and len(active.segments) == 1
                                         and active.segments[0].distance > NEAR_LOOKAHEAD_M+1.e-8
                                         and retained is not None and retained.measured_grid is None))
                verified, _, hit = check_continuation(progress, active, progress.segment, progress.fraction,
                                                      frame, retained, now, retained_contact=retained_contact,
                                                      check_leg=check_active)
                blocks_active = hit is not None
                if verified is not None:
                    deadline = frame.stamp+NEAR_DEPTH_MAX_AGE_S
                    if review_moving:
                        self._commit_near_moving_review(data, frame, progress, verified, geometry,
                                                        contact, fence, review_views, now)
                    with self._cv:
                        if (scope == self._scope and self._near_map is frame and self._fence == fence
                                and self._motion is not None and self._motion.route is active
                                and deadline > self._route_evidence.get(active.revision, (math.inf,))[0]):
                            leg = active.segments[verified.index]
                            remaining = 1. - verified.fraction
                            legs = (Segment(leg.distance*remaining, leg.angle*remaining), *active.segments[verified.index+1:])
                            self._near_verified = _NearReview(active, frame, progress, verified.start, legs, deadline)
                            self._cv.notify_all()
            segment, reason, deadline = None, None, now
            candidate_start = progress.pose
            if hit is None and goal is not None and goal.mode in ("follow", "align", "search"):
                legs = _near_goal_legs(goal, candidate_start)
                if legs and now < goal.valid_until:
                    desired = _near_goal_legs(goal, verified.start) if verified else ()
                    if (desired and active.reason != 'global_first_leg'
                            and _same_curve_prefix(verified.segment, desired[0])):
                        segment, candidate_start = verified.segment, verified.start
                        reason = "verified_active_prefix"
                    else:
                        candidate_history = retained
                        short = bounded_local_segment(legs[0])
                        if retained is not None and retained.measured_grid is not None:
                            local = retained.for_pose(candidate_start, clearance)
                            if self._post_gap_edge(scope[1], frame, now, progress, (candidate_start, (short,)), local.clearance):
                                clearance = local.clearance
                                candidate_history = replace(retained.measured_history(), clearance=clearance)
                        segment, reason, hit = _check_station_prefix(
                            goal, progress, candidate_start, legs[0], frame, candidate_history, now,
                            clearance=clearance, retained_contact=retained_contact, sources=sources,
                            allow_extension=retained is not None and retained.measured_grid is None)
                    deadline, _ = continuation_deadline(frame, progress, goal)
                    blocks_active = reason == "near_braking_obstructed"
            # A near raster can finish after a newer full raster. Only when
            # the first hit is explicitly cleared, recheck its neighbours off-lock.
            full = self._raw_frame
            if hit is not None and hit.frame is frame and full is not None and hit.cleared_by(full):
                sweeps = [(progress.pose, Segment(0., 0.)), *braking_sweeps(progress, now)]
                if blocks_active:
                    edge = (route_leg_remainder(active, progress.pose, progress.segment, progress.fraction)
                            if active is not None else None)
                    if edge is not None:
                        sweeps.append((edge[0], bounded_local_segment(edge[1])))
                else:
                    sweeps.append((candidate_start, bounded_local_segment(legs[0])))
                hit = remaining_near_contact(frame, full, sweeps, clearance)
                if hit is None:
                    reason = "new_full_evidence_free"
            checked_at = time.perf_counter()
            with self._cv:
                now = self.clock()
                if self._stopped or data.scope != self._scope or data.scope[1] != self._physical_epoch:
                    continue
                if reason in ("wheel_feedback_unavailable", "wheel_direction_changed") and now < deadline:
                    # Feedback can arrive while this worker is checking depth. Either
                    # retry it now or arm the next fresh sample under the same lock.
                    direction = bounded_local_segment(legs[0]) if reason == "wheel_direction_changed" else None
                    waiting = _AwaitedWheels(progress.feedback_at, deadline, direction)
                    with self._motion_exchange:
                        if waiting.ready(self._motion, self.clock()):
                            self._near_waiting_wheels = None
                            self._near_ready.set()
                        else:
                            self._near_waiting_wheels = waiting
                if cleared is not None and self._near_contact is cleared:
                    self._set_near_contact(None, "new_near_evidence_free", frame)
                if hit is not None and now < hit.expires_at:
                    if (hit.frame is frame and full is not self._raw_frame and self._raw_frame is not None
                            and hit.cleared_by(self._raw_frame)):
                        self._near_ready.set()
                        continue
                    # The braking sweep can return the retained witness itself. A
                    # concurrent full-depth clearance/replacement supersedes it.
                    if hit is retained_contact and self._near_contact is not hit:
                        self._near_ready.set()
                        continue
                    # An intervening depth hole cannot erase a measured cell.
                    # A newer explicit free observation can clear it.
                    if self._near_map is not frame and hit.cleared_by(self._near_map):
                        continue
                    if blocks_active or self._near_contact is None or now >= self._near_contact.expires_at:
                        hit = self._set_near_contact(hit, "active_route_obstructed" if blocks_active else
                                                    "candidate_obstructed", frame)
                    if blocks_active:
                        self._obstruction = (data.scope, hit, progress.pose)
                    self._cv.notify_all()
                    reason = "near_route_obstructed" if blocks_active else "candidate_obstructed"
                accepted = (segment is not None and self._input is not None
                            and (self._near_map is frame or any(old is frame for old in self._recent_near))
                            and self._fence == fence and self._generation == data.generation
                            and now < deadline and _same_destination(goal, self._input.goal, self._input.pose))
                if accepted:
                    self._local_candidate = _LocalCandidate(data, frame, candidate_start, segment, deadline, fence,
                                                            progress, geometry, clearance, retained_contact, now)
                    self._cv.notify_all()
                if self.trace is not None:
                    self._trace_map("near_check_timing", frame, data.scope[1], revision=self._map_revision,
                                    target_cap=getattr(goal, "cap", None), snapshot_at=selected_at, commit_at=now,
                                    wheel_sample_at=progress.feedback_at,
                                    wheel_route_revision=active.revision if active else None,
                                    hub_ready_at=frame.hub_ready_at, grid_started_at=frame.grid_started_at,
                                    grid_finished_at=frame.grid_finished_at, near_delivery_at=received_at,
                                    projection_cpu_ms=frame.projection_cpu_ms,
                                    capture_to_delivery_ms=(received_at-frame.stamp)*1000.,
                                    delivery_to_snapshot_ms=(selected_at-received_at)*1000.,
                                    age_ms=(now-frame.stamp)*1000., check_wall_ms=(checked_at-wall)*1000.,
                                    check_thread_cpu_ms=(time.thread_time()-cpu)*1000.,
                                    commit_lock_wait_ms=(time.perf_counter()-checked_at)*1000.,
                                    commit_result="candidate_ready" if accepted else reason,
                                    candidate_reason=reason, has_segment=accepted, published_revision=None)
                    if reason is not None:
                        self._trace_map("local_evidence" if accepted else "near_local_waiting", frame,
                                        data.scope[1], revision=self._map_revision, reason=reason)
            # Normal publication and obstacle withdrawals have already been delivered.
            if self.straight_cruise_enabled and hit is None and retained_contact is None:
                self._review_current_cruise(frame, scope)

    def _review_current_cruise(self, frame, scope):
        """Optional coverage of the paired motor route after the normal update has finished."""
        if not self._cv.acquire(blocking=False):
            return
        try:
            now = self.clock()
            data, progress = self._input, self._motion
            active = progress.route if progress else None
            if (data is None or data.scope != scope or active is None or active.mode != 'follow'
                    or (active.session_id, active.epoch) != scope or (progress.scope or scope) != scope
                    or active.revision != self._executing or data.goal_generation != active.goal_generation
                    or self._near_map is not frame or not 0. <= now-frame.stamp < NEAR_DEPTH_MAX_AGE_S
                    or self._near_contact is not None or now >= self.execution_deadline(active)):
                return
            raw, geometry, goal = self._raw_frame, self._geometry, data.goal
            fence = self._fence
            offered = self._latest
            waiting = (offered if offered is not active and forward_cruise_route(active)
                       and _StraightReview.same_forward_goal(active, offered) else None)
            prior = self._straight_review
            if (prior is not None and prior.route is active and prior.frame is frame
                    and prior.geometry is geometry and prior.waiting_offer is waiting):
                return
            views = self._publication_views(now)
        finally:
            self._cv.release()

        def superseded():
            current, motion, offered = self._input, self._motion, self._latest
            at = self.clock()
            return (motion is None or motion.route is not active or self._executing != active.revision
                    or current is None or current.scope != scope or current.goal_generation != data.goal_generation
                    or self._geometry is not geometry or self._fence != fence
                    or self._near_contact is not None or at >= frame.stamp+NEAR_DEPTH_MAX_AGE_S
                    or at >= self.execution_deadline(active)
                    or (offered is not active and (waiting is None or offered is not waiting)
                        and not _StraightReview.possible_extension(active, offered)))

        wall, cpu = time.perf_counter(), time.thread_time()
        if superseded():
            proof, reason = None, 'cruise_inputs_superseded'
        else:
            proof, reason = self._assess_straight_cruise(
                active, frame, raw, geometry, progress, goal, now, views, cancelled=superseded)
        extra_views = ()
        if proof is not None:
            reason = 'changed_during_review'
            if self._cv.acquire(blocking=False):
                try:
                    if not superseded():
                        known = {id(source) for source, _ in views}
                        near_head, raw_head = self._near_map, self._raw_frame
                        at = self.clock()
                        arrivals = {id(source): source for source, expires in self._publication_views(at)
                                    if at < expires}
                        arrivals.update((id(source), source) for source in (near_head, raw_head) if source is not None)
                        extra_views = tuple(source for identity, source in arrivals.items() if identity not in known)
                    else:
                        proof = None
                finally:
                    self._cv.release()
            else:
                proof = None
        if proof is not None:
            if len(extra_views) > 4:
                reason = 'new_depth_backlog'
            elif not all(clear_outside_sweeps(view, proof.bounds, 16384, proof.sweep) for view in extra_views):
                reason = 'new_depth_conflict'
            elif self._cv.acquire(blocking=False):
                try:
                    if not superseded() and self._near_map is near_head and self._raw_frame is raw_head:
                        latest_goal, wheels = self._input.goal, self._motion
                        at = self.clock()
                        if (latest_goal is not None and latest_goal.mode == 'follow'
                                and latest_goal.evidence_kind == 'metric' and at < latest_goal.valid_until
                                and wheels is not None and wheels.route is active
                                and 0. <= at-wheels.feedback_at <= .15
                                and _supports_remaining_route(active, latest_goal, wheels.pose)):
                            self._straight_review = replace(proof, waiting_offer=waiting)
                            reason = 'reviewed'
                finally:
                    self._cv.release()
        at = self.clock()
        if self.trace is not None and at-self._last_cruise_log_at >= .5:
            self._last_cruise_log_at = at
            self._trace_map("straight_cruise_review", frame, scope[1], reason=reason,
                            revision=geometry.revision if geometry is not None else None,
                            route_revision=active.revision, target_cap=getattr(goal, "cap", None),
                            review_wall_ms=(time.perf_counter()-wall)*1000.,
                            review_thread_cpu_ms=(time.thread_time()-cpu)*1000.)

    def _raster_loop(self):
        history = prior_epoch = None
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._stopped or
                                  (self._maps and (self._geometry is None or
                                   self._geometry.revision<=self._seen_map)))
                if self._stopped:
                    return
                epoch = self._physical_epoch
                frame, queued_at = self._maps.popleft()
                started_at = self.clock()
                queue_wait_ms = (started_at-queued_at)*1000.
                deadline = frame.stamp+MAP_VALID_S
                if started_at >= deadline:
                    self._trace_map("discarded", frame, epoch, reason="map_expired_before_build",
                                    queue_wait_ms=queue_wait_ms, age_ms=(started_at-frame.stamp)*1000.)
                    self._cv.notify_all()
                    continue
                self._map_building = True
                self._map_started_at = started_at
                previous_contact = self._near_contact
                revision = self._map_revision+1
                self._cv.notify_all()
            self._trace_map("building", frame, epoch, revision=revision, queue_wait_ms=queue_wait_ms)
            wall_start = time.perf_counter()
            cpu_start = time.thread_time()
            if epoch!=prior_epoch or history is None or history.static.resolution!=frame.resolution:
                pending = _MapHistory(frame.resolution, wheel_world=self._wheel_world)
            else:
                pending = history.fork()
            pending.fusion_timings = {} if self.trace is not None else None
            pending.cancelled = lambda: self._stopped or self._physical_epoch!=epoch or self.clock()>=deadline
            geometry = pending.update(frame,epoch,revision)
            contact_clearance = None
            if geometry is not None and previous_contact is not None:
                old_stamp = previous_contact.frame.stamp
                check_height = (frame.edge_depth is not None and previous_contact.frame.static_depth_samples is not None
                                and (self._wheel_world is None or not self._wheel_world.recent_wheel_bridges(
                                    epoch, old_stamp, frame.stamp)))
                contact_clearance = previous_contact.clearance_evidence(frame, check_height=check_height)
            proof = self._straight_review
            old_corridor_clear = (geometry is not None and proof is not None
                                  and geometry.safe(proof.start, proof.segment))
            build_thread_cpu_ms = (time.thread_time()-cpu_start)*1000.
            build_wall_ms = (time.perf_counter()-wall_start)*1000.
            finished_at = self.clock()
            with self._cv:
                self._map_building = False
                available_at = self.clock()
                diagnostics = dict(queue_wait_ms=queue_wait_ms, build_wall_ms=build_wall_ms,
                                   build_thread_cpu_ms=build_thread_cpu_ms,
                                   publish_wait_ms=(available_at-finished_at)*1000.,
                                   age_ms=(available_at-frame.stamp)*1000.)
                if pending.fusion_timings:
                    diagnostics.update(pending.fusion_timings)
                if not self._stopped and (self._physical_epoch!=epoch or available_at>=deadline):
                    reason = "map_epoch_replaced" if self._physical_epoch!=epoch else "map_expired_during_build"
                    self._trace_map("discarded", frame, epoch, revision=revision, reason=reason, **diagnostics)
                elif geometry is not None and not self._stopped:
                    pending.cancelled = None
                    history, prior_epoch = pending, epoch
                    if contact_clearance and self._near_contact is previous_contact:
                        self._set_near_contact(None, contact_clearance, frame)
                    self._map_revision = revision
                    if not old_corridor_clear or self._straight_review is not proof:
                        self._straight_review = None
                    self._geometry = geometry
                    self._trace_map("available", frame, epoch, revision=revision, **diagnostics)
                self._cv.notify_all()

    def _renew_checked_edge(self, route, frame):
        """Check the active finite edge on depth arrival, independently of candidate generation."""
        environment_until = frame.stamp + NEAR_DEPTH_MAX_AGE_S
        with self._cv:
            now = self.clock()
            data, motion = self._input, self._motion
            self._edge_waiting_wheels = None
            current_until = self.execution_deadline(route)
            if (self._latest is not route or not _renewable_follow_arc(route)
                    or self._near_map is not frame and not any(v is frame for v in self._recent_near)
                    or not 0. <= now-frame.stamp < NEAR_DEPTH_MAX_AGE_S
                    or motion is None or motion.route is not route
                    or motion.acknowledged_motion is None
                    or not now < current_until <= now + continuation_reserve(motion) + self._delivery_horizon
                    or data is None or data.goal is None or route.goal_generation != data.goal_generation
                    or min(environment_until, data.goal.valid_until)-current_until < CONTROL_PERIOD_S
                    or not _supports_remaining_route(route, data.goal, motion.pose)):
                return False
            held_route = route if route.reason == 'global_first_leg' and now-motion.feedback_at > .15 else None
            retry_until = min(current_until, environment_until, data.goal.valid_until)
            if self._publication_motion(data, now, held_route) is None:
                self._edge_waiting_wheels = _AwaitedWheels(motion.feedback_at, retry_until, None)
                self._trace_plan('rolling_edge_waiting_wheels', data, self._geometry,
                                 route_revision=route.revision, source_cap=frame.cap,
                                 wheel_sample_at=motion.feedback_at, retry_until=retry_until)
                return False
            fence, contact = self._fence, self._near_contact
        # Recheck the exact remaining arc and both stopping sweeps on the live
        # join. New camera and encoder samples may arrive during that review.
        path = replace(route, valid_until=min(environment_until, data.goal.valid_until))
        with self._checked_publication(path, data, fence, None, rolling_raw=frame,
                                       initial_contact=contact, renewing=route, held_route=held_route) as (reason, geometry, fresh):
            latest, now = self._input, self.clock()
            if (not reason and fresh is None and self._motion is not None
                    and self._motion.route is route and now < retry_until):
                self._edge_waiting_wheels = _AwaitedWheels(motion.feedback_at, retry_until, None)
            if (reason or self._latest is not route or fresh is None or fresh.route is not route
                    or fresh.acknowledged_motion is None or not wheels_support_direction(fresh, route.segments[0])
                    or latest.goal is None or not _supports_remaining_route(route, latest.goal, fresh.pose)):
                return False
            old = self.execution_deadline(route)
            if held_route is None and self._executing == route.revision:
                remainder = route_leg_remainder(route, fresh.pose, fresh.segment, fresh.fraction)
                if remainder is not None:
                    start, leg, fraction = remainder
                    sweeps = route_sweeps((start, (leg,)), braking_sweeps(fresh, now))
                    bounds = sweep_world_bounds(sweeps, route.clearance_m)
                    self._record_moving_review(_MovingReview(route, environment_until, fraction,
                                                            self._near_contact, bounds))
            self._refresh_evidence(route, environment_until=environment_until, checked_motion=fresh, held_route=held_route)
            until = self.execution_deadline(route)
            if until <= old:
                at_commit = self.clock()
                current = self._publication_motion(latest, at_commit, held_route)
                if at_commit < retry_until and not _same_motion(fresh, current):
                    self._edge_waiting_wheels = _AwaitedWheels(fresh.feedback_at, retry_until, None)
                return False
            self._trace_plan('rolling_edge_renewed', latest, geometry, route_revision=route.revision,
                             source_cap=frame.cap, previous_available_ms=(old-now)*1000.,
                             available_ms=(until-now)*1000., wheel_sample_at=fresh.feedback_at,
                             wheel_age_ms=(now-fresh.feedback_at)*1000., held_wheel_review=held_route is not None)
            return True

    def _review_raw_frame(self, frame, data, routes, pose, *, near=None, stopped_view=False):
        now = self.clock()
        max_age = NEAR_DEPTH_MAX_AGE_S if near or stopped_view else MAP_VALID_S
        deadline = near.deadline if near else frame.stamp + max_age
        if not frame.stamp <= now < deadline:
            return
        progress = self._motion
        if progress is not None:
            active = progress.route
            scope = progress.scope or ((active.session_id, active.epoch) if active else None)
            if scope != data.scope:
                progress = None
        current = self._latest
        if near and (progress is None or progress.route is not near.route or
                     deadline <= self._route_evidence.get(near.route.revision, (math.inf,))[0]):
            return
        for route in routes:
            if not route.segments or route.revision < self._fence or route.revision <= self._completed_revision:
                continue
            expired = now >= self.moving_deadline(route)
            if expired:
                if near is None and route is current and route.revision != route.restriction_revision:
                    with self._cv:
                        if self._latest is route and self._scope == data.scope:
                            self._review_job = _StoppedReview(route, data, frame, progress, pose, deadline,
                                                              "near" if stopped_view else "full", self._fence)
                            self._cv.notify_all()
                continue
            rest = None
            same_motion = near and (progress is near.progress or
                          replace(progress, feedback_at=near.progress.feedback_at) == near.progress)
            if same_motion and 0. <= now-progress.feedback_at <= .15:
                # The current-view worker already checked this exact braking sample and entry arc.
                rest = (near.start, near.legs)
                state, hit = review_remaining_contacts(*rest, frame, route.clearance_m, True)
            else:
                state, hit = review_committed_view(route, pose, progress, frame, now, max_map_age=max_age)
            clipped = ()
            start = pose
            if state == "blocked" and hit is not None and route is current:
                rest = rest or route_remainder(route, pose)
                if rest:
                    start, legs = rest
                    clipped, _ = _swept_prefix(lambda at, leg: not hit.blocks(at, (leg,), route.clearance_m),
                                               start, legs)
            with self._cv:
                if (self._scope != data.scope or self._physical_epoch != data.scope[1]
                        or self._withdrawal is not None or self._obstruction is not None
                        or route.revision < self._fence
                        or (route.revision <= self._completed_revision and state != "braking_blocked")):
                    return
                newest = self._near_map if near or stopped_view else self._raw_frame
                if state in ("blocked", "braking_blocked") and hit is not None:
                    if newest is not frame and hit.cleared_by(newest):
                        continue
                    hit = self._set_near_contact(hit, state, frame)
                    if state == "blocked" and route is not current and self._latest is current:
                        # A collision on an older, unacknowledged alternative cannot erase
                        # the current path if this cell is outside its checked remainder.
                        rest = route_remainder(current, pose)
                        if rest and not hit.blocks(*rest, current.clearance_m):
                            start, clipped = rest
                            route = current
                    reason = "measured_route_limit" if clipped else "near_route_obstructed"
                    deadline = min(self.moving_deadline(route), deadline) if clipped else self.clock()
                    self._obstruction = (data.scope, hit, pose)
                    self._publish(self._input, clipped, start, reason, deadline, self._map_revision, restrict=True,
                                  clearance=route.clearance_m, speed_limit=route.speed_limit_rpm, basis=route)
                    self._obstruction = None
                    self._trace_map("active_route_review", frame, data.scope[1], reason=state,
                                    route_revision=route.revision)
                    return
                if state == "clear" and newest is frame and self._obstruction is None:
                    if near and (self._motion is None or self._motion.route is not route
                                 or self._motion is not progress and
                                 replace(self._motion, feedback_at=progress.feedback_at) != progress):
                        continue
                    self._refresh_evidence(route, environment_until=deadline)
                self._trace_map("active_route_review", frame, data.scope[1], reason=state,
                                route_revision=route.revision)

    def _stopped_review_loop(self):
        # One immutable review in flight and one replaceable pending capture.
        # This worker can compute evidence, but only _map_loop can adopt it.
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._stopped or self._review_job is not None)
                if self._stopped:
                    return
                req, self._review_job = self._review_job, None
                if self._latest is not req.route or self.clock() >= req.deadline:
                    continue
            self._check_stopped_remainder(req)

    def _check_stopped_remainder(self, req):
        route, frame, pose = req.route, req.frame, req.pose
        now = self.clock()
        max_age = NEAR_DEPTH_MAX_AGE_S if req.source == "near" else MAP_VALID_S
        state, hit = review_committed_view(route, pose, req.motion, frame, now, max_map_age=max_age)
        rest = route_remainder(route, pose)
        if state == "blocked" and hit is not None and rest:
            start, legs = rest
            clipped, _ = _swept_prefix(lambda at, leg: not hit.blocks(at, (leg,), route.clearance_m), start, legs)
            if clipped:
                prefix = replace(route, start=start, segments=clipped)
                state, _ = review_committed_view(prefix, pose, req.motion, frame, now, max_map_age=max_age)
                rest = start, clipped
        if state != "clear" or not rest or not rest[1]:
            with self._cv:
                newest = self._near_map if req.source == "near" else self._raw_frame
                if (state in ("blocked", "braking_blocked") and hit is not None
                        and self._latest is route and self._fence == req.fence and self._scope == req.data.scope
                        and self._input is not None and self._input.generation == req.data.generation
                        and self._withdrawal is None and self._physical_epoch == route.epoch and self.clock() < hit.expires_at
                        and (newest is frame or not hit.cleared_by(newest))):
                    hit = self._set_near_contact(hit, state, frame)
                    self._obstruction = (req.data.scope, hit, pose)
                    self._cv.notify_all()
            self._trace_map("active_route_review", frame, route.epoch, reason=state, route_revision=route.revision)
            return
        with self._cv:
            latest = self._input
            if (self._latest is not route or latest is None or latest.scope != req.data.scope
                    or latest.generation != req.data.generation or self._fence != req.fence
                    or not _supports_remaining_route(route, latest.goal, pose)):
                self._trace_map('global_remainder_review', frame, route.epoch, reason='goal_or_route_changed',
                                route_revision=route.revision, source=req.source, published=False)
                return
        start, legs = rest
        proposed = replace(route, start=start, segments=legs, valid_until=req.deadline)
        with self._checked_publication(proposed, req.data, req.fence, None) as (skip, geometry, wheels):
            if skip is None and (not self._can_review_stopped(route, self._input, self.clock())
                                 or not _same_motion(req.motion, wheels) or wheels is None or wheels.pose != pose):
                skip = 'wheels_not_confirmed_stopped'
            if skip is None and self._latest is route:
                self._review_result = _CheckedRemainder(req, start, legs, hit, geometry, self._near_contact,
                                                        self._raw_frame, self._near_map, wheels)
                self._cv.notify_all()
            else:
                self._trace_map("global_remainder_review", frame, route.epoch, reason=skip or 'goal_or_route_changed',
                                route_revision=route.revision, source=req.source, published=False)

    def _commit_stopped_remainder(self, result):
        # Called by the sole publisher under _cv. The heavy sweep certifies
        # exactly these immutable snapshots; a changed view gets a fresh review.
        req = result.request
        data, now = self._input, self.clock()
        route = req.route
        reason = "measured_route_limit" if result.blocker is not None else "revalidated_global_remainder"
        skip = None
        if (self._latest is not route or data is None or req.data.scope != data.scope
                or req.data.generation != data.generation or req.fence != self._fence
                or self._physical_epoch != route.epoch):
            skip = 'goal_or_route_changed'
        elif (self._geometry is not result.geometry or self._raw_frame is not result.raw
              or self._near_map is not result.near or self._near_contact is not result.contact):
            skip = 'remainder_evidence_changed'
            self._raw_request += 1
        elif (not self._can_review_stopped(route, data, now)
              or not _same_motion(result.wheels, self._publication_motion(data, now))):
            skip = 'wheels_not_confirmed_stopped'
        else:
            deadline = min(req.deadline, data.goal.valid_until)
            if deadline-now <= MIN_MOVING_ROUTE_LEASE_S:
                skip = "insufficient_route_lifetime"
            elif not self._publish(data, result.legs, result.start, reason, deadline, self._map_revision,
                                   restrict=result.blocker is not None, clearance=route.clearance_m,
                                   speed_limit=route.speed_limit_rpm, environment_until=req.deadline,
                                   remainder_of=route,
                                   checked_motion=result.wheels):
                skip = 'wheel_join_changed'
            elif result.blocker is not None:
                self._set_near_contact(result.blocker, "measured_route_limit", req.frame)
        self._trace_map("global_remainder_review", req.frame, route.epoch, reason=skip or reason,
                        route_revision=route.revision, source=req.source, published=skip is None)

    def _measured_pose(self, data):
        motion = self._publication_motion(data, self.clock())
        return motion.pose if motion is not None else data.pose

    @staticmethod
    def _joinable(start, legs, pose, clearance):
        for leg in legs:
            error, fraction = segment_join(start, leg, pose)
            if error <= clearance and not segment_reached(leg, fraction):
                return True
            start = leg.advance(start)
        return False

    def _needs_first_leg(self, current, data, motion, candidate, now):
        if (current is None or current.revision <= self._completed_revision or not current.segments
                or not self._route_within_wheel_margin(current, motion.pose)
                or not _supports_remaining_route(current, data.goal, motion.pose)):
            return True
        rest = route_remainder(current, motion.pose)
        if not rest or not rest[1]:
            return True
        deadline = self.execution_deadline(current)
        if current.reason != 'global_first_leg':
            if current.restriction_revision == current.revision:
                return False
            if now >= deadline:
                return True
            # A just-offered route may still be waiting for its first wheel ACK.
            # Use the real motion sample even when that ACK names its predecessor.
            # Only the checked overlap gets a new horizon, never the old long tail.
            reserve = continuation_reserve(motion)
            return (candidate.deadline > deadline and deadline - now <= reserve + self._delivery_horizon
                    and _overlaps_follow_arc(current, data.goal, rest[1][0], motion, candidate))
        if now >= deadline:
            return True
        # Extend a finite first edge before endpoint braking; refreshing its
        # timestamp alone cannot provide more drivable distance or turn angle.
        original, remaining = current.segments[0], rest[1][0]
        if motion.route is not current:
            # During startup the drive may acknowledge a small forward pair
            # while the encoder still has no attributable leg. Only consider
            # a same-direction, fully covered overlap on a newer depth frame.
            environment_until = self._route_evidence.get(current.revision, (current.valid_until,))[0]
            if (motion.route is not None or current.restriction_revision >= current.revision
                    or original.distance <= 0. or data.goal.evidence_kind != 'metric'
                    or candidate.frame.source_depth_valid is not True
                    or candidate.frame.stamp + NEAR_DEPTH_MAX_AGE_S <= environment_until):
                return False
        if (candidate.deadline - deadline >= CONTROL_PERIOD_S
                and deadline - now <= continuation_reserve(motion) + self._delivery_horizon
                and _overlaps_follow_arc(current, data.goal, remaining, motion, candidate, cover_remaining=True)):
            # At low speed the lease can run out before the axle advances 3 cm.
            # Renew at the live join if the checked arc preserves the remaining
            # travel and buys at least a full control period with new evidence.
            return True
        if motion.route is not current:
            return False
        if abs(remaining.distance or remaining.angle) >= .7*abs(original.distance or original.angle):
            budget = motion.execution_budget
            # Rechecking the old endpoint buys time for the handoff. It must
            # not cancel a useful spatial extension that was already due.
            extension_by = min(current.valid_until, deadline)
            if budget is None or not self._renewal_due(budget, extension_by, now) or candidate.deadline < deadline:
                return False
            # The wheels can reach their braking window even early on a short
            # arc. Advance only if the checked curve adds travel beyond its
            # compatible predecessor when both are measured from this pose.
            leg = candidate.segment
            error, fraction = segment_join(candidate.start, leg, motion.pose)
            extension = Segment((1.-fraction)*leg.distance, (1.-fraction)*leg.angle)
            if error > candidate.clearance or not _serves_first_edge(remaining, extension, candidate.clearance):
                return False
            if remaining.distance:
                return abs(extension.distance)-abs(remaining.distance) >= .03
            return (abs(extension.angle)-abs(remaining.angle))*MEASURED_BODY.radius >= .03
        end, new_end = original.advance(current.start), candidate.segment.advance(candidate.start)
        shift = math.hypot(end.x-new_end.x, end.y-new_end.y)
        return shift + abs(_wrapped(end.yaw-new_end.yaw))*MEASURED_BODY.radius >= .03

    @staticmethod
    def _rolling_raw_until(candidate, current, goal, motion, geometry, raw, now):
        """The current full raster can support a new overlap before fusion finishes."""
        if (geometry is None or not geometry.observed or not 0. <= now-geometry.stamp < MAP_VALID_S
                or raw is None or not 0. <= now-raw.stamp < MAP_VALID_S
                or not 0. <= now-candidate.frame.stamp < NEAR_DEPTH_MAX_AGE_S
                or raw.stamp+MAP_VALID_S <= candidate.frame.stamp+NEAR_DEPTH_MAX_AGE_S
                or current is None or motion.route is not current or not current.segments
                or current.revision == current.restriction_revision
                or not _supports_remaining_route(current, goal, motion.pose)):
            return -math.inf
        rest = route_remainder(current, motion.pose)
        if rest and rest[1] and _overlaps_follow_arc(current, goal, rest[1][0], motion, candidate):
            return raw.stamp + MAP_VALID_S
        return -math.inf

    def _offer_first_leg(self, candidate):
        """The global publisher may issue its direct first edge while the tail is solving."""
        started = self.clock()
        reason = self._commit_first_leg(candidate, started)
        if reason is True:
            return True
        updated_station = reason in ('station_shortened_during_check', 'shared_approach_during_check')
        if not updated_station and reason not in ('publication_evidence_expired', 'insufficient_braking_time'):
            return False
        # A newer depth raster can arrive before the near worker produces
        # another hint. Recheck the original finite arc once using that actual
        # exposure. Another blocked or late pass yields to the next proposal.
        attempted = candidate.frame
        with self._cv:
            latest = self._near_map
        newer_depth = (latest is not None and latest.stamp > attempted.stamp
                       and 0. <= self.clock()-latest.stamp < NEAR_DEPTH_MAX_AGE_S)
        if newer_depth or updated_station:
            if newer_depth:
                attempted = latest
            reason = self._commit_first_leg(candidate, started, latest if newer_depth else None)
            if reason is True:
                return True
        if reason in ('publication_evidence_expired', 'insufficient_braking_time'):
            with self._cv:
                if self._local_candidate is candidate:
                    self._awaiting_first_leg_depth = (candidate, attempted.stamp)
        return False

    def _commit_first_leg(self, candidate, started, refreshed_frame=None):
        queue_ms = (started-candidate.ready_at)*1000. if candidate.ready_at is not None else None
        timing = _FirstLegTiming() if self.trace is not None else None

        def deferred(reason):
            self._trace_plan('first_leg_deferred', candidate.data, candidate.geometry,
                             source_cap=frame.cap, candidate_source_cap=candidate.frame.cap,
                             reason=reason, candidate_queue_ms=queue_ms,
                             publication_wall_ms=(self.clock()-started)*1000.,
                             **(timing.fields() if timing is not None else {}))
            return reason

        with self._cv:
            if timing is not None:
                timing.mark('exchange_lock_wait_ms')
            data, motion, current = self._input, self._motion, self._latest
            now = self.clock()
            if (self._stopped or self.error is not None or self._withdrawal or self._obstruction
                    or data is None or data.goal is None or motion is None or motion.acknowledged_motion is None
                    or candidate.data.scope != data.scope or motion.scope != data.scope
                    or data.scope[1] != self._physical_epoch or self._fence != candidate.fence
                    or self._generation != candidate.data.generation
                    or not 0. <= now-motion.feedback_at <= .15
                    or not _same_destination(candidate.data.goal, data.goal, candidate.start)):
                return
            frame = refreshed_frame if refreshed_frame is not None else candidate.frame
            if (self._near_map is not frame and self._raw_frame is not frame
                    and not any(view is frame for view in self._recent_near)
                    and not any(view is frame for view in self._recent_raw)):
                return
            legs = _near_goal_legs(data.goal, candidate.start)
            leg = candidate.segment
            trimmed = _trim_for_new_station(leg, legs, candidate.data.goal, data.goal, candidate.clearance)
            if trimmed is not None:
                leg = trimmed
                candidate = replace(candidate, segment=leg)
            if not legs or not _serves_first_edge(leg, legs[0], candidate.clearance):
                deferred('goal_direction_changed')
                return
            deadline, reserve = continuation_deadline(frame, motion, data.goal)
            rolling_raw = None
            if refreshed_frame is None and deadline-now <= reserve:
                until = self._rolling_raw_until(candidate, current, data.goal, motion,
                                                self._geometry, self._raw_frame, now)
                if until > deadline:
                    rolling_raw = self._raw_frame
                    deadline = min(until, data.goal.valid_until)
            # A newer compatible target can cover more of the original depth
            # lifetime even when no additional full raster was needed.
            effective = replace(candidate, deadline=deadline) if candidate.deadline != deadline else candidate
            if deadline-now <= reserve:
                return deferred('insufficient_braking_time')
            if not self._needs_first_leg(current, data, motion, effective, now):
                return
        proposed = GlobalRoute(*data.scope, 0, self._map_revision, candidate.start, (leg,), deadline,
                               clearance_m=candidate.clearance)
        # When changing the source of the lease, verify the route and braking
        # sweeps on that raster and check historical obstacles independently.
        review_source = refreshed_frame if refreshed_frame is not None else rolling_raw
        checked_geometry = None if review_source is not None else candidate.geometry
        reviewed_candidate = replace(candidate, frame=frame) if refreshed_frame is not None else candidate
        # A fresh wheel sample can no longer attach to the old arc even while
        # the last acknowledged forward pair is still rolling. Certify the
        # replacement arc and both braking sweeps at the new sample instead.
        before = candidate.motion
        detached_approach = (
            refreshed_frame is not None and frame.source_depth_valid is True
            and frame.stamp > candidate.frame.stamp and data.goal.mode == 'follow'
            and data.goal.evidence_kind == 'metric' and leg.distance > 0.
            and current is not None and current is before.route and current.mode == 'follow'
            and current.restriction_revision < current.revision and now < self.execution_deadline(current)
            and 0 <= before.segment < len(current.segments) and current.segments[before.segment].distance > 0.
            and current.segments[before.segment].angle*leg.angle >= 0.
            and motion.route is None and motion.feedback_at > before.feedback_at
            and motion.scope == before.scope and motion.acknowledged_motion == before.acknowledged_motion
            and motion.acknowledged_motion[0] > 0. and min(before.velocity, motion.velocity) > 0.
            and motion.peak_rpm <= before.peak_rpm)
        if detached_approach:
            displacement = math.hypot(motion.pose.x-before.pose.x, motion.pose.y-before.pose.y)
            displacement += 2.*MEASURED_BODY.radius*abs(math.sin((motion.pose.yaw-before.pose.yaw)*.5))
            detached_approach = displacement <= candidate.clearance
        if detached_approach:
            reviewed_candidate = replace(reviewed_candidate, motion=motion)
        # A measured wheel sample can lack a leg when a new forward pair is
        # still taking effect. Validate the entire proposed overlap and both
        # stopping sweeps on its depth frame before giving it a new lease.
        unbound_overlap = (motion.route is None and leg.distance > 0. and current is not None
                           and current.reason == 'global_first_leg' and now < self.execution_deadline(current)
                           and _supports_remaining_route(current, data.goal, motion.pose))
        recheck_first_edge = detached_approach or trimmed is not None or unbound_overlap
        with self._checked_publication(proposed, data, candidate.fence, checked_geometry, candidate=reviewed_candidate,
                                       rolling_raw=review_source, initial_contact=candidate.contact,
                                       recheck_first_edge=recheck_first_edge, timing=timing) as (reason, geometry, fresh):
            if reason:
                return deferred(reason)
            latest, now = self._input, self.clock()
            if self._latest is not current or latest.goal is None or fresh is None:
                deferred('authority_changed')
                return
            desired = _near_goal_legs(latest.goal, candidate.start)
            final_trim = (_trim_for_new_station(leg, desired, data.goal, latest.goal, candidate.clearance)
                          if _same_destination(data.goal, latest.goal, candidate.start) else None)
            if final_trim is not None:
                if final_trim.distance < desired[0].distance:
                    # The first sweep was for a different endpoint. Recheck
                    # the shared approach once, outside the exchange lock.
                    return deferred('shared_approach_during_check')
                # At rest the checked sweep contains the shorter arc of
                # identical curvature. A moving car needs a new stopping
                # check against the shorter available distance.
                if (rolling_raw is not None or not _confirmed_still(fresh) or fresh.route is not None
                        or not _confirmed_still(motion)
                        or checked_leg_join(fresh, fresh, candidate.start, final_trim, candidate.clearance) is None
                        or (final_trim.distance > NEAR_LOOKAHEAD_M+1.e-8 and (frame.source_depth_valid is not True
                            or geometry is None))):
                    return deferred('station_shortened_during_check')
                leg = trimmed = final_trim
                candidate = replace(candidate, segment=leg)
                proposed = replace(proposed, segments=(leg,))
                now = self.clock()
            if (not _same_destination(candidate.data.goal, latest.goal, candidate.start)
                    or not desired or not _serves_first_edge(leg, desired[0], candidate.clearance)):
                deferred('goal_direction_changed')
                return
            if (current is not None and current.reason != 'global_first_leg' and current.segments
                    and now >= self.execution_deadline(current) and fresh.route is None
                    and not _can_join_after_stop(current, latest.goal, proposed, fresh, now)):
                deferred('wheels_not_confirmed_stopped')
                return
            deadline, reserve = continuation_deadline(frame, fresh, latest.goal)
            environment_until = frame.stamp + NEAR_DEPTH_MAX_AGE_S
            if rolling_raw is not None:
                until = self._rolling_raw_until(candidate, current, latest.goal, fresh, geometry, rolling_raw, now)
                environment_until = max(environment_until, until)
                deadline = min(environment_until, latest.goal.valid_until)
            if deadline-now <= reserve:
                return deferred('insufficient_braking_time')
            if (current is not None and (current.reason != 'global_first_leg' or unbound_overlap)
                    and not self._needs_first_leg(current, latest, fresh, replace(candidate, deadline=deadline), now)):
                deferred('current_route_renewed')
                return
            published = self._publish(latest, (leg,), candidate.start, 'global_first_leg', deadline, self._map_revision,
                                      clearance=candidate.clearance, environment_until=environment_until,
                                      checked_motion=fresh, pose_reference_at=min(candidate.frame.stamp,
                                                                                  candidate.data.goal.evidence_at))
            if published is False:
                deferred('wheel_join_changed')
                return
            self._trace_plan('first_leg_published', latest, geometry, source_cap=frame.cap,
                             candidate_source_cap=candidate.frame.cap, candidate_queue_ms=queue_ms,
                             publication_wall_ms=(self.clock()-started)*1000.,
                             route_revision=self._revision, available_ms=(deadline-now)*1000.,
                             station_trimmed=trimmed is not None,
                             station_trimmed_at_commit=final_trim is not None,
                             shared_station_approach=trimmed is not None and leg.distance < desired[0].distance,
                             unbound_overlap_rechecked=unbound_overlap,
                             detached_approach_rechecked=detached_approach,
                             full_depth_cap=(rolling_raw.cap if environment_until > frame.stamp+NEAR_DEPTH_MAX_AGE_S
                                             else None), **(timing.fields() if timing is not None else {}))
            return True

    def _has_reobserved_follow(self, answer, now):
        """Called under the exchange lock. A new metric sighting can support a new first edge."""
        job, data, current = answer.job, self._input, self._latest
        old = job.data.goal
        return bool(answer.legs and not answer.preliminary and data and data.goal
                    and data.scope == job.data.scope and data.generation == job.data.generation
                    and self._fence == job.fence and old.mode == data.goal.mode == 'follow'
                    and old.evidence_kind == data.goal.evidence_kind == 'metric'
                    and old.evidence_at < data.goal.evidence_at <= now < data.goal.valid_until
                    and old.identity == data.goal.identity and self._near_map is not None
                    and 0. <= now-self._near_map.stamp < NEAR_DEPTH_MAX_AGE_S
                    and (current is None or not current.segments or now >= self.execution_deadline(current))
                    and self._publication_motion(data, now) is not None)

    def _offer_reobserved_follow(self, answer):
        with self._cv:
            now = self.clock()
            if not self._has_reobserved_follow(answer, now):
                return False
            data, frame = self._input, self._near_map
            motion = self._publication_motion(data, now)
            geometry, contact = self._geometry, self._near_contact
            sources = tuple(view for view, _ in self._publication_views(now) if view is not frame)
        old = answer.job.data
        if motion is None or motion.acknowledged_motion is None:
            return False
        pose = motion.pose
        deadline, reserve = continuation_deadline(frame, motion, data.goal)
        if deadline-now <= reserve:
            return False
        clearance = answer.job.geometry.clearance
        path = GlobalRoute(*data.scope, 0, answer.job.geometry.revision, old.pose, answer.legs,
                           old.goal.valid_until, clearance_m=clearance)
        rest = route_remainder(path, pose)
        desired = _near_goal_legs(data.goal, pose)
        if not rest or not rest[1] or not desired:
            return False
        segment = bounded_local_segment(rest[1][0])
        # The station can move substantially along the same curve. Compare
        # only the proposed segment; it must still serve the new observation.
        if not _serves_first_edge(segment, desired[0], clearance):
            return False
        retained = replace(geometry, clearance=clearance) if geometry is not None else None
        # Sweep again from the measured axle pose, including its braking arc.
        # No timestamp or obstacle clearance is inherited from the old solution.
        retained_contact = None if contact is not None and contact.cleared_by(frame) else contact
        segment, _, _ = check_current_leg(motion, pose, segment, frame, retained, now, clearance=clearance,
                                          retained_contact=retained_contact, sources=sources)
        if segment is None:
            return False
        candidate = _LocalCandidate(data, frame, pose, segment, deadline, answer.job.fence, motion,
                                    geometry, clearance, retained_contact, self.clock())
        if not self._offer_first_leg(candidate):
            return False
        self._trace_plan('reobserved_solved_prefix', data, geometry, solved_cap=old.goal.cap,
                         source_cap=frame.cap, route_revision=self._revision)
        return True

    def _offer_direct_from_raw(self, data, history, raw, fence, offer_first_leg=None):
        """Check the direct global route while the latest full raster is still being fused."""
        with self._cv:
            now = self.clock()
            goal = data.goal
            if (raw is None or not 0. <= now - raw.stamp < MAP_VALID_S or goal is None
                    or not history.observed or raw.stamp <= history.stamp
                    or goal.mode not in ('follow', 'search', 'align')
                    or goal.evidence_kind == 'provisional_range'):
                return
            wheels = self._publication_motion(data, now)
            if wheels is None or wheels.acknowledged_motion is None or wheels.braking_rpm_s <= 0.:
                return
            _, reserve = continuation_deadline(raw, wheels, goal)
            deadline = min(raw.stamp + MAP_VALID_S, goal.valid_until)
            if (deadline - now <= reserve
                    or history.stamp + MAP_VALID_S - now > reserve + self._delivery_horizon):
                return
            current, contact = self._latest, self._near_contact
            pose = wheels.pose
            if (current and current.segments and self._route_within_wheel_margin(current, pose)
                    and _supports_remaining_route(current, goal, pose)):
                remaining = route_remainder(current, pose)
                if remaining and remaining[1]:
                    active_until = self.execution_deadline(current)
                    budget = wheels.execution_budget if wheels.route is current else None
                    # An early renewal request may be due solely to the clock.
                    # Only spent travel can justify replacing A with a shorter lease.
                    if active_until >= deadline and (budget is None or
                            budget.seconds_to_brake > self._delivery_horizon + budget.serial_handoff_s):
                        return
                    if (active_until <= now and wheels.peak_rpm == 0.
                            and current.revision > self._completed_revision):
                        # The existing stopped-route recheck can recover this same
                        # remainder from the raw raster, with its paired STOP proof.
                        return
        # A single direct arc or pivot is a complete coarse path to the current
        # objective. Multi-leg approaches and detours stay with the full solver.
        legs = _near_goal_legs(goal, pose)
        if len(legs) != 1:
            return
        direct_geometry = history.for_solve(pose, contact, now)
        clearance = direct_geometry.clearance
        if direct_geometry.retained_contact is not None and contact.blocks(pose, legs, clearance):
            self._trace_plan('direct_route_deferred', data, history, source_cap=raw.cap,
                             reason='near_obstacle_retained')
            return
        reason = {'follow': 'follow_station', 'search': 'search_heading', 'align': 'edge_alignment_heading'}[goal.mode]
        path = GlobalRoute(*data.scope, 0, history.revision, pose, legs, deadline, goal.mode, reason,
                           clearance_m=clearance)
        with self._checked_publication(
                path, data, fence, None, rolling_raw=raw, initial_contact=contact,
                offer_first_leg=offer_first_leg) as (blocked, reviewed, fresh):
            latest, now = self._input, self.clock()
            if blocked:
                self._trace_plan('direct_route_deferred', data, reviewed, source_cap=raw.cap, reason=blocked)
                return
            if (fresh is None or fresh.acknowledged_motion is None or fresh.braking_rpm_s <= 0.
                    or self._latest is not current or latest.goal is None
                    or not _same_destination(goal, latest.goal, pose)):
                return
            desired = _near_goal_legs(latest.goal, pose)
            if len(desired) != 1 or not _serves_first_edge(legs[0], desired[0], clearance):
                return
            _, reserve = continuation_deadline(raw, fresh, latest.goal)
            deadline = min(deadline, latest.goal.valid_until)
            if deadline - now <= reserve:
                self._trace_plan('direct_route_deferred', latest, reviewed, source_cap=raw.cap,
                                 reason='insufficient_braking_time')
                return
            if (current and current.segments and self._route_within_wheel_margin(current, fresh.pose)
                    and self.execution_deadline(current) > deadline
                    and _supports_remaining_route(current, latest.goal, fresh.pose)):
                old_rest, offered_rest = route_remainder(current, fresh.pose), route_remainder(path, fresh.pose)
                if (old_rest and old_rest[1] and offered_rest and offered_rest[1]
                        and (_serves_first_edge(offered_rest[1][0], old_rest[1][0],
                                                min(current.clearance_m, clearance))
                             or _keeps_rolling_prefix(current, old_rest[1][0], self.execution_deadline(current),
                                                      replace(path, valid_until=deadline, map_revision=reviewed.revision),
                                                      latest.goal, fresh, now))):
                    return
            # Keep any explicit speed limit on the currently offered route.
            speed_limit = current.speed_limit_rpm if current is not None else None
            if self._publish(latest, legs, pose, reason, deadline, self._map_revision,
                             clearance=clearance, environment_until=raw.stamp + MAP_VALID_S,
                             speed_limit=speed_limit, checked_motion=fresh, pose_reference_at=raw.stamp):
                self._trace_plan('direct_route_from_raw', latest, reviewed, source_cap=raw.cap,
                                 route_revision=self._revision, available_ms=(deadline-now)*1000.)

    def _map_loop(self):
        visited, episode, authority = [], None, None
        done = -1
        seen_replan = seen_raw = seen_motion = 0
        last_stopped_review = None
        consumed = None
        seen_edge = seen_near = None

        def edge_observation_ready():
            route = self._latest
            waiting = self._edge_waiting_wheels
            return (self._near_map is not None and _renewable_follow_arc(route)
                    and self._motion is not None and self._motion.route is route
                    and (self._near_map is not seen_near or route is not seen_edge
                         or (waiting is not None and waiting.ready(self._motion, self.clock()))))

        def has_fresh_first_leg_depth():
            pending = self._awaiting_first_leg_depth
            return (pending is not None and self._local_candidate is pending[0]
                    and self._near_map is not None and self._near_map.stamp > pending[1])

        def offer_ready_first_leg():
            nonlocal consumed
            with self._cv:
                candidate = self._local_candidate
                if candidate is None:
                    return False
                if candidate is not consumed:
                    consumed = candidate
                    frame = None
                elif has_fresh_first_leg_depth():
                    frame = self._near_map
                else:
                    return False
                self._awaiting_first_leg_depth = None
            if frame is None:
                return self._offer_first_leg(candidate)
            # One observation-driven retry before the next hint is ready.
            # It cannot wake itself or extend a deadline from wall-clock time.
            return self._commit_first_leg(candidate, self.clock(), frame) is True

        while True:
            with self._cv:
                ready = self._cv.wait_for(lambda: self._stopped or self.error is not None or self._answer is not None or
                                  self._withdrawal is not None or self._obstruction is not None or
                                  self._review_result is not None or self._near_verified is not None or
                                  edge_observation_ready() or has_fresh_first_leg_depth() or
                                  self._global_replan != seen_replan or
                                  self._raw_request != seen_raw or self._motion_review != seen_motion or
                                  (self._local_candidate is not None
                                                                  and self._local_candidate is not consumed) or
                                  (self._geometry is not None and self._geometry.revision>self._seen_map) or
                                  (self._input is not None and self._input.serial!=done), timeout=.05)
                if self._near_contact is not None and self.clock() >= self._near_contact.expires_at:
                    self._set_near_contact(None, "retention_elapsed")
                    ready = True
                edge_ready = edge_observation_ready()
                if edge_ready:
                    seen_edge, seen_near = self._latest, self._near_map
            if not ready:
                continue
            if edge_ready:
                self._renew_checked_edge(seen_edge, seen_near)
            # The candidate can arrive *during* wait_for, alongside a slow
            # history or solver result. Service one offer on this wakeup and
            # then process ordinary work even if more near frames arrived.
            offer_ready_first_leg()
            with self._cv:
                if self._stopped:
                    return
                data, geometry = self._input, self._geometry
                if self.error is not None:
                    self._fail_closed()
                    return
                if self._withdrawal is not None:
                    withdrawn, reason = self._withdrawal
                    self._publish(withdrawn, (), withdrawn.pose, reason, self.clock(), self._map_revision,
                                  restrict=True)
                    self._withdrawal = None
                if self._obstruction is not None:
                    scope, hit, at = self._obstruction
                    if (data is not None and data.scope == scope
                            and self.clock() < hit.expires_at and self._latest is not None
                            and (self._latest.segments or self._latest.orderly_hold)):
                        self._publish(data, (), at, "near_route_obstructed", self.clock(), self._map_revision,
                                      restrict=True)
                    self._obstruction = None
                if self._review_result is not None:
                    result, self._review_result = self._review_result, None
                    self._commit_stopped_remainder(result)
                near, self._near_verified = self._near_verified, None
                review_requested = self._raw_request != seen_raw or self._motion_review != seen_motion
                raw = self._raw_frame if review_requested else None
                stopped_view = False
                seen_raw, seen_motion = self._raw_request, self._motion_review
                motion_request = self._global_replan != seen_replan
                seen_replan = self._global_replan
                answer, self._answer = self._answer, None
                if answer is not None and answer.ready_at is not None:
                    self._trace_plan('detour_dequeued', answer.job.data, answer.job.geometry,
                                     mailbox_wait_ms=(self.clock()-answer.ready_at)*1000.)
                new_map = geometry is not None and geometry.revision>self._seen_map
                if new_map:
                    self._seen_map = geometry.revision
                self._cv.notify_all()
                if data is None:
                    continue
                new_input = data.serial!=done or motion_request
                done = data.serial
                if data.scope[1]!=self._physical_epoch or geometry is None:
                    if data.goal is not None:
                        self._trace_plan("waiting", data, reason="waiting_for_map")
                    continue
                current, fence, near_contact = self._latest, self._fence, self._near_contact
                others = tuple(r for r in self._offered if r is not current and r.revision >= self._executing
                               and self.moving_deadline(r) > self.clock())
                pose = self._measured_pose(data)
                if pose != data.pose:
                    data = replace(data, pose=pose)
                if review_requested and self._can_review_stopped(current, data, self.clock()):
                    fast = self._near_map
                    if fast is not None and (raw is None or fast.stamp > raw.stamp):
                        # The frontend already rasterized this capture. The same global
                        # owner can check it immediately while history fusion is busy.
                        until = min(data.goal.valid_until, fast.stamp + NEAR_DEPTH_MAX_AGE_S)
                        if until - self.clock() > MIN_MOVING_ROUTE_LEASE_S:
                            key = (current.revision, geometry.revision, fast.stamp, pose, until, seen_motion,
                                   raw.stamp if raw is not None else None, id(near_contact))
                            raw = None
                            if key != last_stopped_review:
                                last_stopped_review = key
                                raw, stopped_view = fast, True
            if raw is not None and current is not None:
                self._review_raw_frame(raw, data, (current,) if stopped_view else (current, *others),
                                       pose, stopped_view=stopped_view)
            if near is not None:
                self._review_raw_frame(near.frame, data, (near.route,), pose, near=near)
            if raw is not None or near is not None:
                with self._cv:
                    current, fence, near_contact = self._latest, self._fence, self._near_contact
            if authority != data.scope:
                authority = data.scope
                visited, episode = [], None
            # Restrict a still-live old route before invoking any detour search.
            if current and (current.segments or current.orderly_hold) and new_map:
                # A newly offered route may not be joinable. The wheel owner can
                # legitimately be completing an older route or a pending pair.
                # Until ACKed, fence all still-joinable alternatives on real conflict.
                prior_conflict = False
                for old in others:
                    old_rest = route_remainder(old, pose)
                    if old_rest is not None:
                        prior = replace(geometry,clearance=old.clearance_m)
                        if not _clear_prefix(prior, *old_rest)[1]:
                            if (prior.measured_grid is not None and self._edge_checked_since_gap(old)
                                    and _clear_prefix(prior.measured_history(), *old_rest)[1]):
                                continue  # same uncertainty, same verified edge and original deadline
                            prior_conflict = True
                            break
                        if geometry.observed:
                            with self._cv:
                                self._refresh_evidence(old, environment_until=geometry.stamp+MAP_VALID_S)
                rest = (route_remainder(current, pose) if self.clock() < self.moving_deadline(current)
                        or current.orderly_hold else None)
                if rest is None and prior_conflict:
                    with self._cv:
                        if (self._latest is current and self._scope == data.scope and self._withdrawal is None
                                and self._obstruction is None
                                and self._physical_epoch == data.scope[1]):
                            self._publish(data, (), data.pose, 'old_route_blocked', self.clock(),
                                          geometry.revision, restrict=True)
                            fence = self._fence
                if rest is not None:
                    start, legs = rest
                    updated = geometry.for_pose(start, current.clearance_m)
                    prefix, clear = _clear_prefix(updated, start, legs)
                    refresh = geometry.observed
                    if ((not clear or updated.clearance < current.clearance_m)
                            and updated.measured_grid is not None and self._edge_checked_since_gap(current)):
                        # A later fusion of the same old margin cannot withdraw or
                        # tighten a checked first edge. A newly measured hit still can.
                        actual = updated.measured_history().for_pose(start, current.clearance_m)
                        prefix, clear = _clear_prefix(actual, start, legs)
                        updated, refresh = actual, False
                    # Only narrow the tracking tolerance if the actual car
                    # can still join under that same corner-displacement bound.
                    if updated.clearance < current.clearance_m:
                        if route_remainder(replace(current,clearance_m=updated.clearance),pose) is None:
                            prefix, clear = (), False
                    if not clear or prior_conflict or updated.clearance < current.clearance_m:
                        with self._cv:
                            if (self._latest is current and self._scope == data.scope and self._withdrawal is None
                                and self._obstruction is None
                                    and self._physical_epoch == data.scope[1]):
                                self._publish(data, prefix, start, 'measured_route_limit',
                                              min(self.moving_deadline(current), geometry.stamp + MAP_VALID_S), geometry.revision, restrict=True,
                                              clearance=updated.clearance, speed_limit=current.speed_limit_rpm,
                                              basis=current)
                                fence = self._fence
                    elif refresh:
                        with self._cv:
                            if self._latest is current and self._geometry is geometry and self._obstruction is None:
                                self._refresh_evidence(current, environment_until=geometry.stamp+MAP_VALID_S)
            # Raw reviews and geometry checks run outside the ingress lock.
            # Plan against the latest pose, target and map after that work.
            with self._cv:
                latest = self._input
                if (latest is None or latest.scope != data.scope or self._physical_epoch != data.scope[1]
                        or self._withdrawal is not None or self._obstruction is not None):
                    continue
                new_input = new_input or latest.serial != data.serial or self._geometry is not geometry
                pose = self._measured_pose(latest)
                data = latest if pose == latest.pose else replace(latest, pose=pose)
                geometry, current, fence, near_contact = self._geometry, self._latest, self._fence, self._near_contact
            goal = data.goal
            token = (goal.identity,goal.seen_at) if goal and goal.mode=='explore' else None
            if token != episode:
                episode, visited = token, []
            if goal is None:
                if answer:
                    self._trace_plan("discarded", answer.job.data, answer.job.geometry,
                                     reason="target_unavailable")
                continue
            if answer is not None and answer.ready_at is not None:
                self._trace_plan('detour_review_started', answer.job.data, geometry,
                                 since_ready_ms=(self.clock()-answer.ready_at)*1000.)
            if answer and self._offer_reobserved_follow(answer):
                # Queue the new observation's tail in the same iteration.
                new_input = True
                answer = None
            if answer and answer.reason == 'wheel_gap_local_review':
                # No new measured collision. Leave the active edge in place while
                # the fresh depth worker checks the next local sweep and braking.
                self._trace_plan("waiting", answer.job.data, geometry, reason=answer.reason)
                self._near_ready.set()
                answer = None
            if answer:
                now = self.clock()
                job, legs, reason = answer.job, answer.legs, answer.reason
                destination = answer.destination
                same_goal = (job.data.generation == data.generation and job.data.scope==data.scope
                             and job.fence==fence)
                same_goal = same_goal and _same_destination(job.data.goal, goal, data.pose)
                if (same_goal and reason in ('search_heading', 'edge_alignment_heading')
                        and goal.mode in ('search', 'align') and job.data.pose != data.pose
                        and now < min(goal.valid_until, geometry.stamp + MAP_VALID_S)
                        and not self._joinable(job.data.pose, legs, data.pose, job.geometry.clearance)):
                    # Residual rotation can carry the axle outside a previously
                    # checked pivot. Keep the world heading and sweep a new pivot
                    # around the measured axle, including new views at publication.
                    job = replace(job, data=data, geometry=geometry.for_solve(data.pose, near_contact, now))
                    legs, reason, destination = _heading_route(goal, data.pose, job.geometry)
                    answer = _Answer(job, legs, reason, destination)
                extends_first = False
                if _route_has_newer_goal(current, job.data):
                    if same_goal and current.reason == 'global_first_leg' and legs:
                        # A target may have moved a little since the longer solve
                        # began. Compare both paths at the measured axle position.
                        full = replace(current, start=job.data.pose, segments=legs,
                                       clearance_m=job.geometry.clearance)
                        short_rest, full_rest = route_remainder(current, data.pose), route_remainder(full, data.pose)
                        extends_first = bool(short_rest and short_rest[1] and full_rest and full_rest[1]
                                             and _serves_first_edge(short_rest[1][0], full_rest[1][0],
                                                                    job.geometry.clearance))
                    same_goal = same_goal and extends_first
                # A completed path can use newer measured geometry only after a
                # full sweep validation below. The target keeps its actual age.
                recheckable = bool(legs) or reason == "following_distance"
                map_stamp = geometry.stamp if recheckable else job.geometry.stamp
                deadline = min(job.data.goal.valid_until, map_stamp+MAP_VALID_S)
                if same_goal and now < deadline:
                    clear = True
                    if job.geometry.revision != geometry.revision:
                        measured = replace(geometry,clearance=job.geometry.clearance)
                        if reason == "following_distance":
                            clear = measured.safe(job.data.pose, Segment(0., 0.))
                        else:
                            legs, clear = _clear_prefix(measured, job.data.pose, legs)
                        if not clear:
                            reason = 'measured_route_limit'
                    pending_path = GlobalRoute(*data.scope, 0, geometry.revision, job.data.pose, legs,
                                               deadline, reason=reason, clearance_m=job.geometry.clearance)
                    with self._checked_publication(
                            pending_path, data, fence, geometry, initial_contact=near_contact,
                            checked_windows=answer.checked_windows if answer.view_contact is None else (),
                            offer_first_leg=offer_ready_first_leg if legs else None,
                    ) as (blocked, reviewed, wheels):
                        latest = self._latest
                        contact = job.geometry.retained_contact
                        # A stale negative or truncated answer cannot reinstate
                        # a stop after its witness was cleared or replaced.
                        if (contact is not None and (not legs or reason in
                                ('measured_route_limit', 'search_sweep_blocked', 'edge_alignment_blocked'))
                                and (self._near_contact is not contact or self.clock() >= contact.expires_at)):
                            blocked = 'solve_contact_changed'
                        compatible = (not blocked and self.clock() < deadline and self._input.goal is not None
                                      and self.clock() < self._input.goal.valid_until
                                      and ((latest is current and extends_first)
                                           or not _route_has_newer_goal(latest, job.data))
                                      and _same_destination(job.data.goal, self._input.goal, self._input.pose))
                        if compatible:
                            deadline = min(deadline, self._input.goal.valid_until)
                            if pending_path.valid_until != deadline or pending_path.map_revision != reviewed.revision:
                                pending_path = replace(pending_path, valid_until=deadline, map_revision=reviewed.revision)
                            # A failed solve is not a withdrawal of a separate valid path.
                            old = self._latest
                            join_pose = self._measured_pose(self._input)
                            old_rest = (route_remainder(old, join_pose) if old and old.segments and
                                        self._route_within_wheel_margin(old, join_pose) and
                                        self.clock() < self.execution_deadline(old) else None)
                            live_path = old_rest is not None and bool(old_rest[1])
                            orderly_hold = clear and not legs and reason == "following_distance"
                            # A failed or partial attempt to reach B cannot fence unrelated A.
                            # Only the preceding sweep of A can produce an obstacle restriction.
                            terminal = reason in ("following_distance", "observation_position",
                                                  "search_heading_reached", "edge_alignment_reached")
                            restrict = not legs and not orderly_hold and (terminal or not live_path)
                            skip = None
                            if (live_path and (not legs and not terminal or answer.preliminary)):
                                skip = "kept_current_route"
                            elif (live_path and legs and _keeps_rolling_prefix(
                                    old, old_rest[1][0], self.execution_deadline(old), pending_path,
                                    self._input.goal, wheels, self.clock())):
                                skip = 'kept_rolling_prefix'
                            elif legs and not self._joinable(job.data.pose, legs, join_pose, job.geometry.clearance):
                                skip = "route_join_unavailable"
                            elif orderly_hold and _near_goal_legs(self._input.goal, join_pose):
                                skip = "arrival_no_longer_current"
                            elif legs and deadline-self.clock() <= MIN_MOVING_ROUTE_LEASE_S:
                                skip = "insufficient_route_lifetime"
                            publish_data = self._input if extends_first else job.data
                            if skip is None and _unsupported_follow_turn(publish_data.goal, job.data.pose, legs):
                                # The checked route lost its translating exit. A wheel retry
                                # on these identical inputs cannot restore the geometry.
                                skip = 'turn_has_no_checked_departure'
                            if skip is None and self._publish(
                                    publish_data, legs, job.data.pose, reason,
                                    deadline, reviewed.revision, restrict=restrict, clearance=job.geometry.clearance,
                                    checked_motion=wheels, pose_reference_at=min(job.geometry.stamp,
                                                                                 job.data.goal.evidence_at)) is False:
                                skip = 'wheel_join_changed'
                                new_input = True
                            if skip is None:
                                fence = self._fence
                                self._solve_latency.append(max(0., self.clock()-job.queued_at))
                                self._delivery_horizon = max(DETOUR_BUDGET_S, max(self._solve_latency)) + .05
                                if answer.preliminary and restrict:
                                    # The fenced prefix invalidated the old job. Continue
                                    # detouring from the newly checked map and fence.
                                    new_input = True
                            else:
                                details = {}
                                if skip in ("kept_current_route", "kept_rolling_prefix") and legs and self.trace is not None:
                                    # Serialize already checked geometry; do not re-run a sweep for logging.
                                    rest = old_rest[1][0]
                                    details = dict(retained_revision=old.revision, retained_reason=old.reason,
                                                   retained_first=(rest.distance, rest.angle),
                                                   retained_until=self.execution_deadline(old),
                                                   candidate_start=(job.data.pose.x, job.data.pose.y, job.data.pose.yaw),
                                                   candidate_first=(legs[0].distance, legs[0].angle),
                                                   candidate_until=deadline, candidate_reason=reason,
                                                   join_pose=(join_pose.x, join_pose.y, join_pose.yaw))
                                self._trace_plan("discarded", job.data, geometry, reason=skip, **details)
                                if skip == "route_join_unavailable" and job.data.pose != join_pose:
                                    data = replace(self._input, pose=join_pose)
                                    new_input = True
                            if destination is not None and not legs and reason=='observation_position':
                                if not any(math.dist(destination,prior)<.45 for prior in visited):
                                    visited.append(destination)
                                    visited = visited[-32:]
                                    new_input = True
                        else:
                            reason = blocked or "changed_before_publish"
                            self._trace_plan("discarded", job.data, geometry, reason=reason)
                            if reason == "first_leg_published_first":
                                new_input = True
                            if reason == "route_join_unavailable":
                                join_pose = self._measured_pose(self._input)
                                if job.data.pose != join_pose:
                                    data = replace(self._input, pose=join_pose)
                                    new_input = True
                else:
                    reason = ("superseded" if not same_goal else
                              "target_expired" if now >= job.data.goal.valid_until else "map_expired")
                    self._trace_plan("discarded", job.data, geometry, reason=reason)
            with self._cv:
                latest, current_map = self._input, self._geometry
                if (latest is None or latest.goal is None or current_map is None or latest.scope != data.scope
                        or latest.scope[1] != self._physical_epoch or self._stopped
                        or self._withdrawal is not None or self._obstruction is not None):
                    continue
                queue_solve = new_input or new_map or latest.serial != data.serial or current_map is not geometry
                if not (queue_solve or review_requested):
                    continue
                now = self.clock()
                pose = self._measured_pose(latest)
                data = latest if pose == latest.pose else replace(latest, pose=pose)
                goal = data.goal
                if now >= goal.valid_until:
                    self._trace_plan("waiting", data, current_map, reason="target_expired")
                    continue
                raw, fence, contact = self._raw_frame, self._fence, self._near_contact
            # Let the independent solver use the current observation while the
            # publisher checks live depth. A long raw sweep can outlast this
            # map or span several target updates. Publication still checks the
            # current person, evidence, restriction fence and measured wheels.
            if queue_solve and now < current_map.stamp + MAP_VALID_S:
                job_geometry = current_map.for_solve(data.pose, contact, now)
                with self._cv:
                    queued_at = self.clock()
                    if (self._input is latest and self._geometry is current_map and self._physical_epoch == data.scope[1]
                            and self._withdrawal is None and self._obstruction is None
                            and self._near_contact is contact and self._fence == fence
                            and queued_at < min(current_map.stamp + MAP_VALID_S, goal.valid_until)):
                        self._trace_plan("queued", data, job_geometry,
                                         replaced=self._job.data.serial if self._job else None)
                        self._job = _Job(data, job_geometry, fence, tuple(visited), queued_at)
                        self._cv.notify_all()
            elif now >= current_map.stamp + MAP_VALID_S:
                self._trace_plan("waiting", data, current_map, reason="map_expired")
            self._offer_direct_from_raw(data, current_map, raw, fence, offer_ready_first_leg)

    def _offer_answer(self, answer, timeout=0.):
        job = answer.job
        detour = (not answer.preliminary and len(answer.legs) >= 2 and not answer.legs[0].distance
                  and answer.legs[1].distance > 0. and answer.reason in ('follow_station', 'obstacle_detour'))
        offered_at = self.clock() if detour and self.trace is not None else None
        if answer.legs:
            with self._cv:
                if self._stopped or self._scope != job.data.scope or self._generation != job.data.generation:
                    return False
                now = self.clock()
                # When the axle is waiting and the person has already been seen
                # again, deliver the answer to the publication thread first.
                # An empty checked_windows makes it sweep any full fallback itself.
                views = () if self._has_reobserved_follow(answer, now) else self._publication_views(now)
            if views:
                path = GlobalRoute(*job.data.scope, 0, job.geometry.revision, job.data.pose, answer.legs,
                                   job.data.goal.valid_until, clearance_m=job.geometry.clearance)
                hit = pending_route_contact(path, job.data.pose, None, views, now)
                answer = replace(answer, checked_windows=views, view_contact=hit)
        with self._cv:
            def valid():
                return (not self._stopped and self._generation == job.data.generation
                        and self._scope == job.data.scope)
            if timeout > 0.:
                self._cv.wait_for(lambda: self._answer is None or not valid(), timeout=timeout)
            if self._answer is not None or not valid():
                return False
            if offered_at is not None:
                ready_at = self.clock()
                answer = replace(answer, ready_at=ready_at)
                self._trace_plan('detour_ready', job.data, job.geometry,
                                 before_mailbox_ms=(ready_at-offered_at)*1000.,
                                 checked_windows=len(answer.checked_windows))
            self._answer = answer
            self._cv.notify_all()
            return True

    def _solve_loop(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._stopped or
                                  (self._job is not None and self._answer is None))
                if self._stopped:
                    return
                job, self._job = self._job, None
                local = self._local_candidate
                motion = self._publication_motion(job.data, self.clock())
            if self.clock() >= job.data.goal.valid_until:
                self._trace_plan("discarded", job.data, job.geometry, reason="target_expired_before_solve")
                continue
            self._trace_plan("solve_started", job.data, job.geometry)
            started = self.clock()
            offered = False
            detour_until = None
            detour_status = None

            def offer_prefix(answer):
                nonlocal offered
                offered = self._offer_answer(_Answer(job, *answer, preliminary=True))
                if offered:
                    self._trace_plan("prefix_ready", job.data, job.geometry, reason=answer[1],
                                     segments=len(answer[0]), elapsed_ms=(self.clock()-started)*1000.)

            def interrupted():
                nonlocal detour_until, detour_status
                wall_now = time.perf_counter()
                if detour_until is None:
                    detour_until = wall_now+DETOUR_BUDGET_S
                if wall_now >= detour_until:
                    detour_status = "time_budget"
                    return True
                if self.clock() >= min(job.data.goal.valid_until, job.geometry.stamp+MAP_VALID_S):
                    detour_status = "evidence_expired"
                    return True
                with self._cv:
                    data = self._input
                    if (self._stopped or data is None or self._scope != job.data.scope
                            or self._generation != job.data.generation or self._fence != job.fence
                            or not _same_destination(job.data.goal, data.goal, data.pose)):
                        detour_status = "superseded"
                        return True
                return False

            candidate = local.for_job(job, self.clock()) if local is not None else None
            coast_yaw = (motion.yaw_rate * braking_horizon(motion.peak_rpm, motion.braking_rpm_s)
                         if motion is not None else 0.)
            answer = _solve(job.data.goal, job.data.pose, job.geometry, job.visited,
                            local_candidate=candidate, coast_yaw=coast_yaw,
                            publish_prefix=offer_prefix, interrupted=interrupted)
            self._trace_plan("solve_finished", job.data, job.geometry, reason=answer[1],
                             segments=len(answer[0]), elapsed_ms=(self.clock()-started)*1000.,
                             detour_interruption=detour_status)
            if offered and answer[1] == 'measured_route_limit':
                continue
            if detour_status is not None and answer[1] == 'no_reachable_route':
                continue
            timeout = 0. if detour_until is None else max(0., detour_until-time.perf_counter())
            if not self._offer_answer(_Answer(job, *answer), timeout):
                self._trace_plan("discarded", job.data, job.geometry, reason="solve_answer_not_queued")

    def close(self):
        with self._cv:
            self._stopped = True
            self._near_ready.set()
            self._cv.notify_all()
        for th in self._threads:
            th.join(timeout=2.)
