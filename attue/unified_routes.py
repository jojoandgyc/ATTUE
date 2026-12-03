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
from .evidence_map import indices
from .live_control import CONTROL_PERIOD_S
from .person_edge_history import PersonEdgeHistory
from .planner import Grid, Pose, Segment, body_box, swept_clear
from .spatial_frames import apply_planar, inverse_planar
from .swept_geometry import BRAKE_REACTION_S, MEASURED_BODY
from .unified_continuation import (
    NEAR_DEPTH_MAX_AGE_S, NearContact, RouteProgress, _occupied, bounded_local_segment, braking_within_leg, check_continuation, checked_leg_join,
    continuation_deadline, near_braking_contact, wheels_support_direction, PERSON_CONTACT_S, STATIC_CONTACT_S,
)
from .unified_execution import GlobalRoute, ROUTE_CLEARANCE_M, route_remainder, segment_join, segment_reached, tracking_body
from .unified_local import (braking_sweeps, check_current_leg, clear_braking_window, clear_outside_sweeps,
                            joins_checked_suffix, pending_route_contact, raw_supports_rolling_sweeps,
                            recheck_join_braking, review_committed_view, review_remaining_contacts, route_sweeps,
                            SweptCellProof, sweep_world_bounds)


TAU = 2. * math.pi
NO_PERSON = (1.e9, 1.e9)
MAP_VALID_S = 1.5
HISTORY_FUSION_INTERVAL_S = .20
MIN_MOVING_ROUTE_LEASE_S = BRAKE_REACTION_S + CONTROL_PERIOD_S
DETOUR_BUDGET_S = .12
MAX_PUBLICATION_PASSES = 4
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
    occupied_bounds: tuple | None = field(init=False, repr=False, compare=False, default=None)

    def prepare_contact_bounds(self):
        """At ingress, seal the bounds of every positive cell in this immutable snapshot."""
        if self.occupied_bounds is None:
            x, y, w, h = cv2.boundingRect(_occupied(self).view(np.uint8))
            object.__setattr__(self, 'occupied_bounds', (x, y, x+w, y+h) if w and h else ())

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
    def __init__(self, resolution, size=16.):
        self.static = HistoryMap(resolution, STATIC_CONTACT_S, size, conservative_free=False)
        self.dynamic = HistoryMap(resolution, PERSON_CONTACT_S, size, conservative_free=False)
        self.person_edges = PersonEdgeHistory(resolution, PERSON_CONTACT_S, STATIC_CONTACT_S)
        self.last_transient = -math.inf
        self.cancelled = None
        self.fusion_timings = None

    def fork(self):
        pending = copy(self)
        pending.static = self.static.fork()
        pending.dynamic = self.dynamic.fork()
        pending.person_edges = self.person_edges.fork()
        return pending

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
        layers = [(self.static, stable)]
        if frame.stamp-self.last_transient <= self.dynamic.ttl:
            occupied = np.where(hits, 1, np.where(cells >= 0, 0, -1)).astype(np.int8)
            layers.append((self.dynamic, occupied))
        HistoryMap.update_layers(frame.stamp, pose, layers, frame.origin, epoch, cancelled=cancelled,
                                 timings=self.fusion_timings)
        if cancelled is not None and cancelled():
            return None
        res = self.static.resolution
        world, origin = self.static.world_window(frame.stamp)
        if len(layers) > 1:
            transient_world, _ = self.dynamic.world_window(frame.stamp)
            world[transient_world==1] = 1
        depth, geom, mount = frame.edge_depth or (None, None, None)
        if self.fusion_timings is not None:
            started, cpu_started = time.perf_counter(), time.thread_time()
        samples = edges.points if edges is not None else None
        edge_points = self.person_edges.update(frame.stamp, epoch, pose, samples, depth=depth, geom=geom, mount=mount)
        if len(edge_points):
            row, col = indices(edge_points, origin, res, world.shape)
            world[row, col] = 1
        if self.fusion_timings is not None:
            self.fusion_timings.update(person_edge_cells=0 if edges is None else len(edges.cells),
                                       person_edge_voxels=len(edge_points),
                                       person_edge_cleared_by_depth=self.person_edges.cleared_count,
                                       person_edge_wall_ms=(time.perf_counter()-started)*1000.,
                                       person_edge_thread_cpu_ms=(time.thread_time()-cpu_started)*1000.)
        grid = _MeasuredGrid.from_cells(world == 1, res)
        world.setflags(write=False)
        return _Geometry(world, origin, res, grid, revision, frame.stamp,
                         observed=frame.has_depth_returns)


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
    """Keep the person in view on approach if the side station is still reachable afterwards."""
    if not ideal_prefix or ideal_prefix[0].distance <= .08 or len(alternate) < 2 or alternate[0].distance:
        return alternate
    def camera_error(at):
        x, y = apply_planar(inverse_planar((at.x, at.y, at.yaw)), goal.target_xy)
        return abs(math.atan2(y-goal.camera_xy[1], x-goal.camera_xy[0]))

    error = camera_error(pose)
    turned_error = camera_error(alternate[0].advance(pose))
    if error >= math.pi/2. or turned_error <= error:
        return alternate
    lead = bounded_local_segment(ideal_prefix[0])
    join = lead.advance(pose)
    if camera_error(join) >= turned_error or not geometry.safe(pose, lead):
        return alternate
    # Committing a clipped straight ahead of a wall can remove the room
    # needed to swing the vehicle's long front overhang. Verify the entire
    # connection from the new axle pose before changing the checked bypass.
    tail = _to_point(join, xy, heading, reverse=True, stop=.08, align=.08)
    return (lead, *tail) if _path_clear(geometry, join, tail) else alternate


def _heading_route(goal, pose, geometry):
    legs = _near_goal_legs(goal, pose)
    prefix, clear = _clear_prefix(geometry, pose, legs)
    if goal.mode == 'align':
        reason = 'blocked' if not clear else 'heading' if legs else 'reached'
        return prefix, f'edge_alignment_{reason}', None
    reason = 'sweep_blocked' if not clear else 'heading' if legs else 'heading_reached'
    return prefix, f'search_{reason}', None


def _solve(goal, pose, geometry, visited, *, publish_prefix=None, interrupted=None,
           local_candidate=None):
    geometry = geometry.for_pose(pose)
    if goal.mode == 'follow' and goal.evidence_kind == 'provisional_range':
        direct = _near_goal_legs(goal, pose)
        if not direct:
            return (), 'provisional_station_reached', None
        prefix, clear = _clear_prefix(geometry, pose, direct)
        if not prefix:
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
        if not geometry.safe(pose, Segment(0., 0.)):
            return (), 'measured_chassis_contact', None
        vx, vy = (g-t for g,t in zip(goal.station_xy,goal.target_xy))
        for delta in (.35,-.35,.7,-.7):
            c, s = math.cos(delta), math.sin(delta)
            xy = (goal.target_xy[0]+c*vx-s*vy, goal.target_xy[1]+s*vx+c*vy)
            candidates.append((xy,goal.heading+delta))
    best = ()
    # A different station on the same follow-distance ring may be reachable
    # directly. Check all those sweeps before spending time on a detour.
    ideal_prefix = ()
    for index, (xy, heading) in enumerate(candidates):
        legs = _to_point(pose, xy, heading, reverse=goal.mode=='follow',
                         stop=.08 if goal.mode=='follow' else .12,
                         align=.08 if goal.mode=='follow' else .09)
        if best:
            clear = _path_clear(geometry, pose, legs)
        else:
            best, clear = _clear_prefix(geometry, pose, legs)
        if index == 0:
            ideal_prefix = best
        if clear:
            if index and goal.mode == 'follow':
                legs = _approach_before_side_turn(geometry, pose, goal, ideal_prefix, legs, xy, heading)
            reason = ('following_distance' if not legs and goal.mode=='follow' else
                      'observation_position' if goal.mode=='explore' else 'follow_station')
            return legs, reason, xy if goal.mode=='explore' else None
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
            if _path_clear(geometry, join, tail):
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
        if detour and not interrupted():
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
    def sight(at):
        x, y = apply_planar(inverse_planar((at.x, at.y, at.yaw)), goal.target_xy)
        x -= goal.camera_xy[0]
        y -= goal.camera_xy[1]
        return abs(math.atan2(y, x)), math.hypot(x, y)
    # Fresh metric geometry gives both the camera bearing and desired range.
    # The validated curve must bring the range towards its setpoint and keep
    # the person facing the camera, including on a reversing curve.
    bearing, distance = sight(pose)
    if bearing >= math.pi / 2.:
        return False
    middle_bearing, middle_distance = sight(arc.advance(join, .5))
    end_bearing, end_distance = sight(end)
    _, desired_distance = sight(Pose(*goal.station_xy, goal.heading))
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
        if goal.evidence_kind == 'provisional_range' and legs:
            return (bounded_local_segment(legs[0]),)
        return legs
    if goal.mode in ('search', 'align'):
        turn = _wrapped(goal.heading-pose.yaw)
        return (Segment(0., turn),) if abs(turn) > .045 else ()
    # Exploration requires the global solver to select a reachable observation station.
    return ()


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


def _overlaps_follow_arc(route, goal, remaining, motion, candidate):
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
    short, long = sorted((remaining, upcoming), key=lambda arc: abs(arc.distance))
    return _serves_first_edge(short, long, clearance)


def _keeps_rolling_prefix(current, remaining, until, path, goal, motion, now):
    """Keep usable travel on a compatible follow arc when a later offer would brake now."""
    if (current.mode != 'follow' or current.reason not in ('global_first_leg', 'follow_station')
            or current.revision == current.restriction_revision or path.mode != 'follow'
            or path.reason != 'follow_station' or path.valid_until >= until or not remaining.distance
            or (path.speed_limit_rpm is not None and
                (current.speed_limit_rpm is None or path.speed_limit_rpm < current.speed_limit_rpm))
            or motion is None or motion.acknowledged_motion is None or motion.braking_rpm_s <= 0.
            or not _supports_remaining_route(current, goal, motion.pose)):
        return False
    peak = max(motion.peak_rpm, motion.acknowledged_motion[2])
    # Lease-limited wheel speed is deceleration times the time left after reaction.
    duration = path.valid_until - now
    brake_time = BRAKE_REACTION_S + peak / motion.braking_rpm_s
    if not 0. < duration < brake_time or until - now <= BRAKE_REACTION_S:
        return False
    # Both routes may already need to slow down. Dropping another control
    # period of usable braking time still makes a difference at the wheels.
    if until - path.valid_until < CONTROL_PERIOD_S:
        return False
    full = route_remainder(path, motion.pose)
    if (not full or not full[1] or not wheels_support_direction(motion, remaining)
            or not _serves_first_edge(remaining, full[1][0], min(current.clearance_m, path.clearance_m))):
        return False
    # The longer route still helps if this prefix will exhaust its travel
    # before that route expires. Account for the faster measured or ACKed pair.
    horizon = duration + brake_time
    speed = max(abs(motion.velocity), abs(motion.acknowledged_motion[0]))
    yaw_rate = max(abs(motion.yaw_rate), abs(motion.acknowledged_motion[1]))
    return (speed*horizon < abs(remaining.distance)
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


class UnifiedRoutePlanner:
    """Bounded map and solver mailboxes. Map restrictions outrank pending solves."""
    def __init__(self, on_route=None, *, clock=time.monotonic, trace=None):
        self.clock, self.on_route, self.trace = clock, on_route, trace
        self._cv = threading.Condition()
        self._motion_exchange = threading.Lock()
        self._near_ready = threading.Event()
        self._near_waiting_wheels = None
        self._global_replan = self._motion_review = self._raw_request = self._goal_generation = 0
        self._raw_frame = None
        self._delivery_horizon = DETOUR_BUDGET_S + .05
        self._requested_route = self._request_basis = None
        self._solve_latency = deque(maxlen=24)
        self._input = self._job = self._answer = self._latest = None
        self._serial = self._revision = self._map_revision = self._fence = self._generation = 0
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
        self._last_goal_input = self._withdrawal = self._obstruction = None
        self._route_evidence = {}
        self._review_job = self._review_result = None
        self._near_verified = None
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
            self._physical_epoch = epoch
            self._maps.clear()
            self._geometry = None
            self._map_stamp = -math.inf
            self._map_started_at = -math.inf
            self._raw_frame = self._near_map = self._local_candidate = self._obstruction = None
            self._route_evidence = {}
            self._near_verified = None
            self._review_job = self._review_result = None
            self._recent_near.clear()
            self._recent_raw.clear()
            self._near_contact = None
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
        self._withdrawn_at = -math.inf
        self._offered = []
        self._review_job = self._review_result = None
        self._key = self._latest = self._input = self._job = self._answer = None
        self._route_evidence = {}
        self._near_verified = None
        self._local_candidate = self._last_goal_input = None
        self._goal_generation += 1
        self._withdrawal = self._obstruction = None
        self._generation += 1
        return True

    def submit(self, goal, route_map, *, session_id, epoch, pose):
        scope = (session_id, tuple(epoch))
        pose = _pose(pose)
        if goal is not None and goal.epoch != scope[1]:
            return
        with self._cv:
            if self._stopped or not self._bind(scope):
                return
            previous = self._input
            if goal is not None and goal.evidence_at <= self._withdrawn_at:
                goal = None
            last = self._last_goal_input
            if last and goal and goal.identity == last.goal.identity and goal.evidence_at < last.goal.evidence_at:
                goal = last.goal
            if goal and (last is None or last.goal.identity != goal.identity):
                self._goal_generation += 1
            key = None if goal is None else goal.identity
            if key != self._key:
                self._key = key
                self._generation += 1
                self._job = self._answer = None
            if (previous is None or previous.goal!=goal or
                    math.hypot(pose.x-previous.pose.x,pose.y-previous.pose.y)>=.035 or
                    abs(_wrapped(pose.yaw-previous.pose.yaw))>=.04):
                self._serial += 1
                self._input = _Input(scope, self._serial, goal, pose, self._generation, self._goal_generation)
                if goal is not None:
                    self._last_goal_input = self._input
                    for route in self._offered:
                        self._refresh_evidence(route)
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
            self._review_job = self._review_result = None
            self._withdrawal = (data, reason)
            self._near_ready.set()
            self._cv.notify_all()
            if self._threads:
                self._cv.wait_for(lambda: self._withdrawal is None or self._stopped)

    def _publish(self, data, legs, start, reason, deadline, map_rev, *, restrict=False,
                 clearance=ROUTE_CLEARANCE_M, speed_limit=None, basis=None, remainder_of=None, environment_until=None,
                 checked_motion=_NO_MOTION_CHECK):
        revision = self._revision + 1
        fence = revision if restrict else self._fence
        prior, goal = self._latest, basis.source_goal if basis else data.goal
        if basis is not None:
            remainder_of = basis
        goal_generation = basis.goal_generation if basis else data.goal_generation
        cap = getattr(goal, 'cap', getattr(prior, 'source_cap', 0))
        stamp = getattr(goal, 'evidence_at', getattr(prior, 'source_stamp', 0.))
        identity = getattr(goal, 'identity', None)
        target_session = identity[0] if isinstance(identity,tuple) else getattr(prior,'target_session',0)
        route = GlobalRoute(*data.scope,revision,map_rev,start,legs,deadline,
                            getattr(goal,'mode','hold'),reason,fence,cap,stamp,target_session,
                            clearance,speed_limit, source_goal=goal, goal_generation=goal_generation)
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
                         self.execution_deadline(r) > self.clock()]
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

    def _refresh_evidence(self, route, *, environment_until=None):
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
        if _supports_remaining_route(route, data.goal, data.pose):
            deadline = max(deadline, min(depth_deadline, data.goal.valid_until))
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

    def _publication_motion(self, data, now):
        motion = self._motion
        if motion is not None and 0. <= now-motion.feedback_at <= .15:
            active = motion.route
            scope = motion.scope or ((active.session_id, active.epoch) if active else None)
            if scope == data.scope:
                return motion
        return None

    @contextmanager
    def _checked_publication(self, path, data, fence, checked_geometry, *, candidate=None, rolling_raw=None,
                             checked_windows=(), initial_contact=None, offer_first_leg=None):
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
            with self._cv:
                now = self.clock()
                if (self._stopped or self.error is not None or self._withdrawal or self._obstruction
                        or self._scope != data.scope or self._physical_epoch != data.scope[1]
                        or self._generation != data.generation or self._fence != fence):
                    yield 'authority_changed', None, None
                    return
                if now >= path.valid_until and (candidate is None
                        or self._new_first_leg_frame(candidate, self._input, now) is None):
                    yield 'publication_evidence_expired', None, None
                    return
                geometry, contact = self._geometry, self._near_contact
                near, raw = self._near_map, self._raw_frame
                motion = self._publication_motion(data, now)
                pose = motion.pose if motion is not None else self._input.pose
                views = self._publication_views(now)
            if contact is not initial_contact:
                self._trace_plan("deferred", data, geometry, reason="newer_contact_during_check")
                initial_contact = contact
            # At a confirmed standstill there is no braking arc. Review the
            # entire fixed first edge so a new pose can join anywhere on it.
            # Once the wheels move, their own remainder and braking sweeps apply.
            fixed_first_leg = candidate is not None and _confirmed_still(motion)
            sweep_pose = path.start if fixed_first_leg else pose
            rest = route_remainder(path, sweep_pose) if path.segments else None
            measured = replace(geometry, clearance=path.clearance_m) if geometry else None
            reason = None
            brakes = braking_sweeps(motion, now)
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
                elif motion is not candidate.motion and not braking_within_leg(motion, candidate.segment, join):
                    allowed, reason, _ = recheck_join_braking(
                        motion, rest[0], rest[1][0], candidate.frame, measured, now, clearance=path.clearance_m,
                        retained_contact=retained_contact, sources=tuple(view for view, _ in views))
                    if allowed:
                        reason = None
            changed_join = previous_sweep_pose is not None and sweep_pose != previous_sweep_pose
            if reason is None and rest and measured and (
                    ((geometry is not checked_geometry or changed_join) and not _path_clear(measured, *rest))
                    or any(not measured.safe(at, arc) for at, arc in brakes)):
                reason = 'history_obstructs_remainder'
            if reason is None and rest and retained_contact is not None and now < retained_contact.expires_at:
                if (retained_contact.blocks(*rest, path.clearance_m)
                        or any(retained_contact.blocks(at, (arc,), path.clearance_m) for at, arc in brakes)):
                    reason = 'near_obstacle_retained'
            if reason is None and rest:
                # Solver checks cover the entire original route. A different
                # join on a later pass can expose previously skipped sections.
                known = {(id(view), until) for view, until in checked_windows} if not changed_join else set()
                checked_views = tuple(view for view, until in views if (id(view), until) in known
                                      or (candidate is not None and view is candidate.frame))
                hit = pending_route_contact(path, sweep_pose, motion, views, now, checked=checked_views,
                                            checked_brakes=bool(attempt and motion is checked_motion))
                if hit is not None:
                    reason = 'new_depth_blocks_candidate'
            sweeps = route_sweeps(rest, brakes) if reason is None else ()
            if rolling_raw is not None and reason is None and not raw_supports_rolling_sweeps(
                    rolling_raw, sweeps, path.clearance_m):
                reason = 'full_depth_does_not_support_rolling_edge'
            bounds = sweep_world_bounds(sweeps, path.clearance_m)
            proof = SweptCellProof(sweeps, path.clearance_m) if attempt and sweeps else None
            reviewed_windows = {(id(view), until) for view, until in views}
            brake_window = None
            if (reason is None and candidate is None and rolling_raw is not None and len(path.segments) == 1
                    and measured is not None and motion is not None and motion.acknowledged_motion is not None
                    and motion.braking_rpm_s > 0. and not _same_motion(motion, self._motion)
                    and (contact is None or contact.expires_at <= now)):
                brake_window = clear_braking_window(motion, now, path.clearance_m, measured, rolling_raw, views)
            with self._cv:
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
                    same_views = len(delta) <= 4 and all(clear_outside_sweeps(view, bounds, 16384, proof) for view in delta)
                fresh = self._publication_motion(data, self.clock())
                # Timestamp-only wheel updates certify the same fixed sweeps.
                same_motion = _same_motion(motion, fresh)
                if (not same_motion and fixed_first_leg and reason is None and _confirmed_still(fresh)
                        and fresh.feedback_at >= motion.feedback_at):
                    same_motion = checked_leg_join(candidate.motion, fresh, candidate.start, candidate.segment,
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
                if (self._geometry is geometry and self._near_contact is contact
                        and same_views and same_motion
                        and (fresh is not None or latest.pose == pose)):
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
        if replan or stopped or changed:
            # Never let a busy map lock or the optional candidate checker block the motor.
            # The publication worker also inspects these counters once per control period.
            if self._cv.acquire(blocking=False):
                try:
                    self._cv.notify_all()
                finally:
                    self._cv.release()
        if replan or stopped or changed or retry_near:
            self._near_ready.set()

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
                            self._near_contact = pending_hit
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
                def check_active(*args, **fields):
                    return check_current_leg(*args, **fields, sources=sources)
                verified, _, hit = check_continuation(progress, active, progress.segment, progress.fraction,
                                                      frame, retained, now, retained_contact=retained_contact,
                                                      check_leg=check_active)
                blocks_active = hit is not None
                if verified is not None:
                    deadline = frame.stamp+NEAR_DEPTH_MAX_AGE_S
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
                        segment, reason, hit = check_current_leg(
                            progress, candidate_start, legs[0], frame, retained, now, clearance=clearance,
                            retained_contact=retained_contact, sources=sources)
                    deadline, _ = continuation_deadline(frame, progress, goal)
                    blocks_active = reason == "near_braking_obstructed"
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
                    self._near_contact = None
                    if self._obstruction is not None and self._obstruction[1] is cleared:
                        self._obstruction = None
                if hit is not None and now < hit.expires_at:
                    # An intervening depth hole cannot erase a measured cell.
                    # A newer explicit free observation can clear it.
                    if self._near_map is not frame and hit.cleared_by(self._near_map):
                        continue
                    if blocks_active or self._near_contact is None or now >= self._near_contact.expires_at:
                        self._near_contact = hit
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
                pending = _MapHistory(frame.resolution)
            else:
                pending = history.fork()
            pending.fusion_timings = {} if self.trace is not None else None
            pending.cancelled = lambda: self._stopped or self._physical_epoch!=epoch or self.clock()>=deadline
            geometry = pending.update(frame,epoch,revision)
            contact_cleared = (geometry is not None and previous_contact is not None
                               and previous_contact.cleared_by(frame))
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
                    if contact_cleared and self._near_contact is previous_contact:
                        self._near_contact = None
                        if self._obstruction is not None and self._obstruction[1] is previous_contact:
                            self._obstruction = None
                    self._map_revision = revision
                    self._geometry = geometry
                    self._trace_map("available", frame, epoch, revision=revision, **diagnostics)
                self._cv.notify_all()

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
            expired = now >= self.execution_deadline(route)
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
                    self._near_contact = hit
                    if state == "blocked" and route is not current and self._latest is current:
                        # A collision on an older, unacknowledged alternative cannot erase
                        # the current path if this cell is outside its checked remainder.
                        rest = route_remainder(current, pose)
                        if rest and not hit.blocks(*rest, current.clearance_m):
                            start, clipped = rest
                            route = current
                    reason = "measured_route_limit" if clipped else "near_route_obstructed"
                    deadline = self.execution_deadline(route) if clipped else self.clock()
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
                    self._near_contact = hit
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
                self._near_contact = result.blocker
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
            _, reserve = continuation_deadline(candidate.frame, motion, data.goal)
            return (candidate.deadline > deadline and deadline - now <= reserve + self._delivery_horizon
                    and _overlaps_follow_arc(current, data.goal, rest[1][0], motion, candidate))
        if now >= deadline:
            return True
        if motion.route is not current:
            return False
        # Extend a finite first edge before endpoint braking; refreshing its
        # timestamp alone cannot provide more drivable distance or turn angle.
        original, remaining = current.segments[0], rest[1][0]
        if abs(remaining.distance or remaining.angle) >= .7*abs(original.distance or original.angle):
            budget = motion.execution_budget
            if budget is None or not self._renewal_due(budget, deadline, now) or candidate.deadline < deadline:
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

    def _new_first_leg_frame(self, candidate, latest, now):
        """A later independently checked exposure for the same first-edge objective.

        The publisher must still sweep its own fixed curve and both braking arcs
        against this frame and all other current evidence before committing it.
        """
        newer = self._local_candidate
        if (newer is None or latest is None or latest.goal is None
                or newer.frame.stamp <= candidate.frame.stamp or now >= newer.deadline
                or newer.fence != candidate.fence or newer.data.scope != latest.scope
                or newer.data.generation != candidate.data.generation
                or self._near_map is not newer.frame and not any(f is newer.frame for f in self._recent_near)
                or not _same_destination(newer.data.goal, latest.goal, candidate.start)
                or not _same_destination(candidate.data.goal, latest.goal, candidate.start)):
            return None
        return newer.frame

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
        queue_ms = (started-candidate.ready_at)*1000. if candidate.ready_at is not None else None

        def deferred(reason):
            self._trace_plan('first_leg_deferred', candidate.data, candidate.geometry,
                             source_cap=candidate.frame.cap, reason=reason, candidate_queue_ms=queue_ms,
                             publication_wall_ms=(self.clock()-started)*1000.)

        with self._cv:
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
            frame = candidate.frame
            if self._near_map is not frame and not any(view is frame for view in self._recent_near):
                return
            legs = _near_goal_legs(data.goal, candidate.start)
            leg = candidate.segment
            if not legs or not _serves_first_edge(leg, legs[0], candidate.clearance):
                deferred('goal_direction_changed')
                return
            deadline, reserve = continuation_deadline(frame, motion, data.goal)
            rolling_raw = None
            if deadline-now <= reserve:
                until = self._rolling_raw_until(candidate, current, data.goal, motion,
                                                self._geometry, self._raw_frame, now)
                if until > deadline:
                    rolling_raw = self._raw_frame
                    deadline = min(until, data.goal.valid_until)
            effective = replace(candidate, deadline=deadline) if rolling_raw is not None else candidate
            if not self._needs_first_leg(current, data, motion, effective, now):
                return
            if deadline-now <= reserve:
                deferred('insufficient_braking_time')
                return
        proposed = GlobalRoute(*data.scope, 0, self._map_revision, candidate.start, (leg,), deadline,
                               clearance_m=candidate.clearance)
        # When relying on a full raster for time, verify its coverage on the
        # moving sweeps and check for conflicting historical obstacles as well.
        checked_geometry = None if rolling_raw is not None else candidate.geometry
        with self._checked_publication(proposed, data, candidate.fence, checked_geometry, candidate=candidate,
                                       rolling_raw=rolling_raw, initial_contact=candidate.contact) as (reason, geometry, fresh):
            if reason:
                deferred(reason)
                return
            latest, now = self._input, self.clock()
            if self._latest is not current or latest.goal is None or fresh is None:
                deferred('authority_changed')
                return
            desired = _near_goal_legs(latest.goal, candidate.start)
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
            if deadline-now <= reserve:
                # The publication sweep covered every newer retained view, or
                # proved its occupied cells disjoint at the locked commit. An
                # expired first sighting needn't discard that independent check.
                renewed = self._new_first_leg_frame(candidate, latest, now)
                if renewed is not None:
                    frame = renewed
                    deadline, reserve = continuation_deadline(frame, fresh, latest.goal)
            environment_until = frame.stamp + NEAR_DEPTH_MAX_AGE_S
            if rolling_raw is not None:
                until = self._rolling_raw_until(candidate, current, latest.goal, fresh, geometry, rolling_raw, now)
                environment_until = max(environment_until, until)
                deadline = min(environment_until, latest.goal.valid_until)
            if deadline-now <= reserve:
                deferred('insufficient_braking_time')
                return
            if (current is not None and current.reason != 'global_first_leg'
                    and not self._needs_first_leg(current, latest, fresh, replace(candidate, deadline=deadline), now)):
                deferred('current_route_renewed')
                return
            published = self._publish(latest, (leg,), candidate.start, 'global_first_leg', deadline, self._map_revision,
                                      clearance=candidate.clearance, environment_until=environment_until,
                                      checked_motion=fresh)
            if published is False:
                deferred('wheel_join_changed')
                return
            self._trace_plan('first_leg_published', latest, geometry, source_cap=frame.cap,
                             candidate_source_cap=candidate.frame.cap, candidate_queue_ms=queue_ms,
                             publication_wall_ms=(self.clock()-started)*1000.,
                             route_revision=self._revision, available_ms=(deadline-now)*1000.,
                             full_depth_cap=(rolling_raw.cap if environment_until > frame.stamp+NEAR_DEPTH_MAX_AGE_S
                                             else None))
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
            if current and current.segments and _supports_remaining_route(current, goal, pose):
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
        clearance = history.for_pose(pose).clearance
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
            if (current and current.segments and self.execution_deadline(current) > deadline
                    and _supports_remaining_route(current, latest.goal, fresh.pose)):
                old_rest, offered_rest = route_remainder(current, fresh.pose), route_remainder(path, fresh.pose)
                if (old_rest and old_rest[1] and offered_rest and offered_rest[1]
                        and _serves_first_edge(offered_rest[1][0], old_rest[1][0],
                                               min(current.clearance_m, clearance))):
                    return
            # Keep any explicit speed limit on the currently offered route.
            speed_limit = current.speed_limit_rpm if current is not None else None
            if self._publish(latest, legs, pose, reason, deadline, self._map_revision,
                             clearance=clearance, environment_until=raw.stamp + MAP_VALID_S,
                             speed_limit=speed_limit, checked_motion=fresh):
                self._trace_plan('direct_route_from_raw', latest, reviewed, source_cap=raw.cap,
                                 route_revision=self._revision, available_ms=(deadline-now)*1000.)

    def _map_loop(self):
        visited, episode, authority = [], None, None
        done = -1
        seen_replan = seen_raw = seen_motion = 0
        last_stopped_review = None
        consumed = None

        def offer_ready_first_leg():
            nonlocal consumed
            candidate = self._local_candidate
            if candidate is not None and candidate is not consumed:
                consumed = candidate
                return self._offer_first_leg(candidate)
            return False

        while True:
            with self._cv:
                ready = self._cv.wait_for(lambda: self._stopped or self.error is not None or self._answer is not None or
                                  self._withdrawal is not None or self._obstruction is not None or
                                  self._review_result is not None or self._near_verified is not None or
                                  self._global_replan != seen_replan or
                                  self._raw_request != seen_raw or self._motion_review != seen_motion or
                                  (self._local_candidate is not None
                                                                  and self._local_candidate is not consumed) or
                                  (self._geometry is not None and self._geometry.revision>self._seen_map) or
                                  (self._input is not None and self._input.serial!=done), timeout=.05)
            if not ready:
                continue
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
                               and self.execution_deadline(r) > self.clock())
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
                            prior_conflict = True
                            break
                        if geometry.observed:
                            with self._cv:
                                self._refresh_evidence(old, environment_until=geometry.stamp+MAP_VALID_S)
                rest = (route_remainder(current, pose) if self.clock() < self.execution_deadline(current)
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
                                              self.execution_deadline(current), geometry.revision, restrict=True,
                                              clearance=updated.clearance, speed_limit=current.speed_limit_rpm,
                                              basis=current)
                                fence = self._fence
                    elif geometry.observed:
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
            if answer and self._offer_reobserved_follow(answer):
                # Queue the new observation's tail in the same iteration.
                new_input = True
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
                    job = replace(job, data=data, geometry=geometry.for_pose(data.pose))
                    legs, reason, destination = _heading_route(goal, data.pose, job.geometry)
                    answer = _Answer(job, legs, reason, destination)
                extends_first = False
                if current and current.source_stamp > job.data.goal.evidence_at:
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
                        compatible = (not blocked and self.clock() < deadline and self._input.goal is not None
                                      and self.clock() < self._input.goal.valid_until
                                      and (latest is None or (latest is current and extends_first)
                                           or latest.source_stamp <= job.data.goal.evidence_at)
                                      and _same_destination(job.data.goal, self._input.goal, self._input.pose))
                        if compatible:
                            deadline = min(deadline, self._input.goal.valid_until)
                            # A failed solve is not a withdrawal of a separate valid path.
                            old = self._latest
                            join_pose = self._measured_pose(self._input)
                            old_rest = (route_remainder(old, join_pose) if old and old.segments and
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
                            if skip is None and self._publish(
                                    self._input if extends_first else job.data, legs, job.data.pose, reason,
                                    deadline, reviewed.revision, restrict=restrict, clearance=job.geometry.clearance,
                                    checked_motion=wheels) is False:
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
                raw, fence = self._raw_frame, self._fence
            self._offer_direct_from_raw(data, current_map, raw, fence, offer_ready_first_leg)
            if self.clock() >= current_map.stamp + MAP_VALID_S:
                self._trace_plan("waiting", data, current_map, reason="map_expired")
                continue
            if not queue_solve:
                continue
            job_geometry = current_map.for_pose(data.pose)
            with self._cv:
                if (self._input is latest and self._geometry is current_map and self._physical_epoch == data.scope[1]
                        and self._withdrawal is None and self._obstruction is None):
                    self._trace_plan("queued", data, job_geometry,
                                     replaced=self._job.data.serial if self._job else None)
                    self._job = _Job(data,job_geometry,self._fence,tuple(visited),self.clock())
                    self._cv.notify_all()

    def _offer_answer(self, answer, timeout=0.):
        job = answer.job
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
            answer = _solve(job.data.goal, job.data.pose, job.geometry, job.visited,
                            local_candidate=candidate, publish_prefix=offer_prefix, interrupted=interrupted)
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
