"""Global search waypoints from a consistent, observed occupancy snapshot.

Run this in the background. A result carries geometry only. Its caller owns
map revision, target identity, search episode, data age and local admission.
"""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
import math

import numpy as np

from attue.planner import (
    Action, DIRECTIONS, Grid, Plan, Pose, Segment, STEP_ANGLE, body_box,
    pose_clear, primitives, swept_clear,
)


# Waypoint planning has no synthetic person at the goal. Real people in
# the current observation must already be included in occupied cells.
_OUTSIDE_POINT = (-1., -1.)


@dataclass(frozen=True)
class SearchRoute:
    status: str
    kind: str | None
    poses: tuple
    goal_xy: tuple | None
    frontier_xy: tuple | None
    expanded: int


@dataclass(frozen=True)
class _Goal:
    xy: tuple
    yaw: float | None = None
    frontier: tuple | None = None
    penalty: float = 0.


def _guide_costs(grid, cells, goals):
    """Coarse navigation distances used only to order fine-grid search."""
    stride = max(1, round(.20 / grid.resolution))
    size = stride * grid.resolution
    rows, cols = cells.shape
    padding = ((0, (-rows) % stride), (0, (-cols) % stride))
    observed = np.pad(cells == 0, padding, constant_values=False)
    free = observed.reshape(observed.shape[0] // stride, stride,
                            observed.shape[1] // stride, stride).any(axis=(1, 3))
    height, width = free.shape
    blocked = np.pad(~free, 1, constant_values=True)
    wall = (blocked[1:-1, 2:] | blocked[1:-1, :-2]
            | blocked[2:, 1:-1] | blocked[:-2, 1:-1])
    costs = np.full(free.shape, np.inf)
    edges = ((1, 0), (0, 1), (-1, 0), (0, -1),
             (1, 1), (-1, 1), (-1, -1), (1, -1))
    pending = []
    for goal in goals:
        x, y = (math.floor(value / size) for value in goal.xy)
        if 0 <= y < height and 0 <= x < width and free[y, x] and goal.penalty < costs[y, x]:
            costs[y, x] = goal.penalty
            heappush(pending, (goal.penalty, x, y))

    while pending:
        cost, x, y = heappop(pending)
        if cost != costs[y, x]:
            continue
        for dx, dy in edges:
            nx, ny = x + dx, y + dy
            if not (0 <= ny < height and 0 <= nx < width and free[ny, nx]):
                continue
            if dx and dy and not (free[y, nx] and free[ny, x]):
                continue
            candidate = cost + size * math.hypot(dx, dy) * (1.25 if wall[ny, nx] else 1.)
            if candidate < costs[ny, nx]:
                costs[ny, nx] = candidate
                heappush(pending, (candidate, nx, ny))
    return costs, size


def _path(grid, start, goals, body, limit, cells, allow_prefix):
    """Bounded search with fine-grid checks on every driving segment."""
    resolution = grid.resolution
    tolerance = resolution * .8
    ct, st = math.cos(start.yaw), math.sin(start.yaw)
    moves = []
    for heading, (dx, dy) in enumerate(DIRECTIONS):
        actions = list(primitives(heading, resolution))
        unit_length = math.hypot(dx, dy) * resolution
        for length in (.20, .40, .65):
            count_cells = round(length / unit_length)
            if count_cells > 1:
                actions.append(Action("straight", (Segment(unit_length * count_cells, 0.),),
                                      dx * count_cells, dy * count_cells, 0))
        moves.append(actions)
    guide, guide_size = _guide_costs(grid, cells, goals)
    tickets = count()

    def estimate(pose):
        distances = []
        for goal in goals:
            distance = max(0., math.dist((pose.x, pose.y), goal.xy) - tolerance)
            turn = (abs(math.remainder(pose.yaw - goal.yaw, 2 * math.pi))
                    if goal.yaw is not None else 0.)
            distances.append(distance + goal.penalty + .25 * body.radius * turn)
        direct = min(distances)
        x, y = math.floor(pose.x / guide_size), math.floor(pose.y / guide_size)
        if 0 <= y < guide.shape[0] and 0 <= x < guide.shape[1] and math.isfinite(guide[y, x]):
            return direct + 1.8 * max(0., guide[y, x] - direct)
        return direct

    first = (0, 0, 0)
    queue = [(estimate(start), next(tickets), 0., first, start)]
    costs, parents = {first: 0.}, {}
    expanded = 0
    best = None
    partial = None
    initial_estimate = estimate(start)
    allow_partial = allow_prefix and len(goals) == 1 and goals[0].yaw is None
    while queue:
        priority, _, cost, state, pose = heappop(queue)
        if cost != costs[state]:
            continue
        if best is not None and priority >= best[0] - 1e-9:
            break
        for goal in goals:
            aligned = goal.yaw is None or abs(math.remainder(pose.yaw - goal.yaw, 2*math.pi)) <= STEP_ANGLE/2 + 1e-9
            if aligned and math.dist((pose.x, pose.y), goal.xy) <= tolerance:
                total = cost + goal.penalty
                if best is None or total < best[0]:
                    best = total, state, goal
        if allow_partial and math.hypot(pose.x - start.x, pose.y - start.y) > .5:
            score = estimate(pose)
            if score < initial_estimate - .3 and (partial is None or score < partial[0]):
                partial = score, state, _Goal((pose.x, pose.y))
        if expanded == limit:
            break
        expanded += 1
        i, j, h = state
        for action in moves[h]:
            dest = i + action.dx, j + action.dy, (h + action.dh) % 8
            turn = abs(action.dh) * STEP_ANGLE
            candidate = cost + action.length + turn * (body.radius*.75 if action.length == 0 else .04)
            if candidate >= costs.get(dest, math.inf) - 1e-9:
                continue
            x, y = start.x + resolution*(dest[0]*ct - dest[1]*st), start.y + resolution*(dest[0]*st + dest[1]*ct)
            end = Pose(x, y, start.yaw + dest[2]*STEP_ANGLE)
            if not pose_clear(grid, end, body, _OUTSIDE_POINT, 0.):
                continue
            piece_start = pose
            for segment in action.segments:
                if not swept_clear(grid, piece_start, segment, body, _OUTSIDE_POINT, 0.):
                    break
                piece_start = segment.advance(piece_start)
            else:
                parents[dest] = state, action
                costs[dest] = candidate
                heappush(queue, (candidate + estimate(end), next(tickets), candidate, dest, end))

    status = "found"
    if best is None:
        if partial is None or expanded != limit:
            return ("search_limit" if expanded == limit else "unreachable"), (), None, expanded
        best = partial
        status = "partial_route"
    _, state, goal = best
    actions = []
    while state != first:
        state, action = parents[state]
        actions.append(action)
    poses = tuple(Plan("found", start, tuple(reversed(actions)), expanded).sample())
    return (status if actions else "at_goal"), poses, goal, expanded


def _frontier_goals(grid, cells, start, target, body, visited, limit):
    """Place chassis observation goals on the observed side of unknown edges."""
    resolution = grid.resolution
    setback = math.ceil(body.front/resolution) + 2
    rows, cols = cells.shape
    free = cells == 0
    unknown = cells == -1
    options = []
    for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        rr, cc = np.indices((rows, cols), dtype=np.int32)
        adj_r, adj_c = rr + dy, cc + dx
        view_r, view_c = rr - dy*setback, cc - dx*setback
        valid = ((adj_r >= 0) & (adj_r < rows) & (adj_c >= 0) & (adj_c < cols)
                 & (view_r >= 0) & (view_r < rows) & (view_c >= 0) & (view_c < cols))
        r, c = np.nonzero(free & valid)
        has_unknown = unknown[r + dy, c + dx]
        r, c = r[has_unknown], c[has_unknown]
        vr, vc = r - dy*setback, c - dx*setback
        valid = free[vr, vc]
        yaw = math.atan2(dy, dx)
        for row, col, view_r, view_c in zip(r[valid], c[valid], vr[valid], vc[valid]):
            xy = (float(view_c + .5)*resolution, float(view_r + .5)*resolution)
            if any(math.dist(xy, old) < max(.45, 2*resolution) for old in visited):
                continue
            front = (float(col + .5)*resolution, float(row + .5)*resolution)
            score = .6*math.dist(front, target) + math.hypot(xy[0] - start.x, xy[1] - start.y)
            options.append((score, xy, yaw, front))
    selected = []
    for _, xy, yaw, front in sorted(options):
        if any(abs(math.remainder(yaw - goal.yaw, 2*math.pi)) < 1e-9
               and math.dist(front, goal.frontier) < max(.40, 2*resolution) for goal in selected):
            continue
        if not pose_clear(grid, Pose(*xy, yaw), body, _OUTSIDE_POINT, 0.):
            continue
        if not grid.visible(Pose(*xy, yaw), front, 0.):
            continue
        selected.append(_Goal(xy, yaw, front, .6*math.dist(front, target)))
        if len(selected) == limit:
            break
    return tuple(selected)


def select_route(cells, origin_xy, resolution, start, target_xy, body, *, visited=(),
                 search_frontiers=True, prefer_last_seen=True, known_current_body=False,
                 max_expansions=3000, frontier_candidates=16, allow_prefix=False):
    """Return verified geometry to last seen position, then to a frontier.

    Coordinates use metres and CCW radians in the caller's global map. A
    caller may mark only entirely enclosed cells in the actually occupied
    starting footprint as clear. The returned goal is a place to observe
    from and cannot authorize crossing unknown space.
    """
    grid = Grid.from_cells(cells, resolution)
    sx, sy, heading = map(float, start)
    tx, ty = map(float, target_xy)
    ox, oy = map(float, origin_xy)
    unmap = lambda xy: (xy[0] - ox, xy[1] - oy)
    pos = Pose(sx - ox, sy - oy, heading)
    target = unmap((tx, ty))
    visited = tuple(unmap(pair) for pair in visited)
    if (not all(map(math.isfinite, (sx, sy, heading, tx, ty, ox, oy, *(n for p in visited for n in p))))
            or not isinstance(max_expansions, int) or max_expansions < 1
            or not isinstance(frontier_candidates, int) or frontier_candidates < 1):
        raise ValueError("invalid coordinates or search budget")
    source = np.asarray(cells)
    if known_current_body:
        contacts = tuple(grid.box_contacts(*body_box(pos, body)))
        if all(kind == "unknown_inside" for kind, _, _ in contacts) and contacts:
            adjusted = source.copy()
            for _, row, col in contacts:
                adjusted[row, col] = 0
            grid = Grid.from_cells(adjusted, resolution)
    if not pose_clear(grid, pos, body, _OUTSIDE_POINT, 0.):
        return SearchRoute("start_blocked", None, (), None, None, 0)

    def result(status, kind, path, goal, expanded):
        world = tuple((p.x+ox, p.y+oy, p.yaw) for p in path)
        point = lambda q: (q[0]+ox, q[1]+oy) if q is not None else None
        return SearchRoute(status, kind, world, point(goal.xy), point(goal.frontier), expanded)

    spent = 0
    last_status = "unreachable"
    col, row = (math.floor(x/resolution) for x in target)
    if prefer_last_seen and 0 <= row < grid.height and 0 <= col < grid.width and source[row, col] == 0:
        limit = max_expansions
        last_status, path, goal, spent = _path(grid, pos, (_Goal(target),), body, limit, source, allow_prefix)
        if goal:
            return result(last_status, "last_seen", path, goal, spent)
    if search_frontiers and spent < max_expansions:
        goals = _frontier_goals(grid, source, pos, target, body, visited, frontier_candidates)
        if goals:
            status, path, goal, expanded = _path(grid, pos, goals, body, max_expansions-spent, source, False)
            if goal:
                return result(status, "frontier", path, goal, expanded + spent)
            if last_status != "search_limit":
                last_status = status
            spent += expanded
    return SearchRoute(last_status, None, (), None, None, spent)
