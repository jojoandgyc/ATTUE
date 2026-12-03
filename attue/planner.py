"""Offline differential-drive state lattice. Distances are metres and yaw is CCW radians.

Each search state is an integer offset from the *actual start pose* and one of
eight headings. Straight/arc tangencies terminate on that lattice without
snapping any physical pose. Static occupancy and the tracked person's disk are
separate layers. No motor, sensor or timing API is used here.
"""
from bisect import bisect_left
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
import math


_OCCUPANCY_ASCII = bytes.maketrans(b"\xff\x00\x01", b"?.#")
STEP_ANGLE = math.pi / 4
DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class Footprint:
    """Measured distances from the midpoint between drive wheels to each edge."""
    front: float
    rear: float
    width: float

    def __post_init__(self):
        if (not all(map(math.isfinite, (self.front, self.rear, self.width)))
                or min(self.front, self.rear) < 0 or self.front + self.rear <= 0 or self.width <= 0):
            raise ValueError("require nonnegative axle offsets, positive length and positive width")

    @property
    def radius(self):
        return math.hypot(max(self.front, self.rear), self.width / 2)


@dataclass(frozen=True)
class Segment:
    distance: float
    angle: float

    def advance(self, pose, fraction=1.0):
        turn = self.angle * fraction
        middle = pose.yaw + turn / 2
        chord = self.distance * fraction
        if abs(turn) > 1e-12:
            chord *= math.sin(turn / 2) / (turn / 2)
        return Pose(pose.x + chord * math.cos(middle), pose.y + chord * math.sin(middle),
                    pose.yaw + turn)


@dataclass(frozen=True)
class Action:
    kind: str
    segments: tuple
    dx: int
    dy: int
    dh: int

    @property
    def length(self):
        return sum(s.distance for s in self.segments)


@dataclass
class Plan:
    status: str
    start: Pose
    actions: tuple
    expanded: int

    def sample(self, spacing=.04):
        if not math.isfinite(spacing) or spacing <= 0:
            raise ValueError("spacing must be positive")
        pose = self.start
        yield pose
        for action in self.actions:
            for s in action.segments:
                n = max(1, math.ceil(s.distance / spacing), math.ceil(abs(s.angle) / .08))
                for j in range(1, n + 1):
                    yield s.advance(pose, j / n)
                pose = s.advance(pose)


class Grid:
    """Immutable rows in increasing y. '.' observed free, '#' occupied, '?' unknown."""
    def __init__(self, rows, resolution):
        self.rows = tuple(rows)
        if not self.rows or not self.rows[0] or not math.isfinite(resolution) or resolution <= 0:
            raise ValueError("expected a nonempty metric grid")
        self.width, self.height = len(self.rows[0]), len(self.rows)
        if any(len(row) != self.width or set(row) - set(".#?") for row in self.rows):
            raise ValueError("inconsistent grid or invalid cell")
        self.resolution = resolution
        self.blocked = tuple(tuple(i for i, c in enumerate(row) if c != ".") for row in self.rows)

    @classmethod
    def from_cells(cls, cells, resolution):
        """Snapshot a numeric grid[y,x]: -1 unknown, 0 free, 1 occupied."""
        import numpy as np

        a = np.asarray(cells)
        if a.ndim != 2 or not a.size or not math.isfinite(resolution) or resolution <= 0:
            raise ValueError("expected a nonempty metric grid")
        if a.dtype.kind in "iub":
            valid = a.min() >= -1 and a.max() <= 1
        elif a.dtype.kind == "f":
            valid = np.all((a == -1) | (a == 0) | (a == 1))
        else:
            valid = False
        if not valid:
            raise ValueError("grid accepts only -1, 0 and 1")

        cells8 = a.astype(np.int8, copy=False)
        height, width = cells8.shape
        chars = cells8.tobytes().translate(_OCCUPANCY_ASCII).decode("ascii")
        counts = np.count_nonzero(cells8, axis=1)
        full = tuple(range(width))
        blocked = []
        for y, count in enumerate(counts.tolist()):
            if count == width:
                blocked.append(full)
            elif count:
                blocked.append(tuple(np.flatnonzero(cells8[y]).tolist()))
            else:
                blocked.append(())
        grid = cls.__new__(cls)
        grid.rows = tuple(chars[i:i+width] for i in range(0, len(chars), width))
        grid.blocked = tuple(blocked)
        grid.height, grid.width, grid.resolution = height, width, resolution
        return grid

    def box_contacts(self, x, y, yaw, half_length, half_width):
        """Yield (kind, row, column); test whole cell squares including edge contact."""
        c, s = math.cos(yaw), math.sin(yaw)
        ca, sa = abs(c), abs(s)
        rx, ry = ca * half_length + sa * half_width, sa * half_length + ca * half_width
        res = self.resolution
        tol = 1e-10
        gap = min(x-rx, y-ry, self.width*res-x-rx, self.height*res-y-ry)
        if gap <= tol:
            yield ("outside_map" if gap < -tol else "map_edge_contact", None, None)
        ix0 = max(0, math.floor((x-rx-tol)/res))
        ix1 = min(self.width-1, math.floor((x+rx+tol)/res))
        iy0 = max(0, math.floor((y-ry-tol)/res))
        iy1 = min(self.height-1, math.floor((y+ry+tol)/res))
        projection = res * .5 * (ca + sa)
        for iy in range(iy0, iy1+1):
            xs = self.blocked[iy]
            idx = bisect_left(xs, ix0)
            dy = (iy+.5)*res-y
            while idx < len(xs) and xs[idx] <= ix1:
                dx = (xs[idx]+.5)*res-x
                u, v = abs(c*dx+s*dy), abs(-s*dx+c*dy)
                if u <= half_length+projection+tol and v <= half_width+projection+tol:
                    if self.rows[iy][xs[idx]] == "#":
                        kind = "occupied"
                    elif u+projection <= half_length+tol and v+projection <= half_width+tol:
                        kind = "unknown_inside"
                    else:
                        kind = "unknown_boundary"
                    yield kind, iy, xs[idx]
                idx += 1

    def box_clear(self, x, y, yaw, half_length, half_width):
        return next(self.box_contacts(x, y, yaw, half_length, half_width), None) is None

    def visible(self, pose, target, person_radius):
        dx, dy = target[0]-pose.x, target[1]-pose.y
        yaw = math.atan2(dy, dx)
        half_length = max(0., math.hypot(dx, dy) - person_radius) / 2
        return self.box_clear(pose.x+half_length*math.cos(yaw), pose.y+half_length*math.sin(yaw),
                              yaw, half_length, 0.)


def primitives(heading, resolution):
    x, y = DIRECTIONS[heading]
    result = [Action("straight", (Segment(math.hypot(x,y)*resolution, 0.),), x, y, 0)]
    for sign, side in ((1, "left"), (-1, "right")):
        nx, ny = DIRECTIONS[(heading+sign) % 8]
        angle = sign*STEP_ANGLE
        result.append(Action("pivot_"+side, (Segment(0., angle),), 0, 0, sign))
        small = max(1, round(.20 / resolution))
        for scale, label in ((small, "tight"), (2*small, "wide")):
            enter, leave = (scale*resolution*math.hypot(*v) for v in ((x,y),(nx,ny)))
            trim = min(enter, leave)
            radius = trim / math.tan(STEP_ANGLE/2)
            pieces = (Segment(enter-trim, 0.), Segment(radius*STEP_ANGLE, angle),
                      Segment(leave-trim, 0.))
            result.append(Action(label+"_"+side, tuple(p for p in pieces if p.distance > 1e-12),
                                 scale*(x+nx), scale*(y+ny), sign))
    return result


def body_box(pose, body, pad=0.):
    offset = (body.front - body.rear)/2
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    x, y = pose.x + c*offset, pose.y + s*offset
    hl, hw = (body.front+body.rear)/2 + pad, body.width/2 + pad
    return x, y, pose.yaw, hl, hw


def person_clear(box, target, person_radius):
    x, y, yaw, hl, hw = box
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = target[0]-x, target[1]-y
    gap_x = max(0., abs(dx*c + dy*s) - hl)
    gap_y = max(0., abs(-dx*s + dy*c) - hw)
    return math.hypot(gap_x, gap_y) > person_radius


def pose_clear(grid, pose, body, target, person_radius, pad=0.):
    box = body_box(pose, body, pad)
    return person_clear(box, target, person_radius) and grid.box_clear(*box)


def swept_clear(grid, start, segment, body, target, person_radius):
    """Bound continuous displacement of every chassis point from the midpoint.

    An expanded clear midpoint contains the entire sweep for that subinterval.
    Only ambiguous intervals are split. At 2 mm residual uncertainty we treat
    ambiguous contact as blocked, including between the sampled poses.
    """
    def interval(a, b):
        mid = (a+b)/2
        pose = segment.advance(start, mid)
        half = (b-a)/2
        pad = segment.distance*half + body.radius*abs(segment.angle)*half
        if pose_clear(grid, pose, body, target, person_radius, pad):
            return True
        if pad <= .002 or not pose_clear(grid, pose, body, target, person_radius):
            return False
        return interval(a,mid) and interval(mid,b)
    return interval(0.,1.)


def path_is_valid(grid, plan, body, target, person_radius=.22):
    if plan.status != "found" or not pose_clear(grid, plan.start, body, target, person_radius):
        return False
    pose = plan.start
    for action in plan.actions:
        for segment in action.segments:
            if not swept_clear(grid, pose, segment, body, target, person_radius):
                return False
            pose = segment.advance(pose)
    return True


def plan_follow(grid, start, target, body, standoff=1.4, tolerance=.12, person_radius=.22,
                max_expansions=50000, *, observation_grid=None):
    """Plan to first reachable annular goal that sees and faces the target.

    The standoff distance is measured between the drive axle midpoint and
    target centre. The caller supplies target separately from static grid
    occupancy; other people belong in the current map's dynamic obstacle layer.
    """
    if not all(math.isfinite(v) for v in (start.x,start.y,start.yaw,*target,standoff,tolerance,person_radius)):
        raise ValueError("non-finite input")
    if len(target)!=2 or not 0 <= person_radius < standoff or not 0 <= tolerance < standoff or max_expansions < 1:
        raise ValueError("invalid following distance or search limit")
    if observation_grid is None:
        observation_grid = grid
    if not pose_clear(grid,start,body,target,person_radius):
        return Plan("start_blocked", start, (), 0)
    res=grid.resolution
    ct,st=math.cos(start.yaw),math.sin(start.yaw)
    actions=[primitives(h,res) for h in range(8)]
    def world(state):
        i,j,h=state
        return Pose(start.x+res*(i*ct-j*st),start.y+res*(i*st+j*ct),start.yaw+h*STEP_ANGLE)
    def heuristic(pose):
        return max(0., abs(math.hypot(pose.x-target[0],pose.y-target[1])-standoff)-tolerance)
    first=(0,0,0)
    ticket=count()
    queue=[(heuristic(start),next(ticket),0.,first)]
    best={first:0.}
    parent={}
    expanded=0
    while queue:
        _,_,cost,state=heappop(queue)
        if cost!=best[state]:
            continue
        pose=world(state)
        dx,dy=target[0]-pose.x,target[1]-pose.y
        if (heuristic(pose)<=1e-10 and math.cos(math.atan2(dy,dx)-pose.yaw)>=math.cos(STEP_ANGLE/2+.01)
                and observation_grid.visible(pose,target,person_radius)):
            path=[]
            while state!=first:
                state,action=parent[state]
                path.append(action)
            return Plan("found",start,tuple(reversed(path)),expanded)
        if expanded>=max_expansions:
            return Plan("search_limit",start,(),expanded)
        expanded+=1
        i,j,h=state
        for action in actions[h]:
            dest=(i+action.dx,j+action.dy,(h+action.dh)%8)
            turn=abs(action.dh)*STEP_ANGLE
            # Pivoting is useful in constrictions; modest cost prefers smooth travel in open space.
            added=action.length+turn*(body.radius*.75 if action.length==0 else .04)
            new_cost=cost+added
            if new_cost>=best.get(dest,math.inf)-1e-9:
                continue
            end=world(dest)
            if not pose_clear(grid,end,body,target,person_radius):
                continue
            piece_start=pose
            for seg in action.segments:
                if not swept_clear(grid,piece_start,seg,body,target,person_radius):
                    break
                piece_start=seg.advance(piece_start)
            else:
                best[dest]=new_cost
                parent[dest]=(state,action)
                heappush(queue,(new_cost+heuristic(end),next(ticket),new_cost,dest))
    return Plan("unreachable",start,(),expanded)


def _metric_inputs(cells, origin_xy, resolution, start, target_xy):
    symbols = {-1: "?", 0: ".", 1: "#"}
    try:
        rows = ["".join(symbols[cell] for cell in row) for row in cells]
    except KeyError as error:
        raise ValueError("grid accepts only -1, 0 and 1") from error
    ox, oy = origin_xy
    p = Pose(start[0]-ox, start[1]-oy, start[2])
    target = (target_xy[0]-ox, target_xy[1]-oy)
    if not all(math.isfinite(v) for v in (p.x,p.y,p.yaw,*target)):
        raise ValueError("non-finite pose or target")
    return Grid(rows, resolution), p, target


def _start_assessment(grid, pose, body, target, person_radius):
    box = body_box(pose, body)
    contacts = {"unknown_inside": [], "unknown_boundary": [], "occupied": []}
    outside = edge = False
    for kind, row, col in grid.box_contacts(*box):
        if kind == "outside_map":
            outside = True
        elif kind == "map_edge_contact":
            edge = True
        else:
            contacts[kind].append([row,col])
    overlap = not person_clear(box, target, person_radius)
    allowed = not (outside or edge or overlap or contacts["occupied"] or contacts["unknown_boundary"])
    return dict(**contacts, outside_map=outside, map_edge_contact=edge, target_overlap=overlap,
                known_current_body_clear=allowed, strict_clear=allowed and not contacts["unknown_inside"])


def assess_start(cells, origin_xy, resolution, *, start, target_xy, front, rear, width=.62):
    """Return initial chassis contact lists in [row, column] and independent blocking flags."""
    grid, pose, target = _metric_inputs(cells, origin_xy, resolution, start, target_xy)
    return _start_assessment(grid, pose, Footprint(front, rear, width), target, .22)


def plan_grid(cells, origin_xy, resolution, *, start, target_xy, follow_distance=1.4,
              front, rear, width=.62, max_expansions=10000, known_current_body=False):
    """Plan on grid[y,x] (-1 unknown, 0 free, 1 occupied), from its lower-left edge.

    Input and output poses are (x metres, y metres, yaw radians). Optional
    known_current_body accepts only complete unknown cell squares inside the
    supplied starting chassis for footprint collision queries in this plan.
    This assumes the supplied chassis is solid at the map's represented height.
    The exception is fixed in map coordinates. Target visibility still uses
    the original observed map, and the input map is never altered.
    """
    grid, p, target = _metric_inputs(cells, origin_xy, resolution, start, target_xy)
    body = Footprint(front, rear, width)
    assessment = _start_assessment(grid, p, body, target, .22)
    collision_grid = grid
    if known_current_body and assessment["known_current_body_clear"] and assessment["unknown_inside"]:
        rows = [list(row) for row in grid.rows]
        for row, col in assessment["unknown_inside"]:
            rows[row][col] = "."
        collision_grid = Grid(tuple("".join(row) for row in rows), resolution)
    result = plan_follow(collision_grid, p, target, body, standoff=follow_distance,
                         max_expansions=max_expansions, observation_grid=grid)
    ox, oy = origin_xy
    poses = [[v.x+ox,v.y+oy,v.yaw] for v in result.sample()] if result.status=="found" else []
    return dict(status=result.status, poses=poses, actions=[a.kind for a in result.actions],
                expanded=result.expanded, start_assessment=assessment,
                start_policy="known_current_body" if known_current_body else "strict")

