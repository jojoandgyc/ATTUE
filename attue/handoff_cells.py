"""Transfer near-field evidence from one visual anchor to a newer axle pose.

Intermediate entries are (exposure, pose_in_anchor_epoch, raw_grid), in exposure
order. The caller supplies only poses supported by the measured wheel history.
Outputs are control-only and must never become source observations.
"""
from functools import lru_cache
import math

import numpy as np

from .live_planner import MEASURED_BODY
from .source_sweep import patch_evidence


MAX_ANCHOR_AGE = .60
MAX_GAP = .35


def _frozen(array):
    # An immutable backing buffer also prevents callers from re-enabling writes.
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _layers(grid, static, dynamic):
    if (not isinstance(grid, np.ndarray) or grid.ndim != 2 or not grid.size
            or grid.dtype.kind not in "iu" or grid.min() < -1 or grid.max() > 1):
        raise ValueError("expected a nonempty integer occupancy grid (-1, 0, 1)")
    if (not isinstance(static, np.ndarray) or static.shape != grid.shape
            or static.dtype.kind not in "iu" or static.min() < -1 or static.max() > 1
            or not isinstance(dynamic, np.ndarray) or dynamic.shape != grid.shape
            or dynamic.dtype != np.bool_):
        raise ValueError("static and dynamic layers must match the original grid")
    result = static.astype(np.int8, copy=True)
    result[(grid == 0) & ~dynamic] = 0
    result[(grid == 1) & ~dynamic] = 1   # includes unclassified hits when boxes are missing
    return result


def _pose(value):
    return value is not None and len(value) == 3 and all(map(math.isfinite, value))


@lru_cache(maxsize=8)
def _near_cells(shape, origin, resolution):
    rows, cols = np.indices(shape)
    x = origin[0] + (cols+.5)*resolution
    y = origin[1] + (rows+.5)*resolution
    near = x*x + y*y <= (MEASURED_BODY.radius+.45+resolution)**2
    return rows[near], cols[near], x[near], y[near]


def _project(source, pose, previous, rc, xy, origin, resolution):
    rows, cols = rc
    if tuple(pose) == tuple(previous):
        return source[rows, cols]
    return patch_evidence(source, origin, resolution, pose, previous, *xy,
                          resolution/2, resolution/2)


def _contacts(source, pose, previous, rc, xy, origin, resolution):
    """Run the exact overlap test only where the source has a nearby hit."""
    if tuple(pose) == tuple(previous):
        return source[rc] == 1
    x, y = xy
    dx, dy = pose[0]-previous[0], pose[1]-previous[1]
    c, s = math.cos(previous[2]), math.sin(previous[2])
    cr, sr = math.cos(pose[2]-previous[2]), math.sin(pose[2]-previous[2])
    cols = np.floor((c*dx+s*dy+cr*x-sr*y-origin[0])/resolution).astype(int)
    rows = np.floor((-s*dx+c*dy+sr*x+cr*y-origin[1])/resolution).astype(int)
    # A rotated cell can intersect at most the nine cells around its centre.
    # Pad before dilation to include contacts reached from just outside the grid.
    padded = np.pad(source == 1,2)
    horizontal = padded[:,:-2] | padded[:,1:-1] | padded[:,2:]
    nearby = horizontal[:-2] | horizontal[1:-1] | horizontal[2:]
    inside = (rows>=-1)&(rows<=source.shape[0])&(cols>=-1)&(cols<=source.shape[1])
    candidates = np.flatnonzero(inside)
    candidates = candidates[nearby[rows[candidates]+1,cols[candidates]+1] != 0]
    hits = np.zeros(len(rows),bool)
    if len(candidates):
        hits[candidates] = patch_evidence(source,origin,resolution,pose,previous,
            x[candidates],y[candidates],resolution/2,resolution/2) == 1
    return hits


def complete_current(grid, static, dynamic, pose, stamp, epoch, anchor, intermediate, *,
                     origin, resolution):
    """Return immutable static/dynamic collision layers in the current axle frame.

    Only one valid, same-epoch visual anchor may certify historical floor. A
    newer intermediate raw hit anywhere in the cell's swept projection vetoes
    that floor until the current frame observes the cell clear. An intermediate
    raw hit has no semantic label, so it is treated as a collision in this
    output only. No areas outside the near field are completed.
    """
    origin = tuple(origin)
    if (len(origin) != 2 or not all(map(math.isfinite,origin)) or
            not math.isfinite(resolution) or resolution <= 0):
        raise ValueError("invalid local-grid geometry")
    result = _layers(grid, static, dynamic)
    moving = dynamic.copy()
    result[(grid == -1) & (result == 0)] = -1
    if (anchor is None or not _pose(pose) or not math.isfinite(stamp)
            or not _pose(anchor.pose) or anchor.quality != "tracking"
            or epoch != (anchor.camera_generation, anchor.epoch)
            or tuple(anchor.origin) != origin or anchor.resolution != resolution
            or anchor.grid.shape != grid.shape):
        return _frozen(result), _frozen(moving)

    start = anchor.depth_exposure_s
    if (not math.isfinite(start) or not 0 <= stamp-start <= MAX_ANCHOR_AGE + 1e-9
            or (stamp == start and tuple(pose) != tuple(anchor.pose))):
        return _frozen(result), _frozen(moving)
    previous = start
    middle = []
    for t, old_pose, raw in intermediate:
        if (not _pose(old_pose) or not math.isfinite(t) or not previous < t < stamp
                or t-previous > MAX_GAP + 1e-9 or not isinstance(raw,np.ndarray)
                or raw.shape != grid.shape or raw.dtype.kind not in "iu"
                or raw.min() < -1 or raw.max() > 1):
            return _frozen(result), _frozen(moving)
        if (raw == 1).any():
            middle.append((old_pose,raw))
        previous = t
    if stamp-previous > MAX_GAP + 1e-9:
        return _frozen(result), _frozen(moving)

    rows, cols, x, y = _near_cells(grid.shape, origin, resolution)
    holes = (grid[rows,cols] == -1) & (result[rows,cols] == -1) & ~moving[rows,cols]
    if holes.any():
        rows, cols, x, y = (a[holes] for a in (rows,cols,x,y))
        anchor_static = _layers(anchor.grid, anchor.static, anchor.dynamic)
        # Pose-only visual anchors carry an UNKNOWN grid. These destinations
        # are already UNKNOWN, so only real anchor or intermediate evidence
        # warrants checking polygon overlap against them.
        if anchor_static.max() >= 0:
            result[rows,cols] = _project(anchor_static, pose, anchor.pose, (rows,cols),
                                         (x,y), origin, resolution)
        if anchor.dynamic.any():
            # Any overlap with a measured person is occupied even at a rotated
            # cell edge; this transient label is never learned into a static map.
            hit = _contacts(anchor.dynamic, pose, anchor.pose, (rows,cols), (x,y), origin, resolution)
            moving[rows[hit],cols[hit]] = True
        for old_pose, raw in middle:
            hit = _contacts(raw, pose, old_pose, (rows,cols), (x,y), origin, resolution)
            result[rows[hit],cols[hit]] = 1
    return _frozen(result), _frozen(moving)
