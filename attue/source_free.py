"""Query local cells directly in unexpired original depth grids, in exposure order.

Coordinates use metres, axle x forward/y left, and counterclockwise yaw in
radians. A source can certify a destination square only when every positive-
area intersection is FREE. Any measured OCCUPIED overlap blocks a fallback to
older FREE. Partial free observations from separate frames are never stitched.
"""
from collections import deque
from dataclasses import dataclass
import math
import operator

import numpy as np

from .source_sweep import patch_evidence


def _coordinates(values, count):
    values = tuple(float(x) for x in values)
    if len(values) != count or not all(map(math.isfinite, values)):
        raise ValueError(f"expected {count} finite coordinates")
    return values


@dataclass(frozen=True)
class _Frame:
    cap: int
    stamp: float
    pose: tuple
    grid: np.ndarray


class SourceFree:
    """Fixed-geometry, bounded raw-grid history. Submit exposures in order.

    A new odometry/camera epoch discards old data. The caller must identify
    bad or reset registrations with a new epoch. The newest max_frames are
    retained, even when a high frame rate exceeds the time window.
    """

    def __init__(self, origin_xy, resolution, ttl, *, max_frames=256):
        self.origin = _coordinates(origin_xy, 2)
        self.resolution, self.ttl = _coordinates((resolution, ttl), 2)
        if self.resolution <= 0 or self.ttl < 0 or operator.index(max_frames) < 1:
            raise ValueError("invalid grid resolution or history bounds")
        self._frames = deque(maxlen=max_frames)
        self._shape = None
        self._epoch = None

    def add(self, cap, epoch, stamp, pose_xyyaw, grid):
        """Keep an immutable snapshot of one original grid, including raw hits."""
        cap = operator.index(cap)
        stamp, = _coordinates((stamp,), 1)
        pose = _coordinates(pose_xyyaw, 3)
        grid = np.asarray(grid)
        if epoch is None or not 0 <= cap <= np.iinfo(np.int64).max:
            raise ValueError("a nonnegative capture ID and epoch are required")
        if (grid.ndim != 2 or grid.size == 0 or grid.dtype.kind not in "iu"
                or grid.min() < -1 or grid.max() > 1):
            raise ValueError("expected a nonempty integer -1/0/1 depth grid")
        if self._shape is not None and self._shape != grid.shape:
            raise ValueError("source and destination grid geometry must agree")
        if epoch == self._epoch and self._frames:
            last = self._frames[-1]
            if stamp == last.stamp and cap == last.cap and pose == last.pose and np.array_equal(grid,last.grid):
                return
            if stamp <= last.stamp or any(f.cap == cap for f in self._frames):
                raise ValueError("ambiguous or unordered capture within epoch")
        if epoch != self._epoch:
            self._frames.clear()
        while self._frames and stamp - self._frames[0].stamp > self.ttl:
            self._frames.popleft()
        self._shape, self._epoch = grid.shape, epoch
        self._frames.append(_Frame(cap, stamp, pose, grid.astype(np.int8, copy=True)))

    def query(self, cells_rc, *, epoch, stamp, pose, pose_error_m=0.):
        """Return (codes, source_caps), one entry per requested [row, column].

        Only requested cells are examined. The latest complete FREE or any
        intersecting OCCUPIED wins; unknown/out-of-map returns (-1,-1).
        pose_error_m optionally encloses a historical query by that many metres
        on every side in its current axes. Supply a bound including relative
        translation and local corner displacement induced by yaw uncertainty.
        Beyond half a cell of uncertainty no historical FREE is certified.
        Current same-exposure observations are read at their exact coordinates.
        """
        stamp, error = _coordinates((stamp, pose_error_m), 2)
        if error < 0 or epoch is None:
            raise ValueError("expected a valid epoch and nonnegative registration bound")
        pose = _coordinates(pose, 3)
        rc = np.asarray(cells_rc)
        if rc.size == 0:
            rc = np.empty((0, 2), np.intp)
        if rc.shape == (2,):
            rc = rc.reshape(1, 2)
        if rc.ndim != 2 or rc.shape[1] != 2 or rc.dtype.kind not in "iu":
            raise ValueError("cells must be integer [row, column] pairs")
        codes = np.full(len(rc), -1, np.int8)
        caps = np.full(len(rc), -1, np.int64)
        if epoch != self._epoch or not self._frames or len(rc) == 0:
            return codes, caps
        pending = np.flatnonzero(((rc >= 0) & (rc < self._shape)).all(axis=1))
        res = self.resolution
        for frame in reversed(self._frames):
            age = stamp - frame.stamp
            if age > self.ttl or not len(pending):
                break
            if age < 0:
                continue
            if age == 0 and frame.pose != pose:
                raise ValueError("query and exposure poses disagree at the same timestamp")
            if age > 0 and error > res / 2:
                break
            r, c = rc[pending].T
            if frame.pose == pose and (error == 0 or age == 0):
                obs = frame.grid[r,c]
            else:
                x = self.origin[0] + (c + .5)*res
                y = self.origin[1] + (r + .5)*res
                def classify(dx, dy):
                    return patch_evidence(frame.grid, self.origin, res, pose, frame.pose,
                                          x+dx, y+dy, res/2, res/2)
                if error == 0:
                    obs = classify(0., 0.)
                else:
                    # Four translated full cells exactly cover the padded square
                    # when 2*error <= res. A single occupied sliver rejects it.
                    parts = np.stack([classify(dx,dy) for dx in (-error,error) for dy in (-error,error)])
                    obs = np.where((parts==1).any(axis=0),1,np.where((parts==0).all(axis=0),0,-1))
            known = obs != -1
            codes[pending[known]] = obs[known]
            caps[pending[known]] = frame.cap
            pending = pending[~known]
        return codes, caps
