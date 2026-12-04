"""Height-resolved source cells next to a person, retaining the ordinary static TTL.

Keep the full conservative footprint of each watched source square until every
measured obstacle-height return in that square is contradicted, or its original
static TTL expires. Other hits (including ones in the same world column) remain
in their own source records or in the ordinary rolling history.
"""
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from . import perception as pc
from .evidence_map import change_frame, cleared_by_depth, voxel_keys
from .history_map import _overlap


# A sparse square keeps all its contributing returns or stays in the ordinary map.
_MAX_RETURNS_PER_CELL = 16
_MAX_RETURNS_PER_FRAME = 512
_NEIGHBOURHOOD = np.ones((5, 5), np.uint8)
_WORLD_OFFSETS = np.array([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])


@dataclass(frozen=True)
class _Hits:
    stamp: float
    points: np.ndarray
    # Each point owns all world cells its 5 cm source square could overlap.
    cells: np.ndarray            # (group, 9, 2), global row/column indices
    overlap: np.ndarray          # (group, 9)
    group: np.ndarray            # index into cells, for each point
    repeated: np.ndarray         # a different exposure supported a return in this group


@dataclass(frozen=True)
class StaticDepthSamples:
    # Complete returns of each admitted source cell in the original axle frame.
    points: np.ndarray
    cells: np.ndarray
    counts: np.ndarray


def sparse_static_samples(local, z, classified, static, dynamic, origin, resolution, floor_top, floor_band):
    if not dynamic.any():
        return None
    near = cv2.dilate(dynamic.astype(np.uint8), _NEIGHBOURHOOD).astype(bool)
    near &= static == 1
    if not near.any():
        return None
    # Use every ordinary obstacle return in the cell, including small furniture.
    # This shares the exact samples used by both the native and NumPy raster.
    h = local[..., 2]
    obstacle = (~classified & (h > floor_top) & (h <= pc._BODY_TOP_M)
                & (z >= pc._MIN_DEPTH_MM*.001) & (z <= pc._MAX_DEPTH_MM*.001))
    points = local[obstacle]
    rows = np.floor((points[:, 1] - origin[1]) / resolution).astype(np.int32)
    cols = np.floor((points[:, 0] - origin[0]) / resolution).astype(np.int32)
    inside = (rows >= 0) & (rows < static.shape[0]) & (cols >= 0) & (cols < static.shape[1])
    which = np.flatnonzero(inside)
    which = which[near[rows[which], cols[which]]]
    if not which.size:
        return None
    cell_ids = rows[which] * static.shape[1] + cols[which]
    order = np.argsort(cell_ids, kind='stable')
    indices = which[order]
    keys, starts, counts = np.unique(cell_ids[order], return_index=True, return_counts=True)
    # Near-ground columns already have a lower and upper passing-ray test
    # in the original floor layer. Leave that complete column there, including
    # any independent low chair leg sharing XY with a higher transient return.
    min_height = np.minimum.reduceat(points[indices, 2], starts)
    sparse = np.flatnonzero((counts <= _MAX_RETURNS_PER_CELL) & (min_height > floor_band))
    selected = sparse[np.argsort(counts[sparse], kind='stable')]
    selected = selected[np.cumsum(counts[selected]) <= _MAX_RETURNS_PER_FRAME]
    if not selected.size:
        return None
    size = counts[selected]
    # Gather contiguous runs of indices without splitting a column's witnesses.
    packed_starts = np.cumsum(size) - size
    positions = np.arange(size.sum()) + np.repeat(starts[selected] - packed_starts, size)
    cells = np.column_stack(np.divmod(keys[selected], static.shape[1]))
    data = StaticDepthSamples(points[indices[positions]], cells, size)
    for arr in (data.points, data.cells, data.counts):
        arr.setflags(write=False)
    return data


class StaticDepthHistory:
    MAX_POINTS = 4096

    def __init__(self, ttl):
        self.ttl = ttl
        self.sources = ()
        self.cleared = 0
        self.epoch = None
        self.last_stamp = None
        self.last_stable = None

    def _new_source(self, frame, stable, budget):
        samples = frame.static_depth_samples
        count = np.count_nonzero(np.cumsum(samples.counts) <= budget)
        if not count:
            return stable, None
        # If an entire group cannot fit, leave its ordinary history untouched.
        sizes = samples.counts[:count]
        sr, sc = samples.cells[:count].T
        world_points = change_frame(samples.points[:sizes.sum()], frame.pose)
        group = np.repeat(np.arange(count), sizes)
        centres = np.column_stack((frame.origin[0] + (sc + .5) * frame.resolution,
                                   frame.origin[1] + (sr + .5) * frame.resolution))
        world = change_frame(centres, frame.pose) / frame.resolution
        cells = np.floor(world[:, ::-1]).astype(np.int64)[:, None, :] + _WORLD_OFFSETS
        dy, dx = np.moveaxis(cells + .5 - world[:, None, ::-1], -1, 0)
        c, s = math.cos(frame.pose[2]), math.sin(frame.pose[2])
        overlap = _overlap(c, s, dx, dy, (1 + abs(c) + abs(s)) / 2 - 1e-9)
        prepared = stable.copy()
        prepared[sr, sc] = -1
        return prepared, _Hits(frame.stamp, world_points, cells, overlap, group,
                               np.zeros(count, dtype=bool))

    @staticmethod
    def _confirm_repeats(active, source, resolution):
        """An independent hit in the same world voxel corroborates its source square."""
        if not active:
            return [source]
        sources = [*active, source]
        points = np.concatenate([s.points for s in sources])
        keys, bins = np.unique(voxel_keys(points, resolution), return_inverse=True)
        prior = bins[:-len(source.points)]
        latest = bins[-len(source.points):]
        seen_before = np.zeros(len(keys), bool)
        seen_now = np.zeros(len(keys), bool)
        seen_before[prior] = True
        seen_now[latest] = True
        shared = seen_before & seen_now
        if shared.any():
            offset = 0
            for i, s in enumerate(sources):
                end = offset + len(s.points)
                matches = shared[bins[offset:end]] & ~s.repeated[s.group]
                if matches.any():
                    repeated = s.repeated.copy()
                    repeated[s.group[matches]] = True
                    sources[i] = replace(s, repeated=repeated)
                offset = end
        return sources

    def update(self, frame, stable, epoch, *, last_uncertain_at=-math.inf):
        old = self.sources if self.epoch == epoch else ()
        if self.epoch == epoch and self.last_stamp is not None:
            if self.last_stamp == frame.stamp:
                return self.last_stable
            if frame.stamp < self.last_stamp:
                raise ValueError("out-of-order static depth observation")
        self.cleared = 0
        retained = [source for source in old if frame.stamp - source.stamp <= self.ttl]
        if retained and frame.edge_depth is not None:
            # Reproject in one batch. An intervening uncertain wheel interval
            # can offset older points, so their original TTL still applies.
            eligible = [i for i, source in enumerate(retained) if source.stamp >= last_uncertain_at]
            if eligible:
                depth, camera, mount = frame.edge_depth
                points = np.concatenate([retained[i].points for i in eligible])
                cleared = cleared_by_depth(points, frame.pose, camera, mount, depth, full_patch=True)
                self.cleared = int(cleared.sum())
                if self.cleared:
                    start = 0
                    for i in eligible:
                        source = retained[i]
                        stop = start + len(source.points)
                        remove = cleared[start:stop]
                        if remove.all():
                            retained[i] = None
                        elif remove.any():
                            retained[i] = replace(source, points=source.points[~remove], group=source.group[~remove])
                        start = stop
        active = [source for source in retained if source is not None]
        kept = sum(len(source.points) for source in active)
        if frame.static_depth_samples is not None and kept < self.MAX_POINTS:
            stable, source = self._new_source(frame, stable, self.MAX_POINTS - kept)
            if source is not None:
                active = self._confirm_repeats(active, source, frame.resolution)
        self.sources = tuple(active)
        self.epoch, self.last_stamp, self.last_stable = epoch, frame.stamp, stable
        return stable

    def overlay(self, world, origin, resolution, oldest_hit):
        """Paint every collision hit; return indices supported solely by an older single view.

        Other map layers must already be present. A wheel gap needs the full
        historical uncertainty envelope, so no distinction is made in that case.
        """
        row0, col0 = np.rint(np.array(origin[::-1]) / resolution).astype(np.int64)
        single_view = []
        for source in self.sources:
            active = np.bincount(source.group, minlength=len(source.cells)) > 0
            groups, neighbours = np.nonzero(source.overlap & active[:, None])
            rc = source.cells[groups, neighbours]
            r, c = rc[:, 0] - row0, rc[:, 1] - col0
            inside = (r >= 0) & (c >= 0) & (r < world.shape[0]) & (c < world.shape[1])
            r, c = r[inside], c[inside]
            if oldest_hit is None and source.stamp < self.last_stamp:
                repeated = source.repeated[groups[inside]]
                if not repeated.all():
                    single_view.append(r[~repeated] * world.shape[1] + c[~repeated])
                    r, c = r[repeated], c[repeated]
            world[r, c] = 1
            if oldest_hit is not None:
                np.minimum.at(oldest_hit, (r, c), source.stamp)
        if single_view:
            cells = np.unique(np.concatenate(single_view))
            exclusive = cells[world.flat[cells] != 1]
            world.flat[cells] = 1
            if exclusive.size:
                return exclusive
        return None
