"""Bounded local occupancy history in a continuous planar odometry frame.

Metres, CCW radians, x forward/y left. Each input grid has the same square
resolution, with grid[row=y,col=x] and origin at cell [0,0]'s lower-left edge.
Cell codes are -1 unknown, 0 observed free, 1 measured occupied.

Only incoming measurements modify the world grid. A view or another frame's
unknown cells cannot refresh an old observation. The world grid is a rolling
square centred on the axle, plus at most one clipped input grid for faithful
same-pose viewing. Repeated window moves do not reproject old observations.

Conservative free-space output requires free evidence covering the whole
destination cell. Setting conservative_free=False uses the centre for free
evidence. Occupied always takes precedence among overlapping contributors in a
single resample. Projection thus thickens thin occupied features and may erode
free edges; cell timestamps and TTL do not correct pose drift or certify space
under the chassis. An odometry reset requires a new acquisition epoch.
"""
from copy import copy
import math
from numbers import Integral
import time

import numpy as np

from . import raster_native


def _vector(values, n):
    values = tuple(float(v) for v in values)
    if len(values) != n or not all(math.isfinite(v) for v in values):
        raise ValueError(f"expected {n} finite coordinates")
    return values


def _in_frame(grid, i, j, outside=-1):
    inside = (i>=0)&(j>=0)&(i<grid.shape[1])&(j<grid.shape[0])
    return np.where(inside,grid[j.clip(0,grid.shape[0]-1),i.clip(0,grid.shape[1]-1)],outside)


def _centres_coincide(c, s, u, v, i, j):
    return (min(abs(s), abs(c)) < 1e-9 and np.all(np.abs(u-i-.5) < 1e-9)
            and np.all(np.abs(v-j-.5) < 1e-9))


def _overlap(c, s, dx, dy, radius):
    return ((np.abs(dx) < radius) & (np.abs(dy) < radius)
            & (np.abs(c*dx+s*dy) < radius) & (np.abs(-s*dx+c*dy) < radius))


def _resample(lookup, u, v, yaw, conservative_free, cancelled=None):
    """Categorical area reprojection, inspecting exact overlaps among at most nine cells.

    (u,v) are destination centres measured in source cell-edge units, yaw is
    the orientation of the destination's axes in the source. Touching edges
    have zero area and do not contribute evidence.
    """
    c,s = math.cos(yaw),math.sin(yaw)
    i0,j0 = np.floor(u).astype(np.int64),np.floor(v).astype(np.int64)
    # Frequent case: aligned axes (also 90-degree rotations) and exact cell centres.
    if _centres_coincide(c, s, u, v, i0, j0):
        return lookup(i0,j0).astype(np.int8,copy=False)
    radius = (1+abs(c)+abs(s))/2 - 1e-9
    free = np.ones(u.shape,bool) if conservative_free else lookup(i0,j0)==0
    occupied = np.zeros(u.shape,bool)
    for dj in (-1,0,1):
        if cancelled is not None and cancelled():
            return None
        j = j0+dj
        dy = j+.5-v
        for di in (-1,0,1):
            i = i0+di
            dx = i+.5-u
            overlap = _overlap(c, s, dx, dy, radius)
            if not overlap.any():
                continue
            codes = lookup(i,j)
            occupied |= overlap & (codes==1)
            if conservative_free:
                free &= ~overlap | (codes==0)
    return np.where(occupied,1,np.where(free,0,-1)).astype(np.int8)


def _resample_center_free(sources, u, v, yaw, cancelled):
    """Project centre-sampled free space and exact positive-area obstacle overlaps.

    Free and unknown cells only require a centre lookup. The more expensive
    square-overlap test is needed solely where a measured obstacle from at
    least one layer could contribute. All layers share the same source indices.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    # Near exact grid alignment uses the reference's cell-centre snapping rule.
    if raster_native.history_kernel is not None and len(sources) <= 2 and min(abs(c), abs(s)) >= 1e-9:
        return raster_native.project_history(sources, u, v, c, s, cancelled)
    ci = np.floor(u).astype(np.int64)
    cj = np.floor(v).astype(np.int64)
    outputs = [_in_frame(src, ci, cj).astype(np.int8, copy=False) for src in sources]
    if _centres_coincide(c, s, u, v, ci, cj):
        return outputs

    h, w = sources[0].shape
    occupied = sources[0] == 1
    for src in sources[1:]:
        occupied |= src == 1
    if not occupied.any():
        return outputs
    # Include source centres one cell outside the input rectangle: a rotated
    # destination cell can overlap occupied evidence along its outer edge.
    possible = np.zeros((h+2, w+2), bool)
    for row in range(3):
        for col in range(3):
            possible[row:row+h, col:col+w] |= occupied
    dest = np.flatnonzero(_in_frame(possible, ci+1, cj+1, outside=False))
    if not dest.size:
        return outputs
    ci, cj = ci.ravel()[dest], cj.ravel()[dest]
    u, v = u.ravel()[dest], v.ravel()[dest]
    stride = w+4
    center = (cj+2)*stride + ci+2
    padded = [np.pad(src == 1, 2).ravel() for src in sources]
    radius = (1+abs(c)+abs(s))/2 - 1e-9
    for dj in (-1, 0, 1):
        if cancelled is not None and cancelled():
            return None
        dy = cj+dj+.5-v
        for di in (-1, 0, 1):
            dx = ci+di+.5-u
            overlap = _overlap(c, s, dx, dy, radius)
            where = dest[overlap]
            index = center[overlap] + dj*stride + di
            for out, hits in zip(outputs, padded):
                out.ravel()[where[hits[index]]] = 1
    return outputs


class HistoryMap:
    """A bounded ring with one timestamp per cell. Timestamps are seconds.

    update(...,epoch) consumes ordered frames. Changing the epoch clears the
    state and permits a reset clock. The caller must not replay old epochs.
    Repeating a timestamp within an epoch is idempotent (first frame wins).
    Time regression within an epoch is rejected. view(...) is observational.
    """
    def __init__(self,resolution,ttl,size_m,*,conservative_free=True):
        self.resolution,self.ttl,self.size_m = _vector((resolution,ttl,size_m),3)
        if self.resolution<=0 or self.ttl<0 or self.size_m<=0:
            raise ValueError("resolution and size must be positive, TTL nonnegative")
        self.side = math.ceil(self.size_m/self.resolution)
        self.conservative_free = bool(conservative_free)
        self._codes = np.empty((self.side,self.side),dtype=np.int8)
        self._times = np.empty((self.side,self.side),dtype=np.float64)
        self.reset()

    def reset(self):
        self._codes.fill(-1)
        self._times.fill(-np.inf)
        self.epoch = self.latest_stamp = self._window = self._last_frame = None

    def fork(self):
        """Stage a pending update without altering accepted measurements."""
        pending = copy(self)
        pending._codes = self._codes.copy()
        pending._times = self._times.copy()
        return pending

    def _shift(self, x0,y0):
        if self._window is not None:
            old_x,old_y = self._window
            n = self.side
            if abs(x0-old_x)>=n or abs(y0-old_y)>=n:
                self._times.fill(-np.inf)
            else:
                for axis,a,b in ((1,old_x,x0),(0,old_y,y0)):
                    if a==b:
                        continue
                    entering = np.arange(a+n,b+n) if b>a else np.arange(b,a)
                    indices = entering % n
                    if axis==1:
                        self._times[:,indices] = -np.inf
                    else:
                        self._times[indices,:] = -np.inf
        self._window = (x0,y0)

    def update(self, stamp, pose_xyyaw, current_grid, origin, epoch, *, cancelled=None):
        """Fuse one frame. Discard a staged fork if its cancellation check fires."""
        self.update_layers(stamp, pose_xyyaw, ((self, current_grid),), origin, epoch,
                           cancelled=cancelled)

    @staticmethod
    def update_layers(stamp, pose_xyyaw, layers, origin, epoch, *, cancelled=None, timings=None):
        """Share the spatial transform for coincident layers, retaining independent TTLs."""
        stamp, = _vector((stamp,), 1)
        x, y, yaw = _vector(pose_xyyaw, 3)
        ox, oy = _vector(origin, 2)
        if epoch is None:
            raise ValueError("supply the active odometry epoch")
        selected = []
        common = None
        for layer, source in layers:
            grid = np.asarray(source)
            if (grid.ndim != 2 or min(grid.shape) < 1 or not np.issubdtype(grid.dtype, np.integer)
                    or grid.min() < -1 or grid.max() > 1):
                raise ValueError("expected a nonempty two-dimensional integer -1/0/1 grid")
            geometry = (layer.resolution, layer.side, grid.shape)
            if common is not None and geometry != common:
                raise ValueError("coincident layers need the same grid geometry")
            common = geometry
            if layer.latest_stamp is not None and epoch == layer.epoch:
                if stamp < layer.latest_stamp:
                    raise ValueError("out-of-order update within an epoch")
                if stamp == layer.latest_stamp:
                    continue
            selected.append((layer, grid))
        if not selected:
            return
        r, n, shape = common
        c, s = math.cos(yaw), math.sin(yaw)
        wx, wy = math.floor(x/r)-n//2, math.floor(y/r)-n//2
        for layer, _ in selected:
            if layer.latest_stamp is not None and epoch != layer.epoch:
                layer.reset()
            layer.epoch, layer.latest_stamp = epoch, stamp
            layer._shift(wx, wy)
            layer._last_frame = None
        # Keep the input portion intersecting the bounded square; the copied
        # cache is at most roughly sqrt(2)*side in either dimension.
        corners_x = np.array([wx,wx+n,wx,wx+n])*r-x
        corners_y = np.array([wy,wy,wy+n,wy+n])*r-y
        bx,by = (c*corners_x+s*corners_y-ox)/r,(-s*corners_x+c*corners_y-oy)/r
        l,h = max(0,math.floor(bx.min())), min(shape[1],math.ceil(bx.max()))
        b,t = max(0,math.floor(by.min())), min(shape[0],math.ceil(by.max()))
        if l>=h or b>=t:
            return
        ox,oy = ox+l*r,oy+b*r
        measured = []
        for layer, grid in selected:
            src = grid[b:t,l:h].astype(np.int8,copy=True)
            layer._last_frame = ((x,y,yaw),(ox,oy),src)
            if np.any(src != -1):
                measured.append((layer, src))
        if not measured:
            return
        # Invert just this new source footprint into world indices. Retained
        # cells from old frames only get touched when measured again here.
        if timings is not None:
            wall_start, cpu_start = time.perf_counter(), time.thread_time()
        sx = np.array([ox,ox+(h-l)*r,ox,ox+(h-l)*r])
        sy = np.array([oy,oy,oy+(t-b)*r,oy+(t-b)*r])
        gx,gy = (x+c*sx-s*sy)/r,(y+s*sx+c*sy)/r
        i0,i1 = max(wx,math.floor(gx.min())),min(wx+n,math.ceil(gx.max()))
        j0,j1 = max(wy,math.floor(gy.min())),min(wy+n,math.ceil(gy.max()))
        if i0>=i1 or j0>=j1:
            return
        j,i = np.mgrid[j0:j1,i0:i1]
        dx,dy = (i+.5)*r-x,(j+.5)*r-y
        u,v = (c*dx+s*dy-ox)/r,(-s*dx+c*dy-oy)/r
        if any(layer.conservative_free for layer, _ in measured):
            outputs = [_resample(lambda ii,jj: _in_frame(src,ii,jj), u, v, -yaw,
                                 layer.conservative_free, cancelled) for layer, src in measured]
        else:
            outputs = _resample_center_free([src for _, src in measured], u, v, -yaw, cancelled)
        if timings is not None:
            wall_end, cpu_end = time.perf_counter(), time.thread_time()
            timings['reproject_wall_ms'] = (wall_end - wall_start) * 1000.
            timings['reproject_thread_cpu_ms'] = (cpu_end - cpu_start) * 1000.
        if outputs is None or any(codes is None for codes in outputs):
            return
        for (layer, _), codes in zip(measured, outputs):
            known = codes != -1
            jj,ii = j[known]%n,i[known]%n
            layer._codes[jj,ii],layer._times[jj,ii] = codes[known],stamp
        if timings is not None:
            timings['cell_update_wall_ms'] = (time.perf_counter() - wall_end) * 1000.
            timings['cell_update_thread_cpu_ms'] = (time.thread_time() - cpu_end) * 1000.

    def world_window(self, stamp, *, oldest_hit=None):
        """Copy this time's map-aligned rolling window, including its metric origin.

        The source and destination cells coincide exactly. Ring indices only
        need to be unwrapped; general SE(2) resampling is unnecessary.
        """
        stamp, = _vector((stamp,), 1)
        if self._window is None or stamp < self.latest_stamp:
            raise ValueError("rolling window needs an observation at or before query time")
        x, y = self._window
        r = (np.arange(self.side)+y) % self.side
        c = (np.arange(self.side)+x) % self.side
        indices = np.ix_(r, c)
        out = self._codes[indices]
        times = self._times[indices]
        out[times < stamp-self.ttl] = -1
        if oldest_hit is not None:
            np.minimum(oldest_hit, times, out=oldest_hit, where=out == 1)
        return out, (x*self.resolution, y*self.resolution)

    def view(self,stamp,pose_xyyaw,shape,origin):
        """Project nonexpired world observations into the requested axle frame.

        At the most recent pose, aligned measured input cells take priority
        over history within the rolling square. Unknown input never erases
        valid history. Unknown/outside/expired cells all return -1.
        """
        stamp, = _vector((stamp,),1)
        x,y,yaw = _vector(pose_xyyaw,3)
        ox,oy = _vector(origin,2)
        if len(shape)!=2 or not all(isinstance(v,Integral) and v>0 for v in shape):
            raise ValueError("shape must be positive integer (rows, columns)")
        if self.latest_stamp is None or stamp-self.latest_stamp>self.ttl:
            return np.full(shape,-1,dtype=np.int8)
        if stamp<self.latest_stamp:
            raise ValueError("a bounded current map cannot return a historical view")
        n,r = self.side,self.resolution
        wx,wy = self._window
        c,s = math.cos(yaw),math.sin(yaw)
        j,i = np.indices(shape)
        bx,by = ox+(i+.5)*r,oy+(j+.5)*r
        u,v = (x+c*bx-s*by)/r,(y+s*bx+c*by)/r
        def lookup(ii,jj):
            valid = (ii>=wx)&(ii<wx+n)&(jj>=wy)&(jj<wy+n)
            rows,cols = jj%n,ii%n
            valid &= self._times[rows,cols]>=stamp-self.ttl
            return np.where(valid,self._codes[rows,cols],-1)
        out = _resample(lookup,u,v,yaw,self.conservative_free)
        if self._last_frame is not None:
            last_pose,last_origin,src = self._last_frame
            if (x,y,yaw)==last_pose:
                di,dj = (ox-last_origin[0])/r,(oy-last_origin[1])/r
                if abs(di-round(di))<1e-9 and abs(dj-round(dj))<1e-9:
                    direct = _in_frame(src,i+round(di),j+round(dj))
                    radius = (abs(c)+abs(s))/2
                    inside = ((u-radius>=wx-1e-9)&(u+radius<=wx+n+1e-9)&
                              (v-radius>=wy-1e-9)&(v+radius<=wy+n+1e-9))
                    measured = (direct!=-1)&inside
                    out[measured] = direct[measured]
        return out
