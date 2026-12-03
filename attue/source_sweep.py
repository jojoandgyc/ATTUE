"""Offline straight swept-area probe against the original axle-frame grids.

Each rectangular patch receives the newest conclusive, unexpired observation.
A partly covered patch stays unknown or falls back to an older source. Any
positive-area obstacle overlap is conclusive. Time-decayed evidence is valid
only within one odometry epoch. Poses are estimates; the result is diagnostic.
"""
import math

import numpy as np


def patch_evidence(grid, origin, res, reference_pose, source_pose, x, y, hx, hy):
    """Classify full query rectangles after a single relative rigid transform."""
    if not (0 < 2*hx <= res and 0 < 2*hy <= res):
        raise ValueError("source queries must fit within one cell width per axis")
    rx, ry, heading = reference_pose
    sx, sy, syaw = source_pose
    c, s = math.cos(heading-syaw), math.sin(heading-syaw)
    cc, ss = math.cos(syaw), math.sin(syaw)
    xx = (cc*(rx-sx) + ss*(ry-sy) + c*x - s*y - origin[0])/res
    yy = (-ss*(rx-sx) + cc*(ry-sy) + s*x + c*y - origin[1])/res
    i0, j0 = np.floor(xx).astype(int), np.floor(yy).astype(int)
    a, b = hx/res, hy/res
    ac, ass = abs(c), abs(s)
    support = (ac+ass)/2
    eps = 1e-10
    free = np.ones(xx.shape, dtype=bool)
    occupied = np.zeros(xx.shape, dtype=bool)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            i, j = i0+di, j0+dj
            dx, dy = i+.5-xx, j+.5-yy
            overlap = ((abs(dx) < .5+a*ac+b*ass-eps) &
                       (abs(dy) < .5+a*ass+b*ac-eps) &
                       (abs(c*dx+s*dy) < a+support-eps) &
                       (abs(-s*dx+c*dy) < b+support-eps))
            inside = (i>=0)&(j>=0)&(j<grid.shape[0])&(i<grid.shape[1])
            code = grid[j.clip(0,grid.shape[0]-1), i.clip(0,grid.shape[1]-1)]
            free &= ~overlap | (inside & (code==0))
            occupied |= overlap & inside & (code==1)
    return np.where(occupied, 1, np.where(free, 0, -1)).astype(np.int8)


def straight_from_sources(mapped, focus, origin, resolution, body, ttl, length=1.0, step=.01):
    """Only the leading strip advances on a straight translation; check raw current-body hits separately."""
    if not (0 < step <= resolution and length > 0 and math.isfinite(ttl) and ttl >= 0):
        raise ValueError("invalid corridor or history bounds")
    matches = [r for r in mapped if r[0]==focus]
    if len(matches)!=1:
        raise ValueError("require one focus CAP within the source segment")
    _, epoch, stamp, pose, current = matches[0]
    ahead = math.ceil(length/step)
    across = math.ceil(body.width/step)
    dx, dy = length/ahead, body.width/across
    x, y = np.meshgrid(body.front+(np.arange(ahead)+.5)*dx,
                       -body.width/2+(np.arange(across)+.5)*dy,indexing="ij")
    value = np.full(x.shape, -1, dtype=np.int8)
    source = np.full(x.shape, -1, dtype=int)
    # Compare only regions overlapping the current rectangle by a positive area.
    iy, ix = np.nonzero(current==1)
    x0, y0 = origin[0]+ix*resolution, origin[1]+iy*resolution
    start_hits = ((x0<body.front-1e-10)&(x0+resolution>-body.rear+1e-10)&
                  (y0<body.width/2-1e-10)&(y0+resolution>-body.width/2+1e-10))
    blocked_now = np.column_stack((iy[start_hits],ix[start_hits])).tolist()
    eligible = (r for r in mapped if r[1]==epoch and 0 <= stamp-r[2] <= ttl)
    for cap, _, _, old_pose, grid in sorted(eligible,key=lambda r:(r[2],r[0]),reverse=True):
        pending = np.where(value==-1)
        if not len(pending[0]):
            break
        obs = patch_evidence(grid, origin, resolution, pose, old_pose, x[pending], y[pending], dx/2, dy/2)
        observed = obs!=-1
        indices = tuple(a[observed] for a in pending)
        value[indices] = obs[observed]
        source[indices] = cap
    blocked = np.where((value!=0).any(axis=1))[0]
    steps = int(blocked[0]) if blocked.size else ahead
    first = None
    if steps < ahead:
        first = {"at_m":steps*dx,"unknown_patches":int((value[steps]==-1).sum()),
                 "occupied_patches":int((value[steps]==1).sum()),
                 "occupied_sources":sorted(set(source[steps][value[steps]==1].tolist()))}
    return {"direct_prefix_m":0.0 if blocked_now else steps*dx,
            "new_sweep_free_m":steps*dx,"current_body_hits":blocked_now,
            "first_unresolved_strip":first,"first_strip_free":int((value[0]==0).sum()),
            "first_strip_total":across,"first_strip_sources":sorted(set(source[0][value[0]==0].tolist())),
            "source_views_ttl_s":ttl,"length_m":length,"step_m":dx}
