"""Replay Gemini 335 registered depth and bound person observations in the rear-axle frame.

Run python3 -m attue.perception RUN --output DIR. Uses the capture pair clock for
joins, raw RGB coordinates for detector boxes, and ideal RGB rays for depth.
All maps describe one observation with an approximate fixed installation pose.
"""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
from dataclasses import dataclass
from contextlib import contextmanager
from functools import lru_cache
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import re
import tempfile
import threading
import weakref

import cv2
import numpy as np

from .spatial_frames import optical_rotation as _rotation
RESOLUTION = 0.05
X_MIN = -0.50
Y_MIN = -4.00
GRID_SHAPE = (160, 150)  # rows point left, columns forward in rear-axle coordinates.
_BODY_TOP_M = 1.25
_MIN_DEPTH_MM = 150
_MAX_DEPTH_MM = 20_000


@dataclass(frozen=True)
class CameraGeometry:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple

    def matrix(self):
        return np.array([[self.fx, 0., self.cx], [0., self.fy, self.cy], [0., 0., 1.]])


def camera_geometry(binding, shape):
    """Validate the optical domain of the archived PNG before using the RGB rays."""
    if not isinstance(binding, dict) or binding.get("model") != "gemini335":
        raise ValueError("expected Gemini 335 calibration")
    domain = "gemini335_registered_rgb"
    if (binding.get("pixel_domain") != domain or binding.get("registration") != "sdk_depth_to_color"
            or binding.get("alignment") != "software"):
        raise ValueError("depth is not software registered to the RGB grid")
    if binding.get("range_semantics", "sdk_registered_depth_mm") != "sdk_registered_depth_mm":
        raise ValueError("unsupported registered depth range semantics")
    orientation = binding.get("orientation") or {}
    if (orientation.get("coordinate_space") != domain or orientation.get("rotation_deg") != 0
            or orientation.get("color_mirrored") is not False or orientation.get("depth_mirrored") is not False):
        raise ValueError("unverified image axes")
    if len(shape) != 2:
        raise ValueError("depth must be a single-channel image")
    h, w = shape
    for key in ("intrinsics", "rgb_profile", "depth_profile"):
        profile = binding.get(key) or {}
        if (profile.get("height"), profile.get("width")) != (h, w):
            raise ValueError("registered depth and RGB calibration dimensions differ")
    if binding["depth_profile"].get("depth_unit") != "mm":
        raise ValueError("unsupported depth units")
    native = binding.get("native_depth_binding")
    if native is not None:
        device = binding.get("device") or {}
        if (not isinstance(native, dict) or native.get("calibration_valid") is not True
                or not device.get("serial") or (native.get("device") or {}).get("serial") != device["serial"]
                or native.get("color_intrinsics") != binding["intrinsics"]
                or native.get("color_distortion") != binding.get("distortion")):
            raise ValueError("registered RGB and device calibration disagree")
    intr = binding["intrinsics"]
    dist = binding.get("distortion") or {}
    if dist.get("model") not in ("OBCameraDistortionModel.BROWN_CONRADY_K6", "OBCameraDistortionModel.BROWN_CONRADY"):
        raise ValueError("unsupported or missing distortion model")
    try:
        fx, fy, cx, cy = (float(intr[k]) for k in ("fx", "fy", "cx", "cy"))
        coefficients = tuple(float(dist[k]) for k in ("k1","k2","p1","p2","k3","k4","k5","k6"))
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("incomplete camera calibration") from exc
    if (not all(math.isfinite(v) for v in (fx, fy, cx, cy, *coefficients)) or min(fx, fy) <= 0
            or not (0 <= cx < w and 0 <= cy < h)):
        raise ValueError("invalid camera calibration")
    return CameraGeometry(w, h, fx, fy, cx, cy, coefficients)


def optical_ray(u, v, geom):
    """Return undistorted (right/Z, down/Z) for scalar or array pixel coordinates."""
    u, v = np.broadcast_arrays(u, v)
    raw = np.stack((u, v), axis=-1).astype(np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(raw, geom.matrix(), np.asarray(geom.distortion)).reshape(u.shape + (2,))


def raw_to_registered(uv, geom):
    """Map distorted raw RGB detection pixels to the ideal software D2C raster."""
    uv = np.asarray(uv)
    xy = optical_ray(uv[..., 0], uv[..., 1], geom)
    return xy * (geom.fx, geom.fy) + (geom.cx, geom.cy)


def registered_ray(u, v, geom):
    """The SDK software D2C target has distortion disabled; use the ideal RGB K."""
    u, v = np.broadcast_arrays(u, v)
    return np.stack(((u-geom.cx)/geom.fx, (v-geom.cy)/geom.fy), axis=-1)


def _mount_parameters(mount):
    try:
        values = tuple(float(mount[k]) for k in
                       ("camera_x_m", "camera_y_m", "camera_height_m", "pitch_down_deg", "roll_indicator_deg"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("missing optical-to-rear-axle mount") from exc
    if not all(math.isfinite(v) for v in values) or values[2] <= 0 or max(abs(a) for a in values[3:]) >= 90:
        raise ValueError("invalid optical-to-rear-axle mount")
    return values


def to_base(xyz, mount):
    """Optical right/down/forward metres to axle forward/left/up metres."""
    x, y, h, pitch, roll = _mount_parameters(mount)
    return np.asarray(xyz, dtype=np.float64) @ _rotation(pitch, roll).T + (x, y, h)


@lru_cache(maxsize=4)
def _sample_rays(geom):
    # At full resolution this gives a 320 x 180 sample. Holes are never filled.
    step = max(1, min(geom.width // 320, geom.height // 180))
    v, u = np.mgrid[:geom.height:step, :geom.width:step]
    rays = registered_ray(u, v, geom)
    rays = np.concatenate((rays, np.ones(rays.shape[:2] + (1,))), axis=2)
    # The detector sees the raw, distorted RGB camera. Compare person boxes in
    # that raw pixel domain, without bending the already rectified depth twice.
    raw_uv = cv2.projectPoints(rays.reshape(-1, 3), np.zeros(3), np.zeros(3),
                               geom.matrix(), np.asarray(geom.distortion))[0].reshape(v.shape+(2,))
    return step, raw_uv[..., 0], raw_uv[..., 1], rays


@lru_cache(maxsize=8)
def _floor_witness(geom, mount_values, height):
    """Project a low clearance witness above each floor cell into the depth image."""
    rows, cols = np.indices(GRID_SHAPE)
    x = X_MIN + (cols+.5)*RESOLUTION
    y = Y_MIN + (rows+.5)*RESOLUTION
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, height)))
    mx, my, mz, pitch, roll = mount_values
    optic = (points - (mx, my, mz)) @ _rotation(pitch, roll)
    zs = optic[:, 2]
    forward = np.flatnonzero(zs > .15)
    uv = (optic[forward, :2] / zs[forward, None]) * (geom.fx, geom.fy) + (geom.cx, geom.cy)
    inside = ((uv[:, 0] >= 0) & (uv[:, 0] <= geom.width-1)
              & (uv[:, 1] >= 0) & (uv[:, 1] <= geom.height-1))
    idx = forward[inside]
    px = np.rint(uv[inside]).astype(np.int32)
    return idx, px[:, 1], px[:, 0], zs[idx]


def floor_witness_heights(mount,floor_top):
    low=max(.08,floor_top+.04)
    secondary=float(mount.get('secondary_floor_witness_m',low))
    if not (math.isfinite(secondary) and 0<secondary<=.20):
        raise ValueError('invalid secondary floor witness height')
    return (low,secondary) if secondary>low else (low,)


@lru_cache(maxsize=8)
def _floor_depth_lookup(geom, values, height):
    """The depth pixel and the smallest admissible millimetre reading for each cell."""
    cells, py, px, expected = _floor_witness(geom, values, height)
    pixels = np.full((*GRID_SHAPE, 2), -1, np.int16)
    pixels.reshape(-1, 2)[cells, 0] = px
    pixels.reshape(-1, 2)[cells, 1] = py
    # Invert the original mm * .001 comparison, including exact metre boundaries.
    metres = np.arange(_MAX_DEPTH_MM + 1, dtype=np.float64) * .001
    minimum = np.full(GRID_SHAPE, _MAX_DEPTH_MM + 1, np.uint16)
    minimum.ravel()[cells] = np.maximum(_MIN_DEPTH_MM, np.searchsorted(metres, expected))
    return pixels, minimum


def floor_witness_mask(geom,values,heights,depth=None):
    """Require all requested rays; an upper ray never substitutes for the low ray."""
    result=None
    for height in heights:
        if depth is not None and depth.dtype == np.uint16 and max(geom.width, geom.height) < 32767:
            pixels, minimum = _floor_depth_lookup(geom, values, height)
            observed = cv2.remap(depth, pixels, None, cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid = (observed >= minimum) & (observed <= _MAX_DEPTH_MM)
        else:
            idx,py,px,expected=_floor_witness(geom,values,height)
            valid=np.zeros(GRID_SHAPE,bool)
            if depth is None:
                valid.ravel()[idx]=True
            else:
                observed=depth[py,px]
                valid.ravel()[idx]=(observed>=_MIN_DEPTH_MM)&(observed<=_MAX_DEPTH_MM)&(observed*.001>=expected)
        if result is None:
            result=valid
        else:
            result &= valid
    return result


def make_grid(depth, geom, mount, person_boxes=()):
    """Single-view grid. Free requires a measured floor return plus a traversing low ray.

    Higher rays alone cannot clear floor, and invalid or unseen cells stay unknown.
    Measured obstacle endpoints take precedence; people are instantaneous collision
    endpoints, never excluded to make a path toward them.
    """
    if depth.dtype != np.uint16 or depth.shape != (geom.height, geom.width):
        raise ValueError("expected a uint16 millimetre depth image of calibrated size")
    values = _mount_parameters(mount)
    floor_top = float(mount.get("max_ground_height_m", .035))
    below = float(mount.get("max_ground_below_m", .08))
    floor_limit = float(mount.get("max_ground_depth_m", 4.))
    if not (0 <= floor_top < .10 and 0 <= below < .25 and 0 < floor_limit <= 20):
        raise ValueError("invalid ground model thresholds")
    step, u, v, rays = _sample_rays(geom)
    d = depth[::step, ::step].astype(np.float64)*.001
    real = (d >= _MIN_DEPTH_MM * .001) & (d <= _MAX_DEPTH_MM * .001)
    points = to_base(rays * d[..., None], mount)
    x, y, h = np.moveaxis(points, -1, 0)
    cols = np.floor((x-X_MIN)/RESOLUTION).astype(np.int32)
    rows = np.floor((y-Y_MIN)/RESOLUTION).astype(np.int32)
    inside = real & (cols >= 0) & (cols < GRID_SHAPE[1]) & (rows >= 0) & (rows < GRID_SHAPE[0])
    floor = inside & (d <= floor_limit) & (h >= -below) & (h <= floor_top)
    obstacle = inside & (h > floor_top) & (h <= _BODY_TOP_M)
    # A high observable torso can be the only visible part of a nearby person.
    # Only coherent measured torso distances may extend the collision band.
    for box in person_boxes:
        b = np.asarray(box, dtype=np.float64)
        if b.shape != (4,) or not np.isfinite(b).all() or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
            continue
        left, top, right, bottom = b * (geom.width, geom.height, geom.width, geom.height)
        torso = (inside & (h > floor_top) & (u >= left+.35*(right-left)) & (u < left+.65*(right-left))
                 & (v >= top+.30*(bottom-top)) & (v < top+.55*(bottom-top)))
        if torso.any():
            center = np.median(d[torso])
            obstacle |= torso & (np.abs(d-center) <= .15)

    grid = np.full(GRID_SHAPE, -1, dtype=np.int8)
    if floor.any():
        floor_cells = np.zeros(GRID_SHAPE, dtype=bool)
        floor_cells[rows[floor], cols[floor]] = True
        witnesses=floor_witness_mask(geom,values,floor_witness_heights(mount,floor_top),depth)
        grid[floor_cells & witnesses] = 0
    if obstacle.any():
        # A tall return can block a path whose floor is visible below it. Keep
        # the shadow behind the nearest collision-height return unknown.
        bearings = np.arctan2(y-values[1], x-values[0])
        width = np.pi/360.  # Half degree per bin.
        bins = np.clip(((bearings+np.pi)/width).astype(np.int32), 0, 719)
        nearest = np.full(720, np.inf)
        np.minimum.at(nearest, bins[obstacle], np.hypot(x[obstacle]-values[0], y[obstacle]-values[1]))
        fr, fc = np.nonzero(grid == 0)
        dx = X_MIN + (fc+.5)*RESOLUTION - values[0]
        dy = Y_MIN + (fr+.5)*RESOLUTION - values[1]
        fb = np.clip(((np.arctan2(dy, dx)+np.pi)/width).astype(np.int32), 0, 719)
        shadow = np.hypot(dx, dy) > nearest[fb]
        grid[fr[shadow], fc[shadow]] = -1
        grid[rows[obstacle], cols[obstacle]] = 1
    return grid


def _finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _positive_id(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value > 0


def _index_unique(table, key, value):
    # Never let file order choose the owner of duplicated observation keys.
    if key in table and table[key] != value:
        table[key] = None
    else:
        table[key] = value


def archive_events(run):
    """Use original pair times and CAP IDs; duplicate/conflicting joins stay absent."""
    captures = {}
    reverse = {}
    observations = []
    measurements = []
    wheel_samples = {}
    with (Path(run) / 'events.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            kind = row.get('event')
            if kind == 'capture':
                stamp = row.get('captured_at')
                cap = row.get('capture_id')
                gen = (row.get('camera_timing') or {}).get('capture_generation')
                if not (_positive_id(cap) and _finite_number(stamp) and _finite_number(gen)
                        and gen >= 0 and int(gen) == gen):
                    continue
                key = (int(gen), stamp)
                _index_unique(captures, key, cap)
                _index_unique(reverse, (cap, stamp), key)
            elif kind == 'target' and isinstance(row.get('target'), dict):
                # Retain only what spatial diagnostics consume, not every profiling field.
                observations.append({name: row.get(name) for name in
                                     ('target', 'candidates', 'correction', 'reacquire')})
            elif kind == 'range' and isinstance(row.get('range'), dict):
                measurements.append(row['range'])
            elif kind == 'feedback' and _finite_number(row.get('timestamp')):
                sample = {name: row.get(name) for name in
                          ('timestamp', 'left_rpm', 'right_rpm', 'wheel_feedback_accepted')}
                _index_unique(wheel_samples, sample['timestamp'], sample)
    def capture_key(obs, stamp):
        cap = obs.get('capture_id')
        if 'capture_generation' in obs:
            gen = obs['capture_generation']
            if not _finite_number(gen) or gen < 0 or int(gen) != gen:
                return None
            key = int(gen), stamp
        else:
            key = reverse.get((cap, stamp))
        return key if key is not None and _positive_id(cap) and captures.get(key) == cap else None

    targets, ranges = {}, {}
    for item in observations:
        t = item['target']
        key = capture_key(t, t.get('captured_at'))
        if key is not None:
            _index_unique(targets, key, item)
    for r in measurements:
        key = capture_key(r, r.get('roi_timestamp'))
        if key is not None and r.get('sampled_at') == key[1]:
            _index_unique(ranges, key, r)
    times = sorted(wheel_samples)
    return {'captures': {key: cap for key, cap in captures.items() if cap is not None},
            'targets': {key: item for key, item in targets.items() if item is not None},
            'ranges': {key: r for key, r in ranges.items() if r is not None},
            'feedback': (times, [wheel_samples[t] for t in times])}


def wheel_at(feedback, stamp):
    """Compare with actual most recent feedback at/before exposure, never a command."""
    times, rows = feedback
    out = dict(wheel_source='no_prior_feedback', wheel_sampled_at=None, wheel_age_ms=None,
               wheel_left_rpm=None, wheel_right_rpm=None)
    index = bisect_right(times, stamp) - 1
    if index < 0:
        return out
    age = stamp - times[index]
    out.update(wheel_age_ms=age * 1000., wheel_sampled_at=times[index])
    if age > .35:
        out['wheel_source'] = 'stale_prior_feedback'
        return out
    sample = rows[index]
    if (not sample or sample.get('wheel_feedback_accepted') is not True
            or not all(_finite_number(sample.get(side)) for side in ('left_rpm', 'right_rpm'))):
        out['wheel_source'] = 'unusable_feedback'
        return out
    out.update(wheel_source='measured_at_or_before_capture', wheel_left_rpm=sample['left_rpm'],
               wheel_right_rpm=sample['right_rpm'])
    return out


def _valid_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(_finite_number(x) for x in box)
            and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)


def person_boxes_for(event):
    if not event or not isinstance(event.get('candidates'), list):
        return []
    return [person['bbox'] for person in event['candidates']
            if isinstance(person, dict) and _valid_box(person.get('bbox'))]


def _bbox_matches(a, b):
    return _valid_box(a) and _valid_box(b) and np.allclose(a, b, rtol=0., atol=1e-6)


def _matching_range(event, target):
    if not event:
        return None
    if (event.get('binding') != target['binding'] or event.get('session_id') != target['session_id']
            or event.get('capture_id') != target.get('capture_id')
            or not _finite_number(target.get('captured_at'))
            or event.get('roi_timestamp') != target['captured_at']
            or event.get('sampled_at') != target['captured_at']
            or event.get('longitudinal_qualified') is not True
            or not _bbox_matches(event.get('source_bbox'), target['bbox'])):
        return None
    z = event.get('distance_m')
    return float(z) if _finite_number(z) and z > 0 else None


class _TargetPixelMap:
    """Raw RGB integer pixel -> rounded, registered depth index for one calibration.

    Build only the 32x32 tiles a torso or flank actually requests. Store
    addresses, never depth values; every lookup samples the passed exposure.
    """
    tile = 32

    def __init__(self, geom):
        self.geom = geom
        h, w = geom.height, geom.width
        self.indices = np.empty((h,w), np.int32 if h*w <= 2**31-1 else np.int64)
        self.ready = np.zeros(((h+self.tile-1)//self.tile,(w+self.tile-1)//self.tile),bool)
        self.lock = threading.Lock()

    def _fill(self, row, col):
        g, size = self.geom, self.tile
        y0, x0 = row*size, col*size
        y1, x1 = min(y0+size,g.height), min(x0+size,g.width)
        v,u = np.mgrid[y0:y1,x0:x1]
        mapped = raw_to_registered(np.stack((u,v),axis=-1),g)
        bounded = np.isfinite(mapped).all(axis=-1) & (np.abs(mapped) < 2**30).all(axis=-1)
        ij = np.rint(np.where(bounded[...,None],mapped,0.)).astype(np.int64)
        x,y = ij[...,0],ij[...,1]
        inside = bounded & (x>=0) & (x<g.width) & (y>=0) & (y<g.height)
        self.indices[y0:y1,x0:x1] = np.where(inside,y*g.width+x,-1)
        self.ready[row,col] = True

    def window(self, left, top, right, bottom):
        size = self.tile
        r0, c0 = top//size, left//size
        flags = self.ready[r0:(bottom+size-1)//size,c0:(right+size-1)//size]
        with self.lock:
            if not flags.all():
                for row,col in np.argwhere(~flags):
                    self._fill(r0+int(row),c0+int(col))
        return self.indices[top:bottom,left:right]


@lru_cache(maxsize=1)
def _target_pixel_map(geom):
    return _TargetPixelMap(geom)


def _sample_raw_rect(depth, geom, rect):
    """Sample an RGB-domain region in the ideal software-D2C raster; keep holes."""
    h, w = depth.shape
    x0, y0, x1, y1 = rect
    left = max(0, int(x0*w))
    top = max(0, int(y0*h))
    right = min(w, int(math.ceil(x1*w)))
    bottom = min(h, int(math.ceil(y1*h)))
    if right <= left or bottom <= top:
        return np.empty((0, 0), dtype=depth.dtype), left, top
    indices = _target_pixel_map(geom).window(left,top,right,bottom)
    roi = depth.reshape(-1)[indices]
    roi[indices < 0] = 0
    return roi, left, top


def _flank_separation(depth, geom, box, z):
    # Weak depth-only support for foreground ownership. Look just *outside*
    # the full silhouette at torso height, not inside its shoulders.
    l, t, r, b = box
    dx, dy = r-l, b-t
    for x0, x1 in ((l-.20*dx, l-.02*dx), (r+.02*dx, r+.20*dx)):
        region, _, _ = _sample_raw_rect(depth, geom, (x0, t+.30*dy, x1, t+.55*dy))
        values = region[(region >= _MIN_DEPTH_MM) & (region <= _MAX_DEPTH_MM)]
        if values.size >= max(9, region.size*.50) and np.median(values)*.001 > z+max(.15,.10*z):
            return True
    return False


def _edge_direction(box):
    left = box[0] <= .015
    right = box[2] >= .985
    return int(left)-int(right)


def _edge_foreground(depth, geom, box, direction, ref, central_z):
    """Verify an independently selected edge range against original paired pixels."""
    left, top, right, bottom = box
    height = bottom-top
    region, left, top = _sample_raw_rect(depth, geom, (left, top+.15*height, right, top+.90*height))
    if min(region.shape) < 8:
        return None
    tolerance_mm = max(100., 80.*ref)
    compatible = ((region >= _MIN_DEPTH_MM) & (region <= _MAX_DEPTH_MM)
                  & (np.abs(region.astype(np.int32)-ref*1000.) <= tolerance_mm))
    sy, sx = (math.ceil(n/64) for n in region.shape)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(compatible[::sy, ::sx].astype(np.uint8))
    rows, cols = labels.shape
    eligible = []
    for label, (x, y, w, h, count) in enumerate(stats[1:], 1):
        gap = x if direction > 0 else cols-x-w
        if (count < max(9, .10*labels.size) or h < .60*rows or w < .10*cols
                or y > .40*rows or gap > .12*cols):
            continue
        r0, c0 = y*sy, x*sx
        r1, c1 = min((y+h)*sy, region.shape[0]), min((x+w)*sx, region.shape[1])
        ys = np.arange(r0, r1)//sy
        xs = np.arange(c0, c1)//sx
        # A large sampled component must still occupy real, dense current pixels.
        support = (labels[ys[:, None], xs[None, :]] == label) & compatible[r0:r1, c0:c1]
        if np.count_nonzero(support) < max(9, .16*region.size):
            continue
        z = float(np.median(region[r0:r1, c0:c1][support]))*.001
        if abs(z-ref) <= tolerance_mm*.001 and central_z-z >= max(.35, .15*central_z):
            eligible.append((support, left+c0, top+r0, z))
    return eligible[0] if len(eligible) == 1 else None


def _project_target(out, geom, mount, supported, left, top, z, confidence):
    # Project the measured median along a ray with actual support.
    rows, cols = supported.shape
    y, x = (rows-1)//2, (cols-1)//2
    # For even dimensions this is the first nearest pixel in row-major order,
    # matching argmin's tie rule. Depth holes still require a real supported ray.
    if not supported[y, x]:
        vy, vx = np.nonzero(supported)
        dist2 = (vx-(cols-1)*.5)**2 + (vy-(rows-1)*.5)**2
        i = int(np.argmin(dist2))
        y, x = int(vy[i]), int(vx[i])
    u, v = x+left, y+top
    ideal = np.rint(raw_to_registered(np.array([u, v]), geom)).astype(int)
    ray = np.asarray(registered_ray(ideal[0], ideal[1], geom), dtype=float).reshape(2)
    xyz = np.array([ray[0]*z, ray[1]*z, z])
    base_xyz = np.asarray(to_base(xyz.reshape(1, 3), mount), dtype=float).reshape(3)
    out.update(target_status='valid', target_confidence=confidence, torso_z_m=z,
               target_optical_xyz=xyz.tolist(), target_base_xyz=base_xyz.tolist(),
               target_xy=base_xyz[:2].tolist(), torso_pixel_uv=[u, v], torso_registered_pixel_uv=ideal.tolist())
    return out


def _range_confirmed_torso(depth, geom, box, torso, valid, ref):
    """Recover a coherent nearer torso, never a wall behind a nearer layer."""
    if min(torso.shape)<8:
        return None
    band=max(100.,80.*ref)
    # A coherent layer selected by another range producer may itself be the
    # background. Reject material evidence of a closer competing surface.
    if np.count_nonzero(valid & (torso<1000.*ref-band)) > .08*np.count_nonzero(valid):
        return None
    support=valid & (np.abs(torso.astype(np.int32)-1000.*ref)<=band)
    if np.count_nonzero(support)<.50*support.size:
        return None
    _,labels,stats,_=cv2.connectedComponentsWithStats(support.astype(np.uint8),connectivity=8)
    if len(stats)<2:
        return None
    label=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    _,_,width,height,count=stats[label]
    rows,cols=support.shape
    if (count<.50*support.size or height<.72*rows or width<.40*cols
            or count<.75*width*height):
        return None
    component=labels==label
    z=float(np.median(torso[component]))*.001
    left,top,right,bottom=box
    dx,dy=right-left,bottom-top
    # Demand clear separation on BOTH side bands. An adjacent continuous wall
    # at the same range is not an independent foreground observation.
    for x0,x1 in ((left-.20*dx,left-.02*dx),(right+.02*dx,right+.20*dx)):
        flank,_,_=_sample_raw_rect(depth,geom,(x0,top+.30*dy,x1,top+.55*dy))
        seen=(flank>=_MIN_DEPTH_MM)&(flank<=_MAX_DEPTH_MM)
        count_seen=np.count_nonzero(seen)
        if (count_seen<max(9,.50*flank.size) or np.count_nonzero(
                seen & (flank>1000.*(max(ref,z)+max(.20,.12*ref)))) < .80*count_seen):
            return None
    return component,z


def _measure_torso(depth, geom, rect):
    region, left, top = _sample_raw_rect(depth, geom, rect)
    valid = (region >= _MIN_DEPTH_MM) & (region <= _MAX_DEPTH_MM)
    count = int(np.count_nonzero(valid))
    fraction = count / region.size if region.size else 0.
    if count < 9 or fraction < .50:
        return region, left, top, valid, count, fraction, None, None
    z = float(np.median(region[valid])) / 1000.
    supported = valid & (np.abs(region.astype(float) - z*1000.) <= max(100., 80.*z))
    return region, left, top, valid, count, fraction, z, supported


class LatestTorsoPixels:
    """One detection's cropped pixel measurements, owned by the metric worker."""
    def __init__(self):
        self.source = None
        self.depth = None
        self.geometry = self.rect = self.measurement = None

    def measure(self, source, depth, geom, rect):
        if (self.source is source and self.depth is not None and self.depth() is depth
                and self.geometry == geom and self.rect == rect):
            return self.measurement
        self.measurement = _measure_torso(depth, geom, rect)
        self.source, self.depth = source, weakref.ref(depth)
        self.geometry, self.rect = geom, rect
        return self.measurement


def target_observation(depth, geom, mount, target_event, range_event=None, *, edge_continuity=None,
                       continuing_owner=False, torso_pixels=None):
    """Return a measured surface point, with optional verified live edge continuity.

    The standalone torso path has no previously bound live identity. The live
    caller supplies whether that continuity was verified for this capture.
    An independently verified existing owner can supply geometry during an
    appearance review. Any ambiguous or overlapping measurement still fails.
    """
    out = dict(target_status='no_same_capture_target', target_confidence='unavailable',
               target_source='exact_capture_target_and_registered_depth',
               target_track_id=None, target_binding=None, target_session_id=None, target_bbox=None,
               target_detector_score=None, torso_valid_fraction=None, torso_z_m=None, torso_pixel_uv=None,
               torso_registered_pixel_uv=None,
               target_optical_xyz=None, target_base_xyz=None, target_xy=None, range_reference_m=None,
               target_edge_direction=0)
    if not target_event or not isinstance(target_event.get('target'), dict):
        return out
    t = target_event['target']
    box = t.get('bbox')
    out.update(target_track_id=t.get('track_id'), target_binding=t.get('binding'),
               target_session_id=t.get('session_id'), target_bbox=box if _valid_box(box) else None)
    if (not all(_positive_id(t.get(key)) for key in ('track_id', 'binding', 'session_id', 'capture_id'))
            or not _finite_number(t.get('captured_at')) or not _valid_box(box)
            or t.get('detected') is not True or t.get('status') != 'following'):
        out['target_status'] = 'unbound_or_unobserved'
        return out
    edge = _edge_direction(box)
    out['target_edge_direction'] = edge
    live_edge = edge and edge_continuity is not None
    people = target_event.get('candidates') or []
    selected = [p for p in people if isinstance(p, dict) and p.get('track_id') == t['track_id']]
    review = target_event.get('reacquire') or {}
    if ((t.get('provisional') is not False and not continuing_owner)
            or t.get('occluded') or t.get('ambiguous')
            or t.get('appearance_status') in ('rejected', 'contradicted')
            or ((target_event.get('correction') or {}).get('pending') and not continuing_owner)
            or (review.get('crossing_owner') or {}).get('held')
            or (review.get('association_review') or {}).get('active')
            or len(selected) != 1 or selected[0].get('ambiguous') is not False
            or not _bbox_matches(selected[0].get('bbox'), box)):
        out['target_status'] = 'ambiguous_identity'
        return out
    score = selected[0].get('confidence')
    out['target_detector_score'] = float(score) if _finite_number(score) else None
    x0, y0, x1, y1 = box
    # Inner central torso, excluding the silhouette edge, legs and most background.
    dx, dy = x1 - x0, y1 - y0
    x0, y0, x1, y1 = x0 + .35*dx, y0 + .30*dy, x0 + .65*dx, y0 + .55*dy
    for p in people:
        if not isinstance(p, dict) or p is selected[0] or not _valid_box(p.get('bbox')):
            continue
        a, b, c, d = p['bbox']
        overlap = max(0., min(c, x1) - max(a, x0)) * max(0., min(d, y1) - max(b, y0))
        if overlap > .20*(x1 - x0)*(y1 - y0):
            out['target_status'] = 'overlapping_person_on_torso'
            return out
        if live_edge:
            box_left, box_top, box_right, box_bottom = box
            visible_overlap = (max(0., min(c, box_right)-max(a, box_left))
                               * max(0., min(d, box_bottom)-max(b, box_top)))
            if visible_overlap > .20*min(dx*dy, (c-a)*(d-b)):
                out['target_status'] = 'overlapping_person_on_edge'
                return out
    if depth is None or geom is None:
        out['target_status'] = 'no_registered_depth'
        return out
    if live_edge and (not edge_continuity or t.get('lateral_source') or t.get('resume_search_origin')
                 or t.get('withdrawal_kind') or review.get('near_field_occluded')):
        out['target_status'] = 'edge_identity_unconfirmed'
        return out
    ref = _matching_range(range_event, t)
    if live_edge and range_event is not None and (ref is None or range_event.get('longitudinal_reason') not in
                                                 ('selected_edge_layer', 'current_scalar_support')):
        out['target_status'] = 'edge_range_unqualified'
        return out
    rect = (x0, y0, x1, y1)
    measured = (_measure_torso(depth, geom, rect) if torso_pixels is None
                else torso_pixels.measure(target_event, depth, geom, rect))
    region, left, top, valid, count, fraction, z, supported = measured
    out['torso_valid_fraction'] = fraction
    if z is None:
        out['target_status'] = 'sparse_torso_depth'
        return out
    out['torso_z_m'] = z
    # A substantial second depth layer, or disagreement with independently selected
    # in-frame ROI pixels, can indicate a foreground occluder or visible background.
    out['range_reference_m'] = ref
    if live_edge and ref is not None and range_event.get('longitudinal_reason') == 'selected_edge_layer':
        sample = _edge_foreground(depth, geom, box, edge, ref, z)
        if sample is not None:
            return _project_target(out, geom, mount, *sample, 'edge_component_and_logged_range_agree')
        out['target_status'] = 'edge_foreground_unverified'
        return out
    if np.count_nonzero(supported) < .75*count:
        if not edge and ref is not None and range_event.get('longitudinal_reason')=='current_scalar_support':
            # The original same-CAP association/bbox/clock checks ran above.
            # A second person inside the full box makes this fallback ambiguous.
            l,t,r,b=box
            overlaps=any(max(l,p['bbox'][0])<min(r,p['bbox'][2]) and
                         max(t,p['bbox'][1])<min(b,p['bbox'][3]) for p in people
                         if isinstance(p,dict) and p is not selected[0] and _valid_box(p.get('bbox')))
            recovered=None if overlaps else _range_confirmed_torso(depth,geom,box,region,valid,ref)
            if recovered is not None:
                component,foreground_z=recovered
                return _project_target(out,geom,mount,component,left,top,foreground_z,
                                       'range_confirmed_foreground_component')
        out['target_status'] = 'mixed_torso_depth'
        return out
    if ref is not None and abs(ref-z) > max(.20, .15*z):
        out['target_status'] = 'range_disagreement'
        return out
    if (ref is None or live_edge) and not _flank_separation(depth, geom, box, z):
        out['target_status'] = 'foreground_ownership_unverified'
        return out
    confidence = 'torso_and_logged_range_agree' if ref is not None else 'torso_separated_from_flank'
    return _project_target(out, geom, mount, supported, left, top, z, confidence)


def _read_depth_index(run):
    folder = run / 'obstacle_preview' / 'depth_raw'
    records = {}
    mounts = {}
    issues = Counter()
    for stem in ('frames', 'stopped_frames'):
        index = folder / (stem + '.jsonl')
        if not index.is_file():
            continue
        with index.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                source = row.get('registered_depth_source') or row
                generation, stamp = source.get('capture_generation'), source.get('sampled_at')
                if (type(generation) != int or generation < 0 or not _finite_number(stamp)
                        or stamp != row.get('sampled_at')):
                    issues['missing_or_conflicting_depth_clock'] += 1
                    continue
                key = generation, stamp
                binding = row.get('camera_binding') or {}
                serial = (binding.get('device') or {}).get('serial')
                ground = (row.get('report') or {}).get('ground_filter') or {}
                m = ground.get('mount')
                if isinstance(m, dict) and serial and ground.get('device_serial', serial) == serial:
                    _index_unique(mounts, (generation, serial), m)
                # The normal archive can reference exactly the same PNG as the stopped index.
                fields = ('file', 'encoding', 'unit', 'invalid_value', 'camera_binding')
                item = {name: row.get(name) for name in fields}
                if key in records:
                    original, sources = records[key]
                    sources.append(stem)
                    if original != item:
                        records[key] = (None, sources)
                else:
                    records[key] = (item, [stem])
    return folder, records, mounts, issues


def _gray_index(run):
    folder = run / 'vio_recording'
    path = folder / 'gray_index.csv'
    raw = folder / 'gray8.bin'
    rows = {}
    issues = Counter()
    if not path.is_file() or not raw.is_file():
        return raw, rows, issues
    size = raw.stat().st_size
    last_end = 0
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            try:
                cap = int(row['capture_frame_id'])
                gen = int(row['camera_generation'])
                stamp = float(row['pair_monotonic_s'])
                w, h = int(row['width']), int(row['height'])
                sw, sh = int(row['source_width']), int(row['source_height'])
                offset, length = int(row['offset']), int(row['bytes'])
                end = offset + length
            except (KeyError, TypeError, ValueError):
                issues['invalid_gray_row'] += 1
                continue
            if not (cap > 0 and gen >= 0 and math.isfinite(stamp) and 0 < w <= 4096 and 0 < h <= 4096
                    and (w, h) == ((sw + 1)//2, (sh + 1)//2) and length == w*h
                    and last_end <= offset and end <= size):
                issues['invalid_gray_index_or_pixels'] += 1
                continue
            last_end = end
            _index_unique(rows, (gen, stamp, cap), (w, h, offset, length, sw, sh))
    return raw, rows, issues


def _read_depth(folder, item):
    name = item.get('file')
    if (not isinstance(name, str) or not name or Path(name).name != name
            or Path(name).suffix.lower() != '.png'):
        raise ValueError('invalid_depth_path')
    if (item['encoding'], item['unit'], item['invalid_value']) != ('uint16_png', 'mm', 0):
        raise ValueError('invalid_depth_encoding')
    path = folder / name
    if not path.is_file() or path.is_symlink():
        raise ValueError('missing_or_invalid_depth_file')
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError('invalid_depth_pixels')
    return depth


def _preview(path, gray_path, gray_info, row, grid, observation):
    # The image remains in raw RGB pixel coordinates; the map looks forward from the axle.
    view = np.full((295, 820, 3), 26, np.uint8)
    if gray_info:
        w, h, offset, size, source_width, source_height = gray_info
        with gray_path.open('rb') as stream:
            stream.seek(offset)
            pixels = np.frombuffer(stream.read(size), dtype=np.uint8)
        if pixels.size != size:
            raise ValueError('gray file changed while replaying')
        frame = cv2.cvtColor(pixels.reshape(h, w), cv2.COLOR_GRAY2BGR)
        box = observation['target_bbox']
        if box:
            a,b,c,d = box
            color = (70,220,60) if observation['target_xy'] is not None else (0,170,240)
            cv2.rectangle(frame,(round(a*(w-1)),round(b*(h-1))),(round(c*(w-1)),round(d*(h-1))),color,2)
        pixel = observation.get('torso_pixel_uv')
        if pixel is not None:
            cv2.circle(frame, (round(pixel[0]*w/source_width), round(pixel[1]*h/source_height)),
                       4, (230,30,255), 2)
        scale = min(470/w, 235/h)
        frame = cv2.resize(frame, (max(1,round(scale*w)), max(1,round(scale*h))))
        fh,fw = frame.shape[:2]
        view[24:24+fh,:fw] = frame
    else:
        cv2.putText(view, 'No same-CAP gray', (20,140), 0, .65, (200,200,200), 1)
    palette = np.array([[65,65,65],[214,221,216],[50,85,235]],np.uint8)
    display = palette[np.flip(grid.T,(0,1)).astype(int)+1].copy()
    def dot(x, y, color):
        col = grid.shape[0]-1-math.floor((y-Y_MIN)/RESOLUTION)
        line = grid.shape[1]-1-math.floor((x-X_MIN)/RESOLUTION)
        if 0 <= col < display.shape[1] and 0 <= line < display.shape[0]:
            cv2.circle(display, (col,line), 2, color, -1)
    dot(0, 0, (255,180,50))
    if observation['target_xy'] is not None:
        dot(*observation['target_xy'], (235,20,255))
    scale = min(290/display.shape[1],227/display.shape[0])
    display = cv2.resize(display,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
    h,w = display.shape[:2]; view[24:24+h,480:480+w] = display
    texts = [(4,17,f"CAP {row['capture_id']}    {row['target_status']}"),
             (480,17,'Front up, left left'),
             (480,270,'gray unknown / light free / red occupied'),
             (4,277,'Wheel L/R (rpm): ' + str(row['wheel_left_rpm']) + ' / ' + str(row['wheel_right_rpm']))]
    for x,y,title in texts:
        cv2.putText(view, title, (x,y), cv2.FONT_HERSHEY_SIMPLEX, .43, (250,250,250), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), view):
        raise OSError('could not save ' + str(path))


def _select_preview_ids(captures, targets, depths, grays, requested):
    if requested is not None:
        return set(requested)
    exact = [cap for key,cap in sorted(captures.items())
             if key in targets and key in depths and grays.get((*key,cap))]
    return {exact[0], exact[len(exact)//2], exact[-1]} if exact else set()


def _csv_value(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False) if isinstance(value, (list, tuple, dict)) else value


@contextmanager
def _publish_lock(output):
    if os.name == "nt":
        import msvcrt
        with (output/".publish.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        directory = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            yield
        finally:
            os.close(directory)


def _publish(stage, output, previews):
    """Serialize writers and replace only previews listed in our previous manifest."""
    output.mkdir(parents=True, exist_ok=True)
    with _publish_lock(output):
        previous = set()
        manifest = output / 'summary.json'
        if manifest.is_file():
            last = json.loads(manifest.read_text(encoding='utf-8'))
            if isinstance(last, dict) and last.get('schema') == 'attue.perception.v1':
                previous = {name for name in last.get('previews', []) if isinstance(name, str)
                            and re.fullmatch(r'cap_[0-9]+(?:_g[0-9]+_t-?[0-9]+\.[0-9]+)?\.png', name)}
        dest = output / 'previews'
        dest.mkdir(exist_ok=True)
        for name in previews:
            os.replace(stage / 'previews' / name, dest / name)
        for name in ('frames.csv', 'snapshots.npz', 'summary.json'):
            os.replace(stage / name, output / name)
        for name in previous.difference(previews):
            (dest / name).unlink(missing_ok=True)


def generate(run, output, caps=None, mount_path=None):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output == run or run in output.parents:
        raise ValueError('choose an output outside the input recording')
    events = archive_events(run)
    captures, targets = events['captures'], events['targets']
    if not captures:
        raise ValueError('no unambiguous capture events')
    folder, depth_rows, mounts, issues = _read_depth_index(run)
    gray_path, gray_rows, gray_issues = _gray_index(run)
    issues.update(gray_issues)
    explicit = None
    if mount_path is not None:
        explicit = json.loads(Path(mount_path).read_text(encoding='utf-8'))
        if (not isinstance(explicit,dict) or explicit.get('model','gemini335')!='gemini335'
                or explicit.get('optical_frame','registered_rgb_optical')!='registered_rgb_optical'):
            raise ValueError('mount must describe the Gemini 335 registered RGB optical frame')
    chosen = _select_preview_ids(captures, targets, depth_rows, gray_rows, caps)
    cap_counts = Counter(captures.values())
    dup_sources = sum(len(sources)-1 for _, sources in depth_rows.values())
    grids, data, previews = [], [], []
    target_counts, map_counts = Counter(), Counter()
    same_target = same_gray = same_triple = measured_gray = measured_gray_wheel = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.perception-') as tmp:
        stage = Path(tmp)
        (stage / 'previews').mkdir()
        with (stage/'frames.csv').open('w',encoding='utf-8',newline='') as table:
            writer = None
            for key,cap in sorted(captures.items(), key=lambda item: (item[0][1], item[0][0], item[1])):
                generation, stamp = key
                event, ref = targets.get(key), events['ranges'].get(key)
                gray = gray_rows.get((*key, cap))
                depth = geom = mount = None
                grid = None
                row = dict(capture_id=cap, camera_generation=generation, sampled_at=stamp,
                           grid_index=None, depth_file=None, depth_index_source=None, device_serial=None,
                           mount_source=None, map_status='no_same_capture_depth', map_detail=None,
                           gray_status='exact_capture' if gray else 'no_same_capture_gray',
                           gray_offset=gray[2] if gray else None)
                if key in depth_rows:
                    item, sources = depth_rows[key]
                    row['depth_index_source'] = '+'.join(sources)
                    try:
                        if item is None:
                            raise ValueError('conflicting_depth_records')
                        row['depth_file'] = item['file']
                        binding = item.get('camera_binding') or {}
                        serial = (binding.get('device') or {}).get('serial')
                        row['device_serial'] = serial
                        depth = _read_depth(folder,item)
                        geom = camera_geometry(binding,depth.shape)
                        if gray and gray[4:] != (geom.width, geom.height):
                            gray = None
                            row.update(gray_status='conflicting_source_dimensions',gray_offset=None)
                            issues['conflicting_gray_depth_dimensions'] += 1
                        mount = explicit if explicit is not None else mounts.get((generation,serial))
                        if not mount:
                            raise ValueError('missing_or_conflicting_camera_mount')
                        row['mount_source'] = str(Path(mount_path).resolve()) if explicit else 'same_generation_device_archived_ground_filter'
                        grid = make_grid(depth,geom,mount,person_boxes_for(event))
                        row['map_status'] = 'observed' if np.any(grid!=-1) else 'no_observed_cells'
                    except (ValueError, TypeError, KeyError, cv2.error) as exc:
                        row.update(map_status='invalid_depth_or_geometry',map_detail=str(exc))
                        geom = None
                        grid = np.full(GRID_SHAPE,-1,dtype=np.int8)
                obs = target_observation(depth,geom,mount,event,ref)
                xy = obs['target_xy']
                if grid is not None:
                    if xy is not None:
                        col = math.floor((xy[0]-X_MIN)/RESOLUTION)
                        line = math.floor((xy[1]-Y_MIN)/RESOLUTION)
                        if 0 <= line < grid.shape[0] and 0 <= col < grid.shape[1]:
                            grid[line,col] = 1
                    row['grid_index'] = len(grids)
                    grids.append(grid)
                    data.append((cap,generation,stamp,xy))
                    same_target += int(event is not None)
                    same_gray += int(gray is not None)
                    same_triple += int(gray is not None and event is not None)
                row.update(obs)
                row['target_x_m'], row['target_y_m'] = xy if xy is not None else (None,None)
                row.update(wheel_at(events['feedback'],stamp))
                if xy is not None and gray is not None:
                    measured_gray += 1
                    measured_gray_wheel += int(row['wheel_left_rpm'] is not None)
                if writer is None:
                    writer = csv.DictWriter(table,fieldnames=tuple(row))
                    writer.writeheader()
                writer.writerow({k:_csv_value(v) for k,v in row.items()})
                target_counts[row['target_status']] += 1
                map_counts[row['map_status']] += 1
                if cap in chosen:
                    suffix = f'_g{generation}_t{stamp:.9f}' if cap_counts[cap]>1 else ''
                    name = f'cap_{cap}{suffix}.png'
                    _preview(stage/'previews'/name,gray_path,gray,row,
                             grid if grid is not None else np.full(GRID_SHAPE,-1,np.int8),obs)
                    previews.append(name)
        np.savez_compressed(stage/'snapshots.npz',
                            grid=np.stack(grids) if grids else np.empty((0,*GRID_SHAPE),np.int8),
                            capture_id=np.array([v[0] for v in data],np.int64),
                            camera_generation=np.array([v[1] for v in data],np.int64),
                            sampled_at=np.array([v[2] for v in data],np.float64),
                            target_xy=np.array([v[3] if v[3] is not None else [np.nan,np.nan] for v in data],
                                               dtype=np.float64).reshape(-1,2),
                            resolution=RESOLUTION,x_min=X_MIN,y_min=Y_MIN)
        summary = dict(schema='attue.perception.v1',run=str(run),capture_rows=len(captures),
                       snapshot_count=len(grids),depth_index_duplicates=dup_sources,
                       depth_without_capture=len(depth_rows.keys()-captures.keys()),
                       same_capture_depth_target=same_target,same_capture_depth_gray=same_gray,
                       same_capture_depth_target_gray=same_triple,
                       measured_target_with_gray=measured_gray,measured_target_with_gray_and_wheels=measured_gray_wheel,
                       map_status=dict(map_counts),target_status=dict(target_counts),
                       index_issues=dict(issues),previews=previews,
                       preview_caps_not_in_archive=sorted(chosen-set(captures.values())),
                       snapshot_frame='base_link: rear axle, x forward, y left, metres',
                       snapshot_axes='grid[grid_index, floor((y-y_min)/resolution), floor((x-x_min)/resolution)]',
                       occupancy='-1 unknown, 0 observed free evidence, 1 occupied including people; instantaneous, fixed approximate mount',
                       target='observed torso surface in base_link; missing or ambiguous XY are NaN',
                       pixel_domain='raw RGB boxes corrected with Brown distortion to ideal software-aligned RGB depth pixels',
                       wheel='latest feedback at or before capture; rejected or older than 350 ms leaves both RPM blank',
                       local_geometry_only=True)
        (stage/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        _publish(stage, output, previews)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description='Offline Gemini 335 local maps and same-capture target diagnostics')
    parser.add_argument('run',type=Path,help='recording directory containing events.jsonl')
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--caps',help='comma-separated CAPs for preview PNGs only (default: three exact matches)')
    parser.add_argument('--mount',type=Path,help='explicit JSON installation geometry; default uses recorded mount')
    args = parser.parse_args(argv)
    try:
        caps = [int(v) for v in args.caps.split(',')] if args.caps else None
        summary = generate(args.run,args.output,caps,args.mount)
    except (ValueError, OSError) as exc:
        parser.exit(2, f'perception replay failed: {exc}\n')
    print(json.dumps(summary,ensure_ascii=False))


if __name__ == '__main__':
    main()
