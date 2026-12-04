"""Causal local RGB-D odometry and rolling near-field map for the Gemini 335.

BGR (or raw monochrome), ideal RGB-registered millimetre depth, device us,
monotonic exposure seconds and all available raw RGB person boxes enter here.
The worker never opens devices. A camera-generation or localization break starts
a new odometry epoch. This estimator is visual RGB-D PnP; calibrated gyroscope
rotation, when supplied, independently checks a step. No inertial translation
or global map correction is applied to odometry.
"""
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import threading
import time

import cv2
import numpy as np

from . import perception as pc
from . import raster_native
from .static_depth_history import StaticDepthSamples, sparse_static_samples
from .map_depth_filter import NEAR_MM, isolated_samples
from .angular_check import integrate, proper_rotation
from .evidence_map import (Hits, OccupiedRaster, PERSON_WINDOW_MARGIN, change_frame, cleared_by_depth, indices,
                           person_candidates, person_contour_edges, voxel_keys)
from .source_free import SourceFree
from .navigation_shadow import BODY
from .visual_odometry import estimate_step
from .spatial_frames import COLOR, GYRO, camera_mount_edge, compose_planar


ORIGIN = (pc.X_MIN, pc.Y_MIN)
# This archive and live SDK expose independently timed, hardware-paired streams.
# Limit the approximation of pose between the two exposures.
MAX_PAIR_SKEW_US = 4000
HOST_PAIR_TOLERANCE_S = .002
MAX_STEP_S = .35
_HISTORY_TTL = 5.0
_rows, _cols = np.indices(pc.GRID_SHAPE)
_NEAR = ((ORIGIN[0]+(_cols+.5)*pc.RESOLUTION)**2 + (ORIGIN[1]+(_rows+.5)*pc.RESOLUTION)**2
         <= (BODY.radius+.45+pc.RESOLUTION)**2)


@lru_cache(maxsize=1)
def _visual_placeholders():
    """Explicit UNKNOWN geometry for a pose-only result, never a ready map."""
    grid=np.frombuffer(np.full(pc.GRID_SHAPE,-1,np.int8).tobytes(),np.int8).reshape(pc.GRID_SHAPE)
    dynamic=np.frombuffer(bytes(np.prod(pc.GRID_SHAPE)),np.bool_).reshape(pc.GRID_SHAPE)
    background=np.frombuffer(b'',np.float64).reshape(0,3)
    return grid,grid,dynamic,background



@dataclass(frozen=True)
class MappingInput:
    """Image buffers must remain valid and unmodified while retained by the worker.

    person_boxes=None denotes missing detection evidence. An empty tuple denotes
    a completed observation with no person. The caller must supply only timely,
    already-published normalized raw RGB boxes from this generation. gyro_samples
    are already-arrived (device_us, x, y, z) raw gyro rad/s from this same IMU
    epoch; provide a short rolling window covering the previous exposure.
    """
    cap: int
    camera_generation: int
    color_device_us: int
    depth_device_us: int
    color_exposure_s: float
    depth_exposure_s: float
    image: np.ndarray
    depth_mm: np.ndarray
    binding: dict
    person_boxes: object = None
    gyro_samples: tuple = ()
    prepared_layers: object = None  # output of prepare_current for this exact packet/mount
    hub_ready_s: float = None
    grid_started_s: float = None
    grid_finished_s: float = None
    grid_timings: tuple = ()  # (phase, thread CPU ms, wall ms), immutable diagnostics
    capture_source_s: object = None  # original RGB/source-key clock, before any SDK fit alignment
    visual_deadline_s: object = None  # optional late-mask enqueue limit; never a capture timestamp
    visual_mask_received_s: float | None = None
    control_evidence: object = None  # exact-exposure PreparedGrid, attached after projection
    history_isolated: np.ndarray | None = None  # map candidates only, never a change to current layers
    sensor_tf: object = None  # immutable static tree, captured with this camera generation
    imu_generation: int | None = None
    person_edge_evidence: object = None  # source-exposure 3-D returns deferred from static history
    source_depth_valid: bool | None = None  # measured on the exact depth and current raster
    occupied_raster: OccupiedRaster | None = None
    static_depth_samples: StaticDepthSamples | None = None


@dataclass(frozen=True)
class PersonEdgeEvidence:
    points: np.ndarray  # observed axle-frame XYZ (m), exclusively in the following cells
    cells: np.ndarray  # unique current-grid (row, column) pairs


@dataclass(frozen=True)
class MappingResult:
    cap: int
    camera_generation: int
    epoch: int
    color_device_us: int
    depth_device_us: int
    color_exposure_s: float
    depth_exposure_s: float
    published_at: float
    pose: object  # depth-exposure axle pose, or None; odometry x forward, y left, yaw CCW
    color_pose: object
    quality: str
    reason: str
    inliers: int
    reprojection_px: object
    imu_residual_deg: object
    grid: np.ndarray  # current view alone; people retain instantaneous collision occupancy
    static: np.ndarray  # current static plus bounded pose-transformed history in near field
    dynamic: np.ndarray  # occupied person cells, current measurement only
    origin: tuple = ORIGIN
    resolution: float = pc.RESOLUTION
    source: str = "registered_rgbd_pnp"
    source_free_recovered: int = 0
    corroborated_history_cells: int = 0
    mapping_submitted_at: object = None
    mapping_started_at: object = None
    processing_timings: tuple = ()
    imu_check_applied: bool = False


class ExposureClockError(ValueError):
    """One RGB-D pair cannot be used as a timed observation."""


def _validate_clock(p):
    if (not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in
                (p.cap, p.camera_generation, p.color_device_us, p.depth_device_us))
            or p.cap < 0 or p.camera_generation < 0 or min(p.color_device_us, p.depth_device_us) <= 0
            or not all(math.isfinite(v) and v >= 0 for v in (p.color_exposure_s, p.depth_exposure_s))):
        raise ExposureClockError("invalid generation, capture ID or exposure clock")
    skew = p.depth_device_us - p.color_device_us
    if abs(skew) > MAX_PAIR_SKEW_US or abs(p.depth_exposure_s - p.color_exposure_s - skew*1e-6) > HOST_PAIR_TOLERANCE_S:
        raise ExposureClockError("unmatched color/depth exposure clocks")


def _boxes(value):
    if value is None:
        return None
    result = []
    for box in value:
        a = np.asarray(box, dtype=float)
        if (a.shape != (4,) or not np.isfinite(a).all() or
                not (0 <= a[0] < a[2] <= 1 and 0 <= a[1] < a[3] <= 1)):
            raise ValueError("invalid normalized raw RGB person box")
        result.append(tuple(a))
    return tuple(result)


@lru_cache(maxsize=3)
def _rectification(geom):
    shape = ((geom.height+1)//2, (geom.width+1)//2)
    k = geom.matrix()
    k[:2] /= 2.
    xy = cv2.initUndistortRectifyMap(k, np.array(geom.distortion), None, k,
                                      shape[::-1], cv2.CV_16SC2)
    return shape, k, xy


def _gray_mask(image, geom, boxes):
    shape, k, xy = _rectification(geom)
    if image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError("expected original uint8 BGR or gray")
    if image.shape[:2] == (geom.height, geom.width):
        image = image[::2, ::2]
    elif image.ndim != 2 or image.shape != shape:
        raise ValueError("gray dimensions disagree with registered depth geometry")
    if image.ndim == 3:
        if image.shape[2] != 3:
            raise ValueError("expected three BGR channels")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raw = np.full(shape, 255, np.uint8)
    h, w = shape
    for x, y, r, b in boxes or ():
        cv2.rectangle(raw, (int(x*w)-5, int(y*h)-5), (math.ceil(r*w)+5, math.ceil(b*h)+5), 0, -1)
    gray = cv2.remap(image, *xy, cv2.INTER_LINEAR)
    mask = cv2.remap(raw, *xy, cv2.INTER_NEAREST)
    return gray, mask, k


def _step(prev, gray, mask, k):
    old, old_mask, depth = prev
    corners = cv2.goodFeaturesToTrack(old, 320, .012, 6, mask=old_mask, blockSize=5)
    if corners is None or len(corners) < 12:
        return {"status": "insufficient_features"}
    settings = dict(winSize=(21, 21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 22, .01))
    following, f, _ = cv2.calcOpticalFlowPyrLK(old, gray, corners, None, **settings)
    if following is None:
        return {"status": "optical_flow_failed"}
    back, b, _ = cv2.calcOpticalFlowPyrLK(gray, old, following, None, **settings)
    if back is None:
        return {"status": "optical_flow_failed"}
    src, dst = corners[:, 0], following[:, 0]
    h, w = gray.shape
    valid = ((f[:, 0] != 0) & (b[:, 0] != 0) & (np.linalg.norm(back[:, 0]-src, axis=1) <= .8) &
             np.isfinite(dst).all(axis=1) & (dst >= 0).all(axis=1) & (dst <= (w-1, h-1)).all(axis=1))
    src, dst = src[valid], dst[valid]
    x, y = np.rint(dst).astype(int).T
    valid = mask[y, x] != 0
    src, dst = src[valid], dst[valid]
    # Rectified gray was decimated with [::2, ::2], matching ideal depth at twice these coordinates.
    x, y = np.rint(2*src).astype(int).T
    u = (x[:, None]+np.tile([-1, 0, 1], 3)).clip(0, depth.shape[1]-1)
    v = (y[:, None]+np.repeat([-1, 0, 1], 3)).clip(0, depth.shape[0]-1)
    patch = depth[v, u]
    ok = (patch >= 250) & (patch <= 6000)
    count = ok.sum(axis=1)
    order = np.sort(np.where(ok, patch, 65535), axis=1).astype(np.int32)
    row = np.arange(len(order))
    high = (count-1).clip(min=0)
    median = (order[row, high//2]+order[row, count//2]) / 2
    valid = (count >= 5) & (order[row, high]-order[:, 0] <= np.maximum(40., median*.04))
    return estimate_step(src[valid], dst[valid], median[valid]*.001, k, np.zeros(8), gray.shape)


@lru_cache(maxsize=4)
def _raster_geometry(geom, mount_values):
    """Camera ray bearings and axle-grid floor-cell geometry are fixed for this mount."""
    stride,u,v,rays=pc._sample_rays(geom)
    mx,my,mz,pitch,roll=mount_values
    base_rays=rays @ pc._rotation(pitch,roll).T
    angular_bin=np.pi/360.
    def bins(x,y):
        return np.clip(((np.arctan2(y,x)+np.pi)/angular_bin).astype(np.int32),0,719)
    ray_bins=bins(base_rays[...,0],base_rays[...,1]).ravel()
    order=np.argsort(ray_bins,kind="stable")
    sorted_bins=ray_bins[order]
    starts=np.r_[0,np.flatnonzero(sorted_bins[1:]!=sorted_bins[:-1])+1]
    # Keep the geometric neighbours of exact angular boundaries for the
    # same last-bit handling as atan2 on the measured endpoints below.
    angles=(np.arctan2(base_rays[...,1],base_rays[...,0])+np.pi)/angular_bin
    boundary=np.flatnonzero(np.abs(angles-np.rint(angles))<1e-9)
    rows,cols=np.indices(pc.GRID_SHAPE)
    dx=pc.X_MIN+(cols+.5)*pc.RESOLUTION-mx
    dy=pc.Y_MIN+(rows+.5)*pc.RESOLUTION-my
    # A raw RGB box can curve across the registered depth lattice. Bounds for
    # each complete row/column enclose that curve without a pinhole approximation.
    pixel_bounds=(np.fmin.reduce(u,axis=0),np.fmax.reduce(u,axis=0),
                  np.fmin.reduce(v,axis=1),np.fmax.reduce(v,axis=1))
    # The native raster accesses bearings and raw-pixel coordinates in sample order.
    native_bins = ray_bins.copy()
    native_bins[boundary] = -1
    return (stride,np.ascontiguousarray(u),np.ascontiguousarray(v),rays,order,starts,
            sorted_bins[starts],boundary,bins(dx,dy),np.hypot(dx,dy),pixel_bounds,native_bins.reshape(u.shape))


def _box_windows(boxes, geom, pixel_bounds):
    min_u,max_u,min_v,max_v=pixel_bounds
    for box in boxes or ():
        left,top,right,bottom=np.asarray(box)*[geom.width,geom.height,geom.width,geom.height]
        # The person classifier inspects background outside either side. Raw
        # box ownership and the torso contact band still use the original bounds.
        margin=(right-left)*PERSON_WINDOW_MARGIN
        cols=np.flatnonzero((min_u<=right+margin)&(max_u>=left-margin))
        rows=np.flatnonzero((min_v<=bottom)&(max_v>=top))
        if len(rows) and len(cols):
            window=(slice(rows[0],rows[-1]+1),slice(cols[0],cols[-1]+1))
            yield box,(left,top,right,bottom),window


def _defer_quantized_floor_cells(static, local, z, classified, camera_height, floor_top, below, floor_limit):
    """At the lower sensor edge, keep isolated threshold crossings in the current grid."""
    height = local[..., 2]
    h, distance = height[-1], z[-1]
    measured = ((h > floor_top) & (distance >= pc._MIN_DEPTH_MM*.001)
                & (distance <= floor_limit) & ~classified[-1])
    if not measured.any():
        return
    # Each integer depth sample has a half-millimetre quantization interval.
    # The vertical component of its ray is (height - camera height) / Z.
    overlaps_floor = (h-floor_top)*distance <= abs(h-camera_height)*.0005
    cols = np.flatnonzero(measured & overlaps_floor)
    if not len(cols):
        return
    rows = np.full_like(cols, z.shape[0]-1)
    floor_votes = np.zeros(len(rows), np.uint8)
    raised_neighbour = np.zeros(len(rows), bool)
    for dy, dx in ((-1, 0), (0, -1), (0, 1)):
        i, j = rows+dy, cols+dx
        inside = (i >= 0) & (j >= 0) & (i < z.shape[0]) & (j < z.shape[1])
        i, j = i[inside], j[inside]
        valid = (z[i, j] >= pc._MIN_DEPTH_MM*.001) & (z[i, j] <= floor_limit)
        floor_votes[inside] += valid & (height[i, j] >= -below) & (height[i, j] <= floor_top)
        raised_neighbour[inside] |= valid & (height[i, j] > floor_top)
    isolated = (floor_votes >= 2) & ~raised_neighbour
    rows, cols = rows[isolated], cols[isolated]
    if not len(rows):
        return
    ambiguous = np.zeros(static.shape, bool)
    r, c = indices(local[rows, cols], np.asarray(ORIGIN), pc.RESOLUTION, static.shape)
    ambiguous[r, c] = True
    # Any other measured obstacle surface in this column retains its static hit.
    independent = ((z >= pc._MIN_DEPTH_MM*.001) & (z <= pc._MAX_DEPTH_MM*.001)
                   & (height > floor_top) & (height <= pc._BODY_TOP_M) & ~classified)
    independent[rows, cols] = False
    r, c = indices(local[independent], np.asarray(ORIGIN), pc.RESOLUTION, static.shape)
    ambiguous[r, c] = False
    static[ambiguous & (static == 1)] = -1


def _current_layers(depth,geom,mount,boxes,*,collect_edges=False,collect_background=True,on_static_samples=None):
    """Project registered depth once for all instantaneous and historical layers.

    The occupied/free tests and conservative shadow rule mirror perception.make_grid,
    the offline reference. Dynamic returns always remain collision measurements.
    """
    if depth.dtype!=np.uint16 or depth.shape!=(geom.height,geom.width):
        raise ValueError("expected a uint16 millimetre depth image of calibrated size")
    values=pc._mount_parameters(mount)
    mx,my=values[:2]
    floor_top=float(mount.get("max_ground_height_m",.035))
    below=float(mount.get("max_ground_below_m",.08))
    floor_limit=float(mount.get("max_ground_depth_m",4.))
    if not (0<=floor_top<.10 and 0<=below<.25 and 0<floor_limit<=20):
        raise ValueError("invalid ground model thresholds")
    stride,u,v,rays,order,starts,bins,boundary,cell_bins,cell_dist,pixel_bounds,native_bins=_raster_geometry(geom,values)
    z=depth[::stride,::stride].astype(np.float64,order="C")*.001
    local=pc.to_base(rays*z[...,None],mount)
    windows=tuple(_box_windows(boxes,geom,pixel_bounds))
    likely=np.zeros(z.shape,bool)
    top_edges = None
    for box,_,window in windows:
        # Only the actual sensor boundary can leave half a surrounding ring
        # unobservable. A crop in the middle of the frame is not such a boundary.
        clipped = None
        if collect_edges and window[0].start <= 1:
            window = (slice(0, window[0].stop), window[1])
            if top_edges is None:
                top_edges = np.zeros(z.shape, bool)
            clipped = top_edges[window]
        likely[window] |= person_candidates(depth,geom,(box,),u[window],v[window],z[window],
                                             clipped_edges=clipped)
    suspect = (person_contour_edges(z, likely, windows, (geom.fx/stride, geom.fy/stride))
               if collect_edges and windows else None)
    if top_edges is not None and top_edges.any():
        top_edges &= ~likely
        suspect = top_edges if suspect is None else suspect | top_edges
    if suspect is not None:
        height = local[..., 2]
        suspect &= (height > floor_top) & (height <= pc._BODY_TOP_M)
    classified = likely if suspect is None else likely | suspect

    def finish(layers):
        if not collect_edges:
            return layers
        if boxes is not None:
            _defer_quantized_floor_cells(layers[1], local, z, classified, values[2],
                                        floor_top, below, floor_limit)
        if on_static_samples is not None:
            on_static_samples(sparse_static_samples(local,z,classified,layers[1],layers[2],
                                                    ORIGIN,pc.RESOLUTION,floor_top,max(heights)))
        if suspect is None or not suspect.any():
            return layers, None
        grid, static, _, background = layers
        # Feed both classes into the static raster together so any independent
        # wall/chair return sharing the same ground cell still wins. Rebuild the
        # semantic person layer from its actual samples (edge ambiguity is separate).
        dynamic = np.zeros(grid.shape, bool)
        measured_person = likely & (z >= pc._MIN_DEPTH_MM*.001) & (z <= pc._MAX_DEPTH_MM*.001)
        p_rows, p_cols = indices(local[measured_person], np.asarray(ORIGIN), pc.RESOLUTION, grid.shape)
        dynamic[p_rows, p_cols] = grid[p_rows, p_cols] == 1
        layers = grid, static, dynamic, background
        points = local[suspect]
        cols = np.floor((points[:, 0]-ORIGIN[0])/pc.RESOLUTION).astype(np.int32)
        rows = np.floor((points[:, 1]-ORIGIN[1])/pc.RESOLUTION).astype(np.int32)
        ri = np.flatnonzero((rows >= 0) & (rows < grid.shape[0]) &
                            (cols >= 0) & (cols < grid.shape[1]))
        ri = ri[(grid[rows[ri], cols[ri]] == 1) & (static[rows[ri], cols[ri]] != 1)]
        if not len(ri):
            return layers, None
        points = points[ri]
        keys = np.unique(rows[ri]*grid.shape[1]+cols[ri])
        cells = np.column_stack(np.divmod(keys, grid.shape[1]))
        points.setflags(write=False)
        cells.setflags(write=False)
        return layers, PersonEdgeEvidence(points, cells)

    heights=pc.floor_witness_heights(mount,floor_top)
    if raster_native.kernel is not None:
        # Only the projection depends on floating point matrix evaluation order;
        # share it with the reference, and scan the depth samples in one native call.
        witness=pc.floor_witness_mask(geom,values,heights,depth)
        bounds = [(*pixels, rows.start, rows.stop, cols.start, cols.stop)
                  for _,pixels,(rows,cols) in windows] if boxes is not None else None
        limits = (pc.X_MIN,pc.Y_MIN,pc.RESOLUTION,mx,my,pc._MIN_DEPTH_MM*.001,pc._MAX_DEPTH_MM*.001,
                  floor_limit,-below,floor_top,pc._BODY_TOP_M)
        return finish(raster_native.raster(local,z,(u,v),native_bins,bounds,classified,witness,
                                           cell_bins,cell_dist,limits,collect_background=collect_background))
    valid=(z>=pc._MIN_DEPTH_MM*.001)&(z<=pc._MAX_DEPTH_MM*.001)
    x,y,h=np.moveaxis(local,-1,0)
    cols=np.floor((x-pc.X_MIN)/pc.RESOLUTION).astype(np.int32)
    rows=np.floor((y-pc.Y_MIN)/pc.RESOLUTION).astype(np.int32)
    inside=valid&(cols>=0)&(cols<pc.GRID_SHAPE[1])&(rows>=0)&(rows<pc.GRID_SHAPE[0])
    ij=cols+rows*pc.GRID_SHAPE[1]
    floor=inside&(z<=floor_limit)&(h>=-below)&(h<=floor_top)
    impassable=(h>floor_top)&(h<=pc._BODY_TOP_M)
    obstacle=inside&impassable
    for _,(l,t,r,b),window in windows:
        wu,wv,wz=u[window],v[window],z[window]
        torso=inside[window]&(h[window]>floor_top)&(wu>=l+.35*(r-l))&(wu<l+.65*(r-l))&(wv>=t+.30*(b-t))&(wv<t+.55*(b-t))
        if torso.any():
            distance=np.median(wz[torso])
            obstacle[window] |= torso & (np.abs(wz-distance)<=.15)
    grid=np.full(pc.GRID_SHAPE,-1,np.int8)
    if floor.any():
        seen=np.zeros(grid.size,bool)
        seen[ij[floor]]=True
        witness=pc.floor_witness_mask(geom,values,heights,depth)
        grid[seen.reshape(grid.shape)&witness]=0
    if obstacle.any():
        # Occluders in one pre-sorted geometrical bearing share one minimum.
        distances=np.full(z.shape,np.inf)
        distances[obstacle]=np.hypot(x[obstacle]-mx,y[obstacle]-my)
        nearest=np.full(720,np.inf)
        ambiguous=boundary[obstacle.ravel()[boundary]]
        boundary_distance=distances.ravel()[ambiguous]
        distances.ravel()[ambiguous]=np.inf
        nearest[bins]=np.minimum.reduceat(distances.ravel()[order],starts)
        if len(ambiguous):
            measured_angle=np.arctan2(y.ravel()[ambiguous]-my,x.ravel()[ambiguous]-mx)
            measured_bin=np.clip(((measured_angle+np.pi)/(np.pi/360.)).astype(np.int32),0,719)
            np.minimum.at(nearest,measured_bin,boundary_distance)
        grid[(grid==0)&(cell_dist>nearest[cell_bins])]=-1
        grid.ravel()[ij[obstacle]]=1
    static=grid.copy()
    dynamic=np.zeros(grid.shape,bool)
    if boxes is None:
        static[static==1]=-1
        return finish((grid,static,dynamic,np.empty((0,3))))
    if classified.any():
        dyn=ij[inside&classified]
        dynamic.ravel()[dyn]=grid.ravel()[dyn]==1
        static[dynamic]=-1
        # Other obstacle-height returns sharing that cell stay static.
        static.ravel()[ij[inside&impassable&~classified]]=1
    points = np.empty((0, 3))
    if collect_background:
        background=valid&impassable&(z<3.5)&~classified
        for _,(left,top,right,bottom),window in windows:
            wu,wv=u[window],v[window]
            background[window] &= ~((wu>=left)&(wu<=right)&(wv>=top)&(wv<=bottom))
        points = local[background]
    return finish((grid,static,dynamic,points))


def prepare_current(packet,mount):
    """Prepare immutable shared current-view layers once for this exact input."""
    _validate_clock(packet)
    geom=pc.camera_geometry(packet.binding,packet.depth_mm.shape)
    layers=_current_layers(packet.depth_mm,geom,mount,_boxes(packet.person_boxes))
    for array in layers:
        array.setflags(write=False)
    return layers


def prepare_current_with_edges(packet, mount, *, collect_background=True, on_static_samples=None):
    """Prepare current collision layers and bounded-region evidence for the unified history."""
    _validate_clock(packet)
    geom = pc.camera_geometry(packet.binding, packet.depth_mm.shape)
    layers, evidence = _current_layers(packet.depth_mm, geom, mount, _boxes(packet.person_boxes),
                                      collect_edges=True, collect_background=collect_background,
                                      on_static_samples=on_static_samples)
    for array in layers:
        array.setflags(write=False)
    return layers, evidence


def has_source_depth(grid, depth):
    """A valid range can fall beyond the raster. An all-hole exposure cannot renew it."""
    if grid.max() >= 0:
        return True
    return depth is not None and bool(np.any((depth >= pc._MIN_DEPTH_MM) & (depth <= pc._MAX_DEPTH_MM)))


def prepare_history_candidates(packet,mount):
    """Cells supported only by spatially isolated short returns; preserve raw hits."""
    if mount.get('map_near_filter') is not True:
        return None
    depth=packet.depth_mm
    # Same sampling stride as perception._sample_rays. Avoid another projection
    # entirely for ordinary frames without a short return on the raster lattice.
    h,w=depth.shape
    stride=max(1,min(w//320,h//180))
    samples=depth[::stride,::stride]
    rr,cc=np.nonzero((samples>=pc._MIN_DEPTH_MM)&(samples<NEAR_MM))
    if not len(rr):
        return None
    isolated=isolated_samples(depth,rr*stride,cc*stride)
    if not isolated.any():
        return None
    geom=pc.camera_geometry(packet.binding,depth.shape)
    _,_,_,rays=pc._sample_rays(geom)
    z=samples.astype(np.float64,order='C')*.001
    x,y,height=np.moveaxis(pc.to_base(rays*z[...,None],mount),-1,0)
    col=np.floor((x-pc.X_MIN)/pc.RESOLUTION).astype(np.int32)
    row=np.floor((y-pc.Y_MIN)/pc.RESOLUTION).astype(np.int32)
    grid,static,dynamic,_=packet.prepared_layers
    above=(height>float(mount.get('max_ground_height_m',.035)))&(z>=pc._MIN_DEPTH_MM*.001)&(
        z<=pc._MAX_DEPTH_MM*.001)&(row>=0)&(col>=0)&(row<grid.shape[0])&(col<grid.shape[1])
    bad=np.zeros(samples.shape,bool)
    bad[rr,cc]=isolated
    # An independent depth return, or a positive semantic person observation,
    # keeps the entire cell eligible for history. This is deliberately one-sided.
    ignored=np.zeros(grid.shape,bool)
    sel=above&bad
    ignored[row[sel],col[sel]]=True
    sel=above&~bad
    ignored[row[sel],col[sel]]=False
    ignored &= ((grid==1)|(static==1))&~dynamic
    if not ignored.any():
        return None
    ignored.setflags(write=False)
    return ignored


def _own_history_layer(layers,depth):
    grid,static,dynamic,bg=layers
    if (depth.dtype!=np.uint16 or grid.shape!=pc.GRID_SHAPE or static.shape!=grid.shape or
            dynamic.shape!=grid.shape or grid.dtype!=np.int8 or static.dtype!=np.int8 or
            dynamic.dtype!=np.bool_ or bg.ndim!=2 or bg.shape[1]!=3):
        raise ValueError("invalid prepared RGB-D layers")
    # Reprojection extends only this source's private static view. Geometry and
    # instantaneous contacts can be shared with the foreground planner.
    return grid,static.copy(),dynamic,bg


class _FreeSources(SourceFree):
    def recover(self, cells, *, epoch, stamp, pose):
        """Only a source which observed a square's centre can certify its whole area."""
        if not len(cells):
            return cells
        x=ORIGIN[0]+(cells[:,1]+.5)*pc.RESOLUTION
        y=ORIGIN[1]+(cells[:,0]+.5)*pc.RESOLUTION
        c,s=math.cos(pose[2]),math.sin(pose[2])
        wx,wy=pose[0]+c*x-s*y,pose[1]+s*x+c*y
        possible=np.zeros(len(x),bool)
        # If the source contains no floor within reach of the queried centres,
        # it cannot contribute a candidate. It still participates in query()
        # below, including vetoes from intervening occupied measurements.
        radius=float(np.hypot(x,y).max())
        for f in self._frames:
            if not 0<=stamp-f.stamp<=self.ttl:
                continue
            c,s=math.cos(f.pose[2]),math.sin(f.pose[2])
            dx,dy=pose[0]-f.pose[0],pose[1]-f.pose[1]
            ox,oy=c*dx+s*dy-ORIGIN[0],-s*dx+c*dy-ORIGIN[1]
            # Include an extra cell for roundoff at exact map boundaries.
            x0=max(0,math.floor((ox-radius)/self.resolution)-1)
            x1=min(f.grid.shape[1],math.floor((ox+radius)/self.resolution)+2)
            y0=max(0,math.floor((oy-radius)/self.resolution)-1)
            y1=min(f.grid.shape[0],math.floor((oy+radius)/self.resolution)+2)
            if x0>=x1 or y0>=y1 or not (f.grid[y0:y1,x0:x1]==0).any():
                continue
            dx,dy=wx-f.pose[0],wy-f.pose[1]
            col=np.floor((c*dx+s*dy-ORIGIN[0])/self.resolution).astype(np.int32)
            row=np.floor((-s*dx+c*dy-ORIGIN[1])/self.resolution).astype(np.int32)
            ok=(row>=0)&(row<f.grid.shape[0])&(col>=0)&(col<f.grid.shape[1])
            possible[ok] |= f.grid[row[ok],col[ok]]==0
        candidates=cells[possible]
        codes,_=self.query(candidates,epoch=epoch,stamp=stamp,pose=pose)
        return candidates[codes==0]


class _StaticHistory:
    def __init__(self):
        self.views = _FreeSources(ORIGIN,pc.RESOLUTION,_HISTORY_TTL,max_frames=48)
        self.hits = deque(maxlen=14)
        self.last_key = None

    def merge(self, packet, pose, epoch, grid, static, dynamic, bg, geom, mount):
        stamp=packet.depth_exposure_s
        while self.hits and stamp-self.hits[0].time>_HISTORY_TTL:
            self.hits.popleft()
        # Persist only measured 3-D endpoints corroborated across distinct viewpoints.
        isolated=getattr(packet,'history_isolated',None)
        if isolated is not None and len(bg):
            col=np.floor((bg[:,0]-ORIGIN[0])/pc.RESOLUTION).astype(np.int32)
            row=np.floor((bg[:,1]-ORIGIN[1])/pc.RESOLUTION).astype(np.int32)
            inside=(row>=0)&(col>=0)&(row<grid.shape[0])&(col<grid.shape[1])
            keep=np.ones(len(bg),bool)
            keep[inside]=~isolated[row[inside],col[inside]]
            bg=bg[keep]
        world=change_frame(bg,pose)
        keys,idx=np.unique(voxel_keys(world,pc.RESOLUTION),return_index=True)
        world=world[idx]
        confirmed=np.zeros(len(keys),bool)
        retained=np.zeros(grid.shape,bool)
        # All prior endpoints see the same current camera pose and measured
        # depth. Project them in one batch; keep the ownership of each result
        # when removing contradictions and corroborating that particular source.
        active=[old for old in self.hits if len(old.points)]
        total=sum(len(old.points) for old in active)
        gone_all=None
        if len(active)>1 and total<=32768:
            points=np.concatenate([old.points for old in active])
            gone_all=cleared_by_depth(points,pose,geom,mount,packet.depth_mm)
        offset=0
        for old in active:
            end=offset+len(old.points)
            gone=(cleared_by_depth(old.points,pose,geom,mount,packet.depth_mm)
                  if gone_all is None else gone_all[offset:end])
            offset=end
            if gone.any():
                keep=~gone
                old.points,old.keys,old.confirmed=old.points[keep],old.keys[keep],old.confirmed[keep]
            if stamp-old.time>=.20 and (math.dist(old.pose[:2],pose[:2])>=.04 or
                    abs(math.remainder(old.pose[2]-pose[2],2*math.pi))>=math.radians(2)):
                _,oi,ni=np.intersect1d(old.keys,keys,assume_unique=True,return_indices=True)
                old.confirmed[oi]=True
                confirmed[ni]=True
            if old.confirmed.any():
                rr,cc=indices(change_frame(old.points[old.confirmed],pose,True),np.array(ORIGIN),pc.RESOLUTION,grid.shape)
                retained[rr,cc]=True
        occupied=retained & (grid==-1)
        static[occupied]=1
        # All ordered source views participate in free-space recovery; a brief
        # intermediate contact must also veto older free-space evidence.
        self.views.add(packet.cap,epoch,stamp,pose,grid)
        # Costlier 3-D corroboration keeps independently spaced views.
        add = self.last_key is None or stamp-self.last_key[0]>=.18 or (
            math.dist(self.last_key[1][:2],pose[:2])>=.08 or
            abs(math.remainder(self.last_key[1][2]-pose[2],2*math.pi))>=math.radians(6))
        if add:
            self.hits.append(Hits(stamp,pose,world,keys,confirmed))
            self.last_key=(stamp,pose)
        cells=np.argwhere(_NEAR&(static==-1)&(grid==-1)&~dynamic)
        recovered=0
        if len(cells):
            rr,cc=self.views.recover(cells,epoch=epoch,stamp=stamp,pose=pose).T
            static[rr,cc]=0
            recovered=len(rr)
        return recovered,int(occupied.sum())



def _imu_difference(samples, start_us, end_us, rot, visual):
    if rot is None or samples is None or len(samples) < 2:
        return None
    rows = np.asarray(samples, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 4 or not np.isfinite(rows).all():
        return None
    t = rows[:, 0]
    if np.any(np.diff(t)<=0) or t[0] > start_us or t[-1] < end_us:
        return None
    lo = max(0, np.searchsorted(t, start_us, "right")-1)
    hi = np.searchsorted(t, end_us, "left")+1
    t = t[lo:hi]
    if len(t)<2 or np.max(np.diff(t))>20000:
        return None
    integrated, _ = integrate(t, rows[lo:hi,1:], start_us, end_us, rot)
    return math.degrees(math.acos(float(np.clip((np.trace(visual.T@integrated)-1)/2,-1,1))))


class LocalMapper:
    """One ordered input stream. Never reuse poses across an unobserved discontinuity."""
    def __init__(self, mount, *, gyro_to_color=None, clock=time.monotonic, visual_only=False):
        self.mount = dict(mount)
        self.base_from_camera = camera_mount_edge(pc._mount_parameters(self.mount)).matrix()
        self.camera_from_base = np.linalg.inv(self.base_from_camera)
        self.gyro_rotation = proper_rotation(gyro_to_color) if gyro_to_color is not None else None
        self.clock = clock
        self.visual_only=bool(visual_only)
        self.epoch = 0
        self.history = _StaticHistory()
        self.previous = self.last = self.signature = self.last_imu_scope = None
        self.pose = (0.,0.,0.)

    def invalidate(self):
        self.epoch += 1
        self.pose = (0.,0.,0.)
        self.previous = None
        self.history = _StaticHistory()

    def process(self, p):
        total_wall,total_cpu=time.perf_counter(),time.thread_time()
        timings=[]
        def phase(name,work):
            wall,cpu=time.perf_counter(),time.thread_time()
            result=work()
            timings.append((name,(time.thread_time()-cpu)*1000,
                                  (time.perf_counter()-wall)*1000))
            return result
        _validate_clock(p)
        boxes = _boxes(p.person_boxes)
        geom = pc.camera_geometry(p.binding, p.depth_mm.shape)
        tf=getattr(p,'sensor_tf',None)
        imu_scope=None
        gyro_rotation=self.gyro_rotation
        if tf is not None:
            if tf.generation!=p.camera_generation or tf.edge(COLOR) is None:
                raise ValueError('RGB-D exposure has no matching sensor transform tree')
            mount=tf.edge(COLOR)
            if not np.array_equal(mount.matrix(),self.base_from_camera):
                raise ValueError('RGB-D transform conflicts with installed camera mount')
            gyro=tf.edge(GYRO)
            imu_scope=(p.camera_generation,p.imu_generation,gyro) if gyro is not None and p.imu_generation is not None else None
            # No integration across provider restarts, calibration changes, or
            # a packet captured before its IMU calibration was available.
            gyro_rotation=(gyro.rotation if imu_scope is not None and imu_scope==self.last_imu_scope else None)
        key = (p.camera_generation, (p.binding.get("device") or {}).get("serial"), geom)
        prior = self.last
        if prior is not None:
            gen,cap,us,host,depth_stamp,depth_us = prior
            if p.camera_generation < gen or (p.camera_generation == gen and
                (p.cap <= cap or p.color_device_us <= us or p.color_exposure_s <= host or
                 p.depth_exposure_s <= depth_stamp or p.depth_device_us <= depth_us)):
                raise ValueError("out-of-order RGB-D capture")
        dt = (p.color_device_us-prior[2])*1e-6 if prior else 0.
        if self.signature != key or (prior and
            (not 0 < dt <= MAX_STEP_S or p.color_exposure_s-prior[3] > MAX_STEP_S)):
            self.invalidate()
            if tf is not None:
                gyro_rotation=None
        self.signature = key
        if self.visual_only:
            grid,static,dynamic,bg=_visual_placeholders()
        elif p.prepared_layers is None:
            grid,static,dynamic,bg=phase("projection",lambda:
                _current_layers(p.depth_mm,geom,self.mount,boxes))
        else:
            grid,static,dynamic,bg=phase("shared_layers",lambda:
                _own_history_layer(p.prepared_layers,p.depth_mm))
        if (not self.visual_only and p.prepared_layers is None and self.mount.get('map_near_filter') is True):
            p=replace(p,prepared_layers=(grid,static,dynamic,bg))
            p=replace(p,history_isolated=phase('map_near_filter',lambda:prepare_history_candidates(p,self.mount)))
        gray, mask, k = phase("gray_mask",lambda:_gray_mask(p.image, geom, boxes))
        step = {"status": "initializing" if boxes is not None else "person_observations_unknown"}
        if self.previous is not None and boxes is not None:
            step = phase("visual_step",lambda:_step(self.previous, gray, mask, k))
        depth_pose = color_pose = residual = None
        if step["status"] == "estimated":
            delta = np.eye(4)
            delta[:3,:3] = step["R_reference_from_next"]
            delta[:3,3] = step["next_center_in_reference_m"]
            residual = _imu_difference(p.gyro_samples, prior[2], p.color_device_us,
                                       np.asarray(gyro_rotation) if gyro_rotation is not None else None, delta[:3,:3])
            body = self.base_from_camera @ delta @ self.camera_from_base
            if (np.linalg.norm(body[:3,3]) > 3.*dt+.025 or
                    np.linalg.norm(cv2.Rodrigues(body[:3,:3])[0]) > 4.*dt+.035):
                step["status"] = "inconsistent_motion"
            elif residual is not None and residual > 8.:
                step["status"] = "gyro_disagreement"
            else:
                dx,dy = body[:2,3]
                old_pose=self.pose
                da = math.atan2(body[1,0],body[0,0])
                color_pose = self.pose = compose_planar(old_pose,(dx,dy,da))
                factor = (p.depth_device_us-prior[2]) / (p.color_device_us-prior[2])
                depth_pose = compose_planar(old_pose,(factor*dx,factor*dy,factor*da))
        if self.previous is not None and depth_pose is None:
            self.invalidate()
        recovered=retained=0
        if depth_pose is not None and not self.visual_only:
            recovered,retained=phase("local_history",lambda:self.history.merge(
                p,depth_pose,self.epoch,grid,static,dynamic,bg,geom,self.mount))
        self.last = (p.camera_generation,p.cap,p.color_device_us,p.color_exposure_s,p.depth_exposure_s,p.depth_device_us)
        self.last_imu_scope=imu_scope
        self.previous = (gray, mask, p.depth_mm) if boxes is not None else None
        quality = "tracking" if depth_pose is not None else ("initializing" if step["status"]=="initializing" else "lost")
        for image in (grid,static,dynamic):
            image.setflags(write=False)
        timings.append(("total",(time.thread_time()-total_cpu)*1000,
                                  (time.perf_counter()-total_wall)*1000))
        return MappingResult(p.cap,p.camera_generation,self.epoch,p.color_device_us,p.depth_device_us,
                             p.color_exposure_s,p.depth_exposure_s,self.clock(),depth_pose,color_pose,
                             quality,step["status"],int(step.get("inliers",0)),
                             step.get("reprojection_median_gray_px"),residual,grid,static,dynamic,
                             source_free_recovered=recovered,corroborated_history_cells=retained,
                             processing_timings=tuple(timings),imu_check_applied=residual is not None,
                             source=("registered_rgbd_pnp_visual_only" if self.visual_only
                                     else "registered_rgbd_pnp"))


@dataclass(frozen=True)
class MappingStatistics:
    """Consistent latest-only producer counters; never used as map authority."""
    accepted: int
    completed: int
    overwritten: int
    rejected_results: int
    failures: int
    pending: object
    inflight: object
    bridge_pending: object = None
    bridged: int = 0
    bridge_replaced: int = 0
    bridge_rejected: int = 0


class MappingWorker:
    """One writer, one latest packet and optionally one real bridging source."""
    def __init__(self, mount, *, gyro_to_color=None, clock=time.monotonic, on_ready=None,
                 visual_only=False, bridge_pending=False, trace=None):
        if on_ready is not None and not callable(on_ready):
            raise TypeError("mapping notifier must be callable or None")
        self.mapper = LocalMapper(mount,gyro_to_color=gyro_to_color,clock=clock,
                                  visual_only=visual_only)
        self._cv = threading.Condition()
        self._pending = self._result = self._thread = self._accepted = None
        self._result_packet = None
        self._history = deque(maxlen=64)
        self.bridge_enabled=bool(bridge_pending)
        self._bridge_pending=self._bridge_metadata=None
        self._inflight_clock=self._processed_clock=None
        self._bridge_used=False
        self._bridged=self._bridge_replaced=self._bridge_rejected=0
        self._closed = False
        self.dropped = 0
        self.error = None
        self._on_ready=on_ready
        self._submitted=self._completed=self._rejected_results=self._failures=0
        self._inflight=None
        self._trace=trace

    def _trace_source(self, packet, phase, **data):
        if self._trace is not None:
            self._trace("attue_visual_mapper",cap=packet.cap,camera_generation=packet.camera_generation,
                         depth_exposure=packet.depth_exposure_s,phase=phase,**data)

    def set_on_ready(self, callback):
        """Set a publication notifier, invoked outside the worker condition."""
        if callback is not None and not callable(callback):
            raise TypeError("mapping notifier must be callable or None")
        with self._cv:
            self._on_ready=callback

    def start(self):
        with self._cv:
            if self._closed:
                raise RuntimeError("mapping worker is closed")
            if self._thread is None:
                self._thread = threading.Thread(target=self._run,name="attue-local-map",daemon=True)
                self._thread.start()
        return self

    def submit(self, packet):
        _validate_clock(packet)
        key = (packet.camera_generation,packet.cap)
        lost=[]
        with self._cv:
            deadline=getattr(packet,"visual_deadline_s",None)
            if deadline is not None:
                ready=getattr(packet,"hub_ready_s",None)
                if (not isinstance(deadline,(int,float)) or not math.isfinite(deadline)
                        or not isinstance(ready,(int,float)) or not math.isfinite(ready)
                        or deadline>ready+.100 or not ready<=self.mapper.clock()<=deadline):
                    return False
            if self._closed or self._thread is None or (self._accepted and key <= self._accepted):
                return False
            if self._accepted and key[0] != self._accepted[0]:
                self._result = None
                self._result_packet = None
                self._history.clear()
                if self._trace is not None:
                    lost.extend((item,"generation_changed") for item in (self._pending,self._bridge_pending)
                                if item is not None)
                self._bridge_pending=self._bridge_metadata=None
                self._bridge_used=False
                self.dropped+=int(self._pending is not None)
                self._pending=None
            if self._pending is not None:
                self.dropped += 1
                # Keep at most the closest real source inside the unchanged
                # reference window, not an ever-growing backlog. Processing
                # and all callbacks remain outside this mailbox lock.
                base=self._inflight_clock or self._processed_clock
                previous=self._pending[0]
                if (self.bridge_enabled and not self._bridge_used
                        and self._continues(base,self._source_clock(previous))):
                    self._bridge_replaced+=int(self._bridge_pending is not None)
                    if self._trace is not None and self._bridge_pending is not None:
                        lost.append((self._bridge_pending,"bridge_overwritten"))
                    self._bridge_pending=self._pending
                elif self._trace is not None:
                    lost.append((self._pending,"mailbox_overwritten"))
            submitted=self.mapper.clock()
            self._accepted,self._pending = key,(packet,submitted)
            self._submitted+=1
            self._cv.notify()
        self._trace_source(packet,"queued",at=submitted)
        for (discarded,queued),reason in lost:
            self._trace_source(discarded,reason,at=submitted,queued_at=queued,replacing_cap=packet.cap)
        return True

    @staticmethod
    def _source_clock(packet):
        return (packet.camera_generation,packet.cap,packet.color_device_us,
                packet.color_exposure_s,packet.depth_device_us,packet.depth_exposure_s)

    @staticmethod
    def _continues(a,b):
        return (a is not None and b is not None and a[0]==b[0] and a[1]<b[1]
            and 0<(b[2]-a[2])*1e-6<=MAX_STEP_S
            and 0<b[3]-a[3]<=MAX_STEP_S
            and 0<(b[4]-a[4])*1e-6<=MAX_STEP_S
            and 0<b[5]-a[5]<=MAX_STEP_S)

    def _run(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda:self._closed or self._pending is not None)
                if self._closed:
                    return
                bridge=self._bridge_pending
                use_bridge=(self.bridge_enabled and not self._bridge_used and bridge is not None
                    and not self._continues(self._processed_clock,self._source_clock(self._pending[0]))
                    and self._continues(self._processed_clock,self._source_clock(bridge[0]))
                    and self._continues(self._source_clock(bridge[0]),self._source_clock(self._pending[0])))
                if use_bridge:
                    p,submitted=bridge
                    self._bridge_pending=None
                    self._bridge_used=True
                else:
                    self._bridge_rejected+=int(bridge is not None and not
                        self._continues(self._processed_clock,self._source_clock(self._pending[0])))
                    (p,submitted),self._pending=self._pending,None
                    self._bridge_pending=None
                    self._bridge_used=False
                self._inflight=(p.camera_generation,p.cap,p.depth_exposure_s)
                self._inflight_clock=self._source_clock(p)
                ref=self._processed_clock
            started = self.mapper.clock()
            if bridge is not None and not use_bridge and self._trace is not None:
                self._trace_source(bridge[0],"bridge_not_used",at=started,queued_at=bridge[1],replacing_cap=p.cap)
            try:
                result = replace(self.mapper.process(p),mapping_submitted_at=submitted,
                                 mapping_started_at=started)
                error = None
            except Exception as exc:
                self.mapper.invalidate()
                result,error = None, f"{type(exc).__name__}: {exc}"
            with self._cv:
                self._completed+=1
                self._failures+=int(error is not None)
                self._inflight=None
                self._inflight_clock=None
                self._processed_clock=self._source_clock(p) if error is None else None
                notify=None
                current=not self._closed and self._accepted[0] == p.camera_generation
                if current:
                    if use_bridge and error is None:
                        # Only the following latest publication commits this
                        # metadata. Never expose an old bridge as a fresh map,
                        # or mix a visible old epoch with hidden new history.
                        self._bridge_metadata=result
                        self._bridged+=1
                    else:
                        if (result is None or self._result is not None
                                and result.epoch!=self._result.epoch):
                            self._history.clear()
                        held=self._bridge_metadata
                        if (held is not None and result is not None
                                and (held.camera_generation,held.epoch)==(result.camera_generation,result.epoch)
                                and held.depth_exposure_s<result.depth_exposure_s
                                and (not self._history or held.depth_exposure_s>self._history[-1].depth_exposure_s)):
                            self._history.append(held)
                        self._bridge_metadata=None
                        self._result,self.error = result,error
                        self._result_packet = p if result is not None else None
                        if result is not None:self._history.append(result)
                        notify=self._on_ready
                        self._cv.notify_all()
                else:
                    self._rejected_results+=1
            # A notifier may synchronously call latest()/statistics() or wake
            # a consumer. Never run it while owning the publication lock.
            if notify is not None:
                notify()
            if self._trace is not None:
                self._trace_source(p,"processed",queued_at=submitted,started_at=started,
                    completed_at=result.published_at if result is not None else self.mapper.clock(),
                    previous_cap=ref[1] if ref else None,previous_exposure=ref[5] if ref else None,
                    epoch=getattr(result,"epoch",None),quality=getattr(result,"quality",None),
                    reason=getattr(result,"reason",None),error=error,inliers=getattr(result,"inliers",None),
                    disposition="discarded" if not current else "bridge" if use_bridge and error is None else "published")

    def latest(self):
        with self._cv:
            return self._result

    def publication(self):
        """Atomically pair the result with its real input and bounded poses.

        Only one full RGB-D packet is retained here; history holds immutable
        result metadata/geometry, never a queue of original image buffers.
        A delayed navigation consumer can choose a causal earlier pose for a
        prepared depth frame without associating the latest pose to that frame.
        """
        with self._cv:
            return self._result_packet,self._result,tuple(self._history)

    def statistics(self):
        with self._cv:
            packet=self._pending[0] if self._pending is not None else None
            pending=((packet.camera_generation,packet.cap,packet.depth_exposure_s)
                     if packet is not None else None)
            return MappingStatistics(self._submitted,self._completed,self.dropped,
                self._rejected_results,self._failures,pending,self._inflight,
                ((self._bridge_pending[0].camera_generation,self._bridge_pending[0].cap,
                  self._bridge_pending[0].depth_exposure_s) if self._bridge_pending else None),
                self._bridged,self._bridge_replaced,self._bridge_rejected)

    def close(self):
        with self._cv:
            self._closed = True
            self._pending = self._result = None
            self._result_packet = None
            self._history.clear()
            self._bridge_pending=self._bridge_metadata=None
            self._bridge_used=False
            self._cv.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join()



def replay(run):
    """Run the streaming estimator against exactly matched saved color and depth exposures."""
    from bisect import bisect_right
    from collections import Counter
    import csv
    import json
    from pathlib import Path
    from .angular_check import gyro_to_color
    from .archive import read_images, registered_depth
    from .history_replay import recorded_inputs

    run = Path(run)
    folder = run/"vio_recording"
    manifest = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    generation = manifest["camera_generation"]
    rotation = gyro_to_color(manifest)
    images,_ = read_images(folder)
    joins = registered_depth(run, images)
    raw_folder,records,mounts,_ = pc._read_depth_index(run)
    serial = manifest["rgbd_calibration"]["device"]["serial"]
    mapper = LocalMapper(mounts[generation,serial],gyro_to_color=rotation)
    with (folder/"gray_index.csv").open(newline="") as f:
        gray = {(int(row["camera_generation"]),int(row["capture_frame_id"])):row for row in csv.DictReader(f)}
    with (folder/"imu.csv").open(newline="") as f:
        imu = [(int(r["provider_generation"]),int(r["device_us"]),float(r["arrival_monotonic_s"]),
                *(float(r[k]) for k in ("x","y","z"))) for r in csv.DictReader(f)
               if r["kind"]=="gyro" and int(r["camera_generation"])==generation]
    imu = np.asarray(imu)
    provider = next(iter(set(imu[:,0]))) if len(set(imu[:,0]))==1 else None
    pairs,_,_ = recorded_inputs(run,{"camera_generation":generation,"provider_generation":provider},np.eye(3))
    intr = manifest["rgbd_calibration"]["color_intrinsics"]
    scale = np.array([intr["width"],intr["height"]]*2)
    ready,captures,people = {},{},[]
    with (run/"events.jsonl").open(encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["event"]=="camera_registered_pair" and e.get("status")=="published" and e["capture_generation"]==generation:
                ready[(e["source_monotonic"],e["color_device_us"],e["depth_device_us"])] = e["registered_published_monotonic"]
            elif e["event"]=="capture":
                captures[e["capture_id"],e["captured_at"]] = (e.get("camera_timing") or {}).get("capture_generation")
            elif e["event"]=="target" and e.get("target_published_at") is not None:
                target=e["target"]
                src,cap=target["captured_at"],target["capture_id"]
                if captures.get((cap,src))!=generation:
                    continue
                boxes=pc.person_boxes_for(e)
                if pc._valid_box(target.get("bbox")):
                    boxes.append(target["bbox"])
                # Old filter rejection logs store detector pixels; the track boxes are normalized.
                for reject in e.get("person_filter_rejections",[]):
                    if reject.get("bbox") is not None:
                        box=np.clip(np.asarray(reject["bbox"])/scale,0,1).tolist()
                        if pc._valid_box(box):
                            boxes.append(box)
                people.append((src,e["target_published_at"],boxes))
    people.sort(key=lambda obs:obs[0])
    times=[r[0] for r in people]
    output = []
    with (folder/"gray8.bin").open("rb") as raw:
        for match in joins["matches"]:
            cap = match["capture_id"]
            if cap not in pairs or match["camera_generation"]!=generation:
                continue
            pair = pairs[cap]
            available = ready[(pair.pair_host,pair.color_us,pair.depth_us)]
            people_before = people[bisect_right(times,pair.color_host-.25):bisect_right(times,pair.color_host)]
            boxes = next((obs[2] for obs in reversed(people_before) if obs[1]<=available),None)
            surrounding = (imu[:,2]<=available)&(imu[:,1]>=pair.color_us-500000)&(imu[:,1]<=pair.color_us+20000)
            # Never join a restarted IMU provider into one integral.
            local_imu = imu[surrounding]
            samples = local_imu[:,[1,3,4,5]] if len(set(local_imu[:,0]))==1 else ()
            record,_ = records[(generation,pair.pair_host)]
            depth = pc._read_depth(raw_folder,record)
            row = gray[(generation,cap)]
            raw.seek(int(row["offset"]))
            image = np.frombuffer(raw.read(int(row["bytes"])),np.uint8).reshape(int(row["height"]),int(row["width"]))
            packet = MappingInput(cap,generation,pair.color_us,pair.depth_us,pair.color_host,pair.depth_host,
                                  image,depth,record["camera_binding"],boxes,samples)
            t = time.perf_counter()
            result = mapper.process(packet)
            output.append(dict(cap=cap,epoch=result.epoch,quality=result.quality,reason=result.reason,
                               color_exposure_s=pair.color_host,depth_exposure_s=pair.depth_host,
                               depth_device_us=pair.depth_us,color_device_us=pair.color_us,
                               pose=result.pose,inliers=result.inliers,gyro_difference_deg=result.imu_residual_deg,
                               dynamic=int(np.count_nonzero(result.dynamic)),source_free_recovered=result.source_free_recovered,
                               corroborated_history_cells=result.corroborated_history_cells,wall_ms=(time.perf_counter()-t)*1000))
    return dict(run=run.name, source="causal RGB-D PnP with optional independent measured gyro rotation check",
                exact_pairs=len(output),counts=dict(Counter(r["reason"] for r in output)),
                wall_ms_p50_p95=np.percentile([r["wall_ms"] for r in output],[50,95]).tolist() if output else [],
                gyro_checks=sum(r["gyro_difference_deg"] is not None for r in output),steps=output)


if __name__=="__main__":
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Replay the live RGB-D mapper without opening devices.")
    parser.add_argument("run",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args.run),allow_nan=False,indent=2)+"\n",encoding="utf-8")
