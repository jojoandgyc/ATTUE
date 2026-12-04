"""Offline navigation map with separate current contacts and corroborated static history."""
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import perception as pc
from .history_map import HistoryMap
from .map_depth_filter import PEER_DELTA_MM
from .navigation_shadow import BODY
from .source_free import SourceFree


def occupied_cells(cells, static, dynamic, region=None):
    """Combine measured positives without treating unknown or free as occupied."""
    occupied = (np.asarray(cells) if region is None else cells[region]) == 1
    if static is not None:
        occupied |= (static if region is None else static[region]) == 1
    if dynamic is not None:
        occupied |= np.asarray(dynamic if region is None else dynamic[region], dtype=bool)
    return occupied


def occupied_bounds(mask):
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    return (x, y, x+w, y+h) if w and h else ()


@dataclass(frozen=True, eq=False)
class OccupiedRaster:
    """The combined positives and their bounds for a prepared raster."""
    layers: tuple
    mask: np.ndarray
    bounds: tuple

    @classmethod
    def from_layers(cls, cells, static, dynamic):
        mask = occupied_cells(cells, static, dynamic)
        mask.setflags(write=False)
        return cls((cells, static, dynamic), mask, occupied_bounds(mask))

    def matches(self, cells, static, dynamic):
        current, semantic, person = self.layers
        return current is cells and semantic is static and person is dynamic


def change_frame(points, pose, inverse=False):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c,-s],[s,c]])
    result = points.copy()
    if inverse:
        result[:,:2] = (points[:,:2]-(x,y)) @ rot
    else:
        result[:,:2] = points[:,:2] @ rot.T + (x,y)
    return result


def indices(points, origin, res, shape, *, return_mask=False):
    rc = np.floor((points[:,[1,0]]-origin[::-1])/res).astype(np.int64)
    ok = (rc>=0).all(axis=1)&(rc<shape).all(axis=1)
    rows, cols = rc[ok,0], rc[ok,1]
    return (rows, cols, ok) if return_mask else (rows, cols)


def voxel_keys(points, resolution):
    # Signed voxel coordinates packed by NumPy as three fields, without wrapping spatial indices.
    xyz=np.floor(points/[resolution,resolution,.12]).astype(np.int64)
    return np.ascontiguousarray(xyz).view(np.dtype((np.void,xyz.dtype.itemsize*3))).ravel()


def cleared_by_depth(world_points, pose, geom, mount, depth, *, full_patch=False):
    """Test the registered depth along the ray to each historical 3-D hit."""
    base=change_frame(world_points,pose,inverse=True)
    mx,my,mz,pitch,roll=pc._mount_parameters(mount)
    optic=(base-(mx,my,mz)) @ pc._rotation(pitch,roll)
    z=optic[:,2]
    ray=optic[:,:2]/np.maximum(z,.01)[:,None]
    uv=np.rint(ray*[geom.fx,geom.fy]+[geom.cx,geom.cy]).astype(int)
    u,v=uv.T
    valid=(z>.15)&(u>=2)&(u<geom.width-2)&(v>=2)&(v<geom.height-2)
    out=np.zeros(len(z),bool)
    i=np.flatnonzero(valid)
    if not i.size:
        return out
    if full_patch:
        # Clipped stereo edges may lack a few pixels. Require a measured centre
        # ray and 80% coverage, and let any valid foreground surface veto clearing.
        offsets = [(du, dv) for dv in range(-2, 3) for du in range(-2, 3)]
        samples = np.stack([depth[v[i]+dv, u[i]+du] for du, dv in offsets])
        measured = (samples > 0) & (samples <= pc._MAX_DEPTH_MM)
        farther = samples > (z[i]+.12)*1000
        out[i] = measured[12] & (measured.sum(axis=0) >= 20) & (~measured | farther).all(axis=0)
    else:
        offsets = ((0,0),(-2,-2),(2,-2),(-2,2),(2,2))
        samples = np.stack([depth[v[i]+dv, u[i]+du] for du,dv in offsets])
        out[i] = ((samples > 0) & (samples <= pc._MAX_DEPTH_MM) & (samples > (z[i]+.12)*1000)).all(axis=0)
    return out


# Fractions of the detected body width in the raw RGB image.
_LIMB_MARGIN = .10
_WITNESS_INNER = .15
PERSON_WINDOW_MARGIN = .25


def _person_side_samples(u, z, left, right, torso):
    """A narrow silhouette extension needs measured background beyond that side."""
    width=right-left
    side=np.zeros(z.shape,bool)
    valid=(z>=pc._MIN_DEPTH_MM*.001)&(z<=pc._MAX_DEPTH_MM*.001)
    behind=z>torso+.35
    for outside in (left-u,u-right):
        witness=(outside>=_WITNESS_INNER*width)&(outside<=PERSON_WINDOW_MARGIN*width)&valid
        # Veto a continuing near wall. Holes alone cannot establish a silhouette.
        clear=((witness&behind).sum(axis=1)>=2)&~(witness&~behind).any(axis=1)
        side |= (outside>0)&(outside<=_LIMB_MARGIN*width)&clear[:,None]
    return side


def _mark_foreground_against_torso(likely, foreground, upper, torso_samples, clipped_edges):
    """A compact return seen against the torso has no independent static witness."""
    if not np.any(foreground & ~likely):
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8),
                                                            connectivity=8)
    width = np.count_nonzero(upper.any(axis=0))
    height = np.count_nonzero(upper.any(axis=1))
    # Reject speckles and foreground panels. Use the whole connected return,
    # including the part already attributed to the person by the depth flood.
    candidates = ((stats[1:, cv2.CC_STAT_AREA] >= 6) &
                  (stats[1:, cv2.CC_STAT_WIDTH] <= .65 * width) &
                  (stats[1:, cv2.CC_STAT_HEIGHT] <= .45 * height))
    kernel = np.ones((5, 5), np.uint8)
    for label in np.flatnonzero(candidates) + 1:
        x, y, w, h, _ = stats[label]
        if x < 2 or x+w+2 > labels.shape[1] or y+h+2 > labels.shape[0]:
            continue
        clipped = y < 2
        if clipped and clipped_edges is None:
            continue
        top = max(0, y-2)
        area = np.s_[top:y+h+2, x-2:x+w+2]
        part = labels[area] == label
        ring = cv2.dilate(part.astype(np.uint8), kernel).astype(bool) & ~part
        if clipped:
            # A raised hand can reach the top of the sensor. Count the visible
            # witnesses inside the box; pixels beyond its top cannot vote.
            ring[:2] &= upper[area][:2]
        if np.any(ring & ~upper[area]):
            continue
        backing = ring & torso_samples[area]
        if 3 * np.count_nonzero(backing) < 2 * np.count_nonzero(ring):
            continue
        # Require torso support in all four visible quadrants. The clipped
        # case can only enter the height-resolved, reversible contact history.
        cy, cx = y+h//2-top, (w+4)//2
        quadrants = (np.s_[:cy,:cx], np.s_[:cy,cx:], np.s_[cy:,:cx], np.s_[cy:,cx:])
        if all(np.any(ring[q]) and 2*np.count_nonzero(backing[q]) >= np.count_nonzero(ring[q])
               for q in quadrants):
            destination = clipped_edges if clipped else likely
            destination[area] |= part


def person_candidates(depth, geom, boxes, u, v, z, *, clipped_edges=None):
    """Mark measured person surfaces for short-lived occupancy, including a reaching arm."""
    likely=np.zeros(z.shape,bool)
    for box in boxes:
        x0,y0,x1,y1=np.array(box)*[geom.width,geom.height,geom.width,geom.height]
        dx,dy=x1-x0,y1-y0
        middle=(u>x0+.35*dx)&(u<x1-.35*dx)&(v>y0+.30*dy)&(v<y0+.58*dy)&(z>.15)&(z<12)
        if middle.sum()<5:
            continue
        torso=float(np.median(z[middle]))
        in_box=(u>=x0)&(u<=x1)&(v>=y0)&(v<=y1)
        torso_samples=in_box & (abs(z-torso)<=.35)
        likely |= torso_samples
        # A limb crossing the silhouette needs a smooth depth path back to
        # the torso. A hand in front of the torso can be discontinuous in Z.
        upper=in_box & (v<=y0+.72*dy)
        side=_person_side_samples(u,z,x0,x1,torso) & (v>=y0+.18*dy) & (v<=y0+.72*dy)
        arm_range=(z>=max(.15,torso-.80)) & (z<=torso+.15)
        extension=((upper & (z<torso-.35)) | side) & arm_range
        if not extension.any():
            continue
        anchors=middle & (abs(z-torso)<=.10)
        if not anchors.any():
            continue
        centre_error=((u-(x0+.5*dx))/dx)**2+((v-(y0+.44*dy))/dy)**2
        row,col=np.unravel_index(np.argmin(np.where(anchors,centre_error,np.inf)),z.shape)
        allowed=(upper | side) & arm_range
        flood_mask=np.ones((z.shape[0]+2,z.shape[1]+2),np.uint8)
        flood_mask[1:-1,1:-1]=~allowed
        cv2.floodFill(z.astype(np.float32),flood_mask,(int(col),int(row)),0.,.06,.06,
                      flags=4|cv2.FLOODFILL_MASK_ONLY|(2<<8))
        likely |= extension & (flood_mask[1:-1,1:-1]==2)
        _mark_foreground_against_torso(likely, upper & extension, upper, torso_samples, clipped_edges)
    return likely


def _clipped_surface(depth, body, rim, first, second, focal_px):
    surface = depth[rim]
    tolerance = PEER_DELTA_MM * .001
    observed = (surface >= pc._MIN_DEPTH_MM*.001) & (surface <= pc._MAX_DEPTH_MM*.001)
    anchors = observed & body[first] & body[second]
    for sample in (depth[first], depth[second]):
        anchors &= ((sample >= pc._MIN_DEPTH_MM*.001) & (sample <= pc._MAX_DEPTH_MM*.001)
                    & (np.abs(sample-surface) <= tolerance))
    supported = anchors.copy()
    if focal_px is not None and anchors.any():
        # A small hole in either inward row can interrupt the mask while
        # the outermost row still measures an unbroken sleeve. Only extend
        # from actual two-row anchors within the person's inward silhouette.
        # Bound the projection by 6 cm and by 10 sampled pixels near the lens.
        inward = body[:5] if rim == 0 else body[-5:]
        silhouette = inward.any(axis=0)
        columns = np.arange(len(surface))
        for order in (slice(None), slice(None, None, -1)):
            line = surface[order]
            continuous = observed[order] & silhouette[order]
            last_anchor = np.maximum.accumulate(np.where(anchors[order], columns, -1))
            splits = np.r_[True, ~continuous[:-1] | ~continuous[1:]
                           | (np.abs(np.diff(line)) > tolerance)]
            start = np.maximum.accumulate(np.where(splits, columns, 0))
            separation = columns-last_anchor
            supported[order] |= (continuous & (last_anchor >= start) & (separation <= 10)
                                 & (separation*line <= .06*focal_px)
                                 & (np.abs(line-line[np.maximum(last_anchor, 0)]) <= tolerance))
    return supported & ~body[rim]


def _mark_small_surface_gaps(depth, body, valid, suspect):
    """Defer a measured 2×2 mask gap only inside an observed person surface."""
    if min(body.shape) < 4:
        return
    # At each inner top-left pixel require a complete one-sample person rim.
    # A thin object continuing outside the patch therefore cannot qualify.
    ring = np.ones((4, 4), np.uint8)
    ring[1:3, 1:3] = 0
    enclosed = cv2.erode(body.astype(np.uint8), ring, anchor=(1, 1),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)[1:-2, 1:-2]
    missing = valid & ~body
    top_left, top_right = missing[1:-2, 1:-2], missing[1:-2, 2:-1]
    bottom_left, bottom_right = missing[2:-1, 1:-2], missing[2:-1, 2:-1]
    pairs = ((top_left & top_right) | (bottom_left & bottom_right)
             | (top_left & bottom_left) | (top_right & bottom_right))
    tolerance = PEER_DELTA_MM * .001
    for y, x in zip(*np.nonzero(enclosed & pairs)):
        patch = depth[y:y+4, x:x+4]
        inner = np.s_[y+1:y+3, x+1:x+3]
        if not valid[inner].all():
            continue
        samples = depth[inner][missing[inner]]
        near, far = samples.min(), samples.max()
        if far-near > tolerance:
            continue
        sides = (patch[0, 1:3], patch[-1, 1:3], patch[1:3, 0], patch[1:3, -1])
        if all(((side >= far-tolerance) & (side <= near+tolerance)).any() for side in sides):
            suspect[inner] |= missing[inner]


def _extend_clipped_foreground(depth, body, suspect, focal_px):
    """Follow a measured contour sideways within the clipped top of a person."""
    if focal_px is None or depth.shape[0] < 5:
        return
    # Two adjoining rows must already provide contour evidence. A single
    # end-of-image sample, or a hole through to a different surface, cannot
    # seed a new edge. Work only over the inward person silhouette.
    band = depth[:4]
    tol = PEER_DELTA_MM * .001
    anchors = (suspect[:4] & suspect[1:5] & (np.abs(band-depth[1:5]) <= tol))
    anchors[1:] |= (suspect[1:4] & suspect[:3] & (np.abs(band[1:]-band[:-1]) <= tol))
    if not anchors.any():
        return
    silhouette = body[:10].any(axis=0)
    columns = np.arange(band.shape[1])
    for order in (slice(None), slice(None, None, -1)):
        z = band[:, order]
        measured = ((z >= pc._MIN_DEPTH_MM*.001) & (z <= pc._MAX_DEPTH_MM*.001)
                    & silhouette[order])
        changes = ~measured[:, :-1] | ~measured[:, 1:] | (np.abs(np.diff(z, axis=1)) > tol)
        beginnings = np.maximum.accumulate(np.where(changes, columns[1:], 0), axis=1)
        anchor = np.maximum.accumulate(np.where(anchors[:, order], columns, -1), axis=1)
        joined = (anchor >= 0) & measured & ~body[:4, order]
        joined[:, 1:] &= anchor[:, 1:] >= beginnings
        gap = columns-anchor
        reference = np.take_along_axis(z, np.maximum(anchor, 0), axis=1)
        span_sq = (gap*np.maximum(z, reference)/focal_px)**2 + (z-reference)**2
        suspect[:4, order] |= joined & (gap <= 10) & (span_sq <= .06**2)


def person_contour_edges(z, person, windows, sampled_focal_px=(None, None)):
    """Measured returns at an ambiguous silhouette or its image-clipped edge."""
    if not person.any():
        return None
    # Distances below are measured on the sampled depth lattice (~320 samples wide).
    # Include neighbours just outside the bounding box, including above/below it.
    radius = 3
    kernel = np.ones((2*radius+1, 2*radius+1), np.uint8)
    suspect = np.zeros(z.shape, bool)
    # At the sensor boundary the far side of a silhouette is outside the image.
    # Use the measured surface inward and along the rim.
    for depth, body, edge, focal_px in ((z, person, suspect, sampled_focal_px[0]),
                                        (z.T, person.T, suspect.T, sampled_focal_px[1])):
        if depth.shape[0] < 3:
            continue
        for rim, first, second in ((0, 1, 2), (-1, -2, -3)):
            edge[rim] |= _clipped_surface(depth, body, rim, first, second, focal_px)
    for _, _, (rows, cols) in windows:
        roi = np.s_[max(0, rows.start-radius):min(z.shape[0], rows.stop+radius),
                    max(0, cols.start-radius):min(z.shape[1], cols.stop+radius)]
        depth = z[roi]
        valid = (depth >= pc._MIN_DEPTH_MM*.001) & (depth <= pc._MAX_DEPTH_MM*.001)
        body = person[roi] & valid
        if not body.any():
            continue
        # For a single missing mask sample, compare its four direct neighbours.
        enclosed = (body[:-2, 1:-1] & body[2:, 1:-1] & body[1:-1, :-2] & body[1:-1, 2:]
                    & valid[1:-1, 1:-1] & ~body[1:-1, 1:-1])
        y, x = np.nonzero(enclosed)
        y += 1
        x += 1
        centre = depth[y, x]
        supported = np.ones(centre.shape, bool)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            supported &= np.abs(depth[y+dy, x+dx]-centre) <= PEER_DELTA_MM*.001
        suspect[roi][y[supported], x[supported]] = True
        _mark_small_surface_gaps(depth, body, valid, suspect[roi])
        # Do not flag the back wall seen past a shoulder. Require a nearby person
        # surface at comparable range AND actual farther returns at the discontinuity.
        body_near = cv2.erode(np.where(body, depth, np.inf), kernel)
        body_far = cv2.dilate(np.where(body, depth, -np.inf), kernel)
        near_body = (depth >= body_near-.45) & (depth <= body_far+.45)
        measured = np.where(valid, depth, 0.)
        # A single stray deep pixel or a depth hole cannot supply a background witness.
        adjacent = np.maximum(cv2.erode(measured, np.ones((1, 2), np.uint8),
                                        borderType=cv2.BORDER_CONSTANT, borderValue=0.),
                              cv2.erode(measured, np.ones((2, 1), np.uint8),
                                        borderType=cv2.BORDER_CONSTANT, borderValue=0.))
        farther = cv2.dilate(adjacent, kernel)
        suspect[roi] |= valid & ~body & near_body & (farther > depth+.18)
    if any(rows.start <= 1 for _, _, (rows, _) in windows):
        _extend_clipped_foreground(z, person, suspect, sampled_focal_px[0])
    return suspect if suspect.any() else None


@dataclass
class Hits:
    time: float
    pose: tuple
    points: np.ndarray
    keys: np.ndarray
    confirmed: np.ndarray


class EvidenceMap:
    """Re-read logged depth, persist 3-D endpoint positions, insert occupied centres only once per output view."""
    def __init__(self,run,ttl=5.0):
        self.run=Path(run)
        self.folder,self.records,self.mounts,_=pc._read_depth_index(self.run)
        self.detections=[]
        self.pairs={}
        self.capture_times={}
        with (self.run/"events.jsonl").open(encoding="utf-8") as events:
            for line in events:
                r=json.loads(line)
                if r["event"]=="camera_registered_pair" and r.get("status")=="published":
                    key=(r["capture_generation"],r["source_monotonic"],r["color_device_us"],r["depth_device_us"])
                    self.pairs[key]=r["registered_published_monotonic"]
                elif r["event"]=="capture":
                    t=r.get("camera_timing") or {}
                    self.capture_times[(r["capture_id"],r["captured_at"])]=t.get("capture_generation")
                elif r["event"]=="target" and r.get("target"):
                    target=r["target"]
                    if target.get("captured_at") is not None and target.get("capture_id") is not None:
                        self.detections.append((r["emitted_at"],target["captured_at"],target["capture_id"],
                                                pc.person_boxes_for(r)))
        self.detections.sort(key=lambda r:r[0])
        self.pub=[r[0] for r in self.detections]
        self.ttl=ttl
        self.history=deque()
        self.epoch=None
        self.map=None
        self.last_evidence={}

    def boxes(self,frame,ready):
        i=bisect_right(self.pub,ready)-1
        while i>=0 and self.pub[i]>=frame.pair_host_s-.45:
            _,t,cap,boxes=self.detections[i]
            if (cap<=frame.cap and 0<=frame.pair_host_s-t<=.45 and
                    self.capture_times.get((cap,t))==frame.camera_generation):
                return boxes,cap
            i-=1
        return [],None

    def __call__(self,frame):
        generation,stamp=frame.camera_generation,frame.depth_host_s
        key=(generation,frame.pair_host_s,frame.color_device_us,frame.depth_device_us)
        ready=self.pairs[key]
        record=self.records[(generation,frame.pair_host_s)][0]
        binding=record["camera_binding"]
        mount=self.mounts[(generation,binding["device"]["serial"])]
        depth=pc._read_depth(self.folder,record)
        geom=pc.camera_geometry(binding,depth.shape)
        origin=np.array(frame.origin); res=frame.resolution
        if (not np.allclose(origin,[pc.X_MIN,pc.Y_MIN]) or not math.isclose(res,pc.RESOLUTION)
                or frame.grid.shape!=pc.GRID_SHAPE):
            raise ValueError("archive and navigation grid geometries disagree")
        boxes,box_cap=self.boxes(frame,ready)
        # The precomputed research grid can include detections published after depth.
        # Reconstruct now from raw depth; only a ready same-exposure box can extend the contact band.
        grid=pc.make_grid(depth,geom,mount,boxes if box_cap==frame.cap else ())
        epoch=(generation,frame.epoch)
        if self.epoch!=epoch:
            self.history.clear()
            self.map=HistoryMap(res,self.ttl,18.)
            self.floor_views=SourceFree(origin,res,self.ttl)
            rows,cols=np.indices(grid.shape)
            # Inspect the near field used when reconnecting a short route around the chassis.
            # Beyond this window the main map still contains all current and historical observations.
            x=origin[0]+(cols+.5)*res
            y=origin[1]+(rows+.5)*res
            self.near_field=x*x+y*y<=(BODY.radius+.45+res)**2
            self.epoch=epoch
        if self.history and self.history[-1].time>=stamp:
            raise ValueError("expected a new ordered exposure inside the active epoch")
        while self.history and stamp-self.history[0].time>self.ttl:
            self.history.popleft()
        self.map.update(stamp,frame.pose,grid,origin,epoch)
        accumulated=self.map.view(stamp,frame.pose,grid.shape,origin)
        static=np.where(accumulated==0,0,-1).astype(np.int8)
        step,u,v,rays=pc._sample_rays(geom)
        z=depth[::step,::step]*.001
        likely=person_candidates(depth,geom,boxes,u,v,z)
        local=pc.to_base(rays*z[...,None],mount)
        height=local[:,:,2]
        valid=(z>=pc._MIN_DEPTH_MM*.001)&(z<=pc._MAX_DEPTH_MM*.001)
        hits=valid&(height>float(mount.get("max_ground_height_m",.035)))&(height<=pc._BODY_TOP_M)
        dyn=np.zeros(grid.shape,bool)
        dr,dc=indices(local[likely&valid],origin,res,grid.shape)
        dyn[dr,dc]=grid[dr,dc]==1
        # Genuine non-person returns sharing a 2-D cell with a person remain observable.
        sr,sc=indices(local[hits&~likely],origin,res,grid.shape)
        static[sr,sc]=1
        current_static=(grid==1)&~dyn
        static[current_static]=1
        static[(grid==1)&dyn&(static!=1)]=-1
        wx=change_frame(local[hits&~likely],frame.pose)
        keys,idx=np.unique(voxel_keys(wx,res),return_index=True)
        wx=wx[idx]
        confirmed=np.zeros(len(wx),bool)
        retained=np.zeros(grid.shape,bool)
        cleared=0
        for old in self.history:
            gone=cleared_by_depth(old.points,frame.pose,geom,mount,depth)
            if gone.any():
                keep=~gone
                cleared+=int(gone.sum())
                old.points,old.keys,old.confirmed=old.points[keep],old.keys[keep],old.confirmed[keep]
            elapsed=stamp-old.time
            if elapsed>=.20 and (math.dist(old.pose[:2],frame.pose[:2])>=.04 or
                                  abs(math.remainder(old.pose[2]-frame.pose[2],2*math.pi))>=math.radians(2)):
                _,oi,ni=np.intersect1d(old.keys,keys,assume_unique=True,return_indices=True)
                old.confirmed[oi]=True
                confirmed[ni]=True
            # Use measured endpoints, without expanding every intersecting cell twice.
            rr,cc=indices(change_frame(old.points[old.confirmed],frame.pose,True),origin,res,grid.shape)
            retained[rr,cc]=True
        static[retained&(grid==-1)]=1
        self.floor_views.add(frame.cap,epoch,stamp,frame.pose,grid)
        candidates=np.argwhere(self.near_field&(static==-1)&~dyn&(grid==-1))
        recovered=0
        if len(candidates):
            codes,_=self.floor_views.query(candidates,epoch=epoch,stamp=stamp,pose=frame.pose)
            rows,cols=candidates[codes==0].T
            static[rows,cols]=0
            recovered=len(rows)
        self.history.append(Hits(stamp,frame.pose,wx,keys,confirmed))
        self.last_evidence={"cap":frame.cap,"box_cap":box_cap,"current_occupied":int((grid==1).sum()),
                            "current_dynamic_candidates":int(dyn.sum()),
                            "history_occupied_cells":int((retained&(grid==-1)).sum()),
                            "ray_cleared_history_points":cleared,"source_free_recovered":recovered}
        return static,dyn


def factory(run):
    return EvidenceMap(run)
