"""Diagnostic coarse point cloud, produced from real depth and SE(2) only.

The only input is a borrowed immutable packet, its rear-axle pose at the exact
depth exposure, and already available wheel feedback. Nothing reads the device.
Coordinates are forward, left, up in metres. Unseen regions have no points.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from .action_execution import motion_between_exposures
from .map_depth_filter import NEAR_MM, isolated_samples
from .perception import camera_geometry, registered_ray, to_base
from .spatial_frames import compose_planar as _compose, inverse_planar as _inverse

# Height above the chassis ground plane: 1.25 m body plus 0.15 m clearance.
MAX_ENVIRONMENT_HEIGHT_M = 1.40


@lru_cache(maxsize=3)
def _rays(geom, stride):
    v, u = np.mgrid[stride//2:geom.height:stride, stride//2:geom.width:stride]
    xy = registered_ray(u, v, geom)
    rays = np.concatenate([xy, np.ones_like(xy[..., :1])], axis=2)
    raw, _ = cv2.projectPoints(rays.reshape(-1, 3), np.zeros(3), np.zeros(3),
                               geom.matrix(), np.array(geom.distortion))
    return rays, raw.reshape(*u.shape, 2) / (geom.width, geom.height)


def _points(packet, mount, stride, max_range):
    depth = packet.depth_mm
    if depth.dtype != np.uint16:
        raise ValueError("expected uint16 registered depth millimetres")
    geom = camera_geometry(packet.binding, depth.shape)
    stride = min(stride, geom.width, geom.height)
    rays, uv = _rays(geom, stride)
    z = depth[stride//2::stride, stride//2::stride] * .001
    valid = (z >= .15) & (z <= max_range)
    if mount.get('map_near_filter') is True:
        r,c=np.nonzero(valid&(z<NEAR_MM*.001))
        if len(r):
            bad=isolated_samples(depth,r*stride+stride//2,c*stride+stride//2)
            valid[r[bad],c[bad]]=False
    for x1, y1, x2, y2 in packet.person_boxes or ():
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("invalid normalized raw RGB person box")
        valid &= ~((uv[..., 0] >= x1) & (uv[..., 0] <= x2) &
                   (uv[..., 1] >= y1) & (uv[..., 1] <= y2))
    return to_base(rays[valid] * z[valid, None], mount)


def _atomic(path, write):
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("wb") as stream:
            write(stream)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@dataclass(frozen=True)
class _Frame:
    packet: object
    pose: tuple
    epoch: tuple
    wheels: tuple
    received_at: float

    @property
    def stamp(self):
        return self.packet.depth_exposure_s


class LivePointCloud:
    """One latest-frame slot, one disk owner, no work on the motor path.

    `pose` is in the supplied visual epoch, at packet.depth_exposure_s.
    Caller retains immutable image and feedback values. Epochs are monotonic
    integer (camera_generation, visual_epoch). Never supply commanded RPM.
    """
    def __init__(self, root, mount, *, wheel_model=None, voxel_m=.12, stride=16,
                 max_range_m=8., max_voxels=60000, frame_interval_s=.25,
                 write_interval_s=1., clock=time.monotonic):
        self.root, self.mount, self.model = Path(root), dict(mount), wheel_model
        if (not all(map(math.isfinite, (voxel_m, max_range_m, frame_interval_s, write_interval_s)))
                or min(voxel_m, max_range_m, write_interval_s) <= 0 or frame_interval_s < 0
                or not isinstance(stride, int) or stride < 1
                or not isinstance(max_voxels, int) or max_voxels < 8):
            raise ValueError("invalid live cloud configuration")
        self.voxel_m, self.stride, self.max_range = voxel_m, stride, max_range_m
        self.max_voxels, self.frame_interval, self.write_interval = max_voxels, frame_interval_s, write_interval_s
        self.clock = clock
        self._cv, self._thread = threading.Condition(), None
        self._pending = self._head = None
        self._closing = self._busy = False
        self.submitted = self.overwritten = self.out_of_order = 0
        self.error = self.last_rejection = None
        self.last_bridge_error = None
        self.rejected_frames = 0
        self._segments = []
        self._pending_poses = []
        self._cells = {}
        self._scale = voxel_m
        self._epoch = self._transform = self._previous = self._previous_packet = self._deferred = None
        self._dirty = False

    def start(self):
        with self._cv:
            if self._thread is not None or self._closing:
                raise RuntimeError("cloud worker already started or closed")
            self._thread = threading.Thread(target=self._run, name="attue-coarse-cloud", daemon=True)
            self._thread.start()
        return self

    def submit(self, packet, *, pose, epoch, wheels=()):
        if pose is None:
            return False
        epoch = tuple(epoch)
        pose = tuple(pose)
        if (len(epoch) != 2 or not all(isinstance(i, (int, np.integer)) for i in epoch)
                or epoch[0] != packet.camera_generation or len(pose) != 3
                or not all(map(math.isfinite, (*pose, packet.depth_exposure_s)))):
            return False
        frame = _Frame(packet, tuple(map(float, pose)), tuple(map(int, epoch)), tuple(wheels), self.clock())
        gen, ep = frame.epoch
        cap, stamp = int(packet.cap), frame.stamp
        with self._cv:
            if self._thread is None or self._closing or self.error:
                return False
            if self._head is not None:
                g, e, c, t = self._head
                if gen < g or gen == g and (ep < e or cap <= c or stamp <= t):
                    self.out_of_order += 1
                    return False
            self._head = gen, ep, cap, stamp
            self.submitted += 1
            self.overwritten += self._pending is not None
            self._pending = frame
            self._cv.notify()
            return True

    def close(self, timeout=8.):
        with self._cv:
            self._closing = True
            self._cv.notify()
        if self._thread:
            self._thread.join(timeout)
        return not self.error and (self._thread is None or not self._thread.is_alive())

    def wait_idle(self, timeout=8.):
        """Offline replay barrier. The live producer only calls submit()."""
        with self._cv:
            ready = self._cv.wait_for(lambda: self.error or (self._pending is None and not self._busy),
                                      timeout=timeout)
            return bool(ready and not self.error)

    def _new_segment(self, frame, reason):
        if self._dirty:
            self._export()
        index = len(self._segments)
        self._cells = {}
        self._scale = self.voxel_m
        self._transform = _inverse(frame.pose)
        self._segments.append(dict(file="global.ply" if index == 0 else f"segment-{index+1:04}.ply",
            origin="rear axle at first included depth exposure", first_epoch_pose=frame.pose,
            first_cap=int(frame.packet.cap),
            first_exposure=frame.stamp, first_epoch=frame.epoch, start_reason=reason, frames=0,
            unmasked_frames=0, bridges=0, vertices=0, voxel_m=self._scale))
        self._epoch = frame.epoch

    def _bridge(self, frame, history, submitted_at):
        if not self.model or self._previous is None or frame.epoch[0] != self._epoch[0]:
            return None
        last_stamp, pose = self._previous
        try:
            rows = tuple(row for row in history if row[0] <= submitted_at)
            delta, _ = motion_between_exposures(rows, last_stamp, frame.stamp, self.model)
            if not all(map(math.isfinite, delta)):
                return None
        except (ValueError, TypeError, IndexError):
            return None
        return _compose(_compose(pose, delta), _inverse(frame.pose))

    def _place(self, frame, xyz):
        pose = _compose(self._transform, frame.pose)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        xyz = xyz.copy()
        xyz[:, :2] = xyz[:, :2] @ np.array([[c, s], [-s, c]]) + pose[:2]
        self._insert(xyz)
        seg = self._segments[-1]
        seg.update(last_cap=int(frame.packet.cap), last_epoch=frame.epoch,
                   last_exposure=frame.stamp, last_axle_pose=pose, frames=seg["frames"]+1,
                   unmasked_frames=seg["unmasked_frames"]+int(frame.packet.person_boxes is None))
        self._previous = frame.stamp, pose
        self._previous_packet = frame.packet
        self._pending_poses.append(dict(file=seg["file"], cap=int(frame.packet.cap),
                                        exposure=frame.stamp, epoch=frame.epoch, pose=pose))
        self._dirty = True

    def _insert(self, xyz):
        while True:
            keys = np.floor(xyz / self._scale).astype(np.int64)
            for k, point in zip(keys.tolist(), xyz.tolist()):
                self._cells.setdefault(tuple(k), point)
            if len(self._cells) <= self.max_voxels:
                return
            # Retain measured representatives over the WHOLE covered trajectory.
            # Doubling never invents a surface at the voxel centre.
            self._scale *= 2
            xyz = np.asarray(list(self._cells.values()), dtype=float)
            self._cells.clear()

    def _resolve_boundary(self, frame, xyz, wheels, received_at, *, split):
        transform = self._bridge(frame, wheels, received_at)
        if transform is None and not split:
            return False
        source = "accepted_wheel_se2"
        if (transform is None and self._previous is not None and frame.epoch[0] == self._epoch[0]
                and 0 < frame.stamp-self._previous[0] <= .60
                and getattr(self._previous_packet, "image", None) is not None
                and getattr(frame.packet, "image", None) is not None
                and self._previous_packet.person_boxes is not None and frame.packet.person_boxes is not None):
            from .pointcloud_reset import estimate_reset_motion
            try:
                delta = estimate_reset_motion(self._previous_packet, frame.packet, self.mount)
            except (cv2.error, ValueError, TypeError, IndexError, AttributeError) as exc:
                # The points in each segment remain valid when the image pair
                # cannot establish their relationship.
                self.last_bridge_error = {"cap": int(frame.packet.cap), "reason": str(exc)}
                delta = None
            if delta is not None and len(delta) == 3 and all(map(math.isfinite,delta)):
                source = "rgbd_static_overlap"
                transform = _compose(_compose(self._previous[1],delta),_inverse(frame.pose))
        if transform is None:
            self._new_segment(frame, "disconnected_visual_epoch")
        else:
            old_epoch = self._epoch
            self._epoch, self._transform = frame.epoch, transform
            seg = self._segments[-1]
            seg["bridges"] += 1
            row = dict(source=source, file=seg["file"], old_epoch=old_epoch,
                       new_epoch=frame.epoch, from_exposure=self._previous[0],
                       to_exposure=frame.stamp, cap=int(frame.packet.cap), segment_from_epoch=transform)
            with (self.root/"bridges.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False)+"\n")
        self._place(frame, xyz)
        return True

    def _consume(self, frame):
        xyz = _points(frame.packet, self.mount, self.stride, self.max_range)
        if len(xyz) == 0:
            raise ValueError("no retained sampled depth endpoints")
        # Filter before voxel selection so a ceiling return cannot displace a
        # lower obstacle in the same voxel. An all-high frame still has a pose.
        xyz = xyz[xyz[:, 2] <= MAX_ENVIRONMENT_HEIGHT_M]
        if self._deferred is not None:
            pending, pts = self._deferred
            self._deferred = None
            # Only use a newer arrival's rows when they belong to the same
            # camera and same new visual episode as the unresolved boundary.
            same = pending.epoch == frame.epoch
            self._resolve_boundary(pending, pts, frame.wheels if same else pending.wheels,
                                   frame.received_at if same else pending.received_at, split=True)
        if not self._segments or self._epoch[0] != frame.epoch[0]:
            self._new_segment(frame, "initial" if not self._segments else "camera_generation_changed")
        elif self._epoch != frame.epoch:
            can_retry = self.model is not None and 0 < frame.stamp-self._previous[0] <= .60
            if not self._resolve_boundary(frame, xyz, frame.wheels, frame.received_at, split=not can_retry):
                self._deferred = frame, xyz
            return
        self._place(frame, xyz)

    def _export(self):
        seg = self._segments[-1]
        xyz = np.asarray(list(self._cells.values()), dtype="<f4").reshape(-1,3)
        header = ("ply\nformat binary_little_endian 1.0\n"
                  "comment measured depth endpoints; axle frame x forward y left z up; units metres\n"
                  f"comment environment Z <= {MAX_ENVIRONMENT_HEIGHT_M:.2f} m before voxel fusion\n"
                  f"comment last_cap {seg['last_cap']} last_exposure {seg['last_exposure']}\n"
                  f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
        def write(stream):
            stream.write(header.encode("ascii"))
            stream.write(xyz.tobytes())
        _atomic(self.root/seg["file"], write)
        # Flush only on this diagnostic worker, with the PLY snapshot it describes.
        with (self.root/"axle_poses.jsonl").open("a", encoding="utf-8") as stream:
            for row in self._pending_poses:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        self._pending_poses.clear()
        seg.update(vertices=len(xyz), voxel_m=self._scale)
        self._dirty = False

    def _status(self, state):
        with self._cv:
            stats=dict(submitted=self.submitted, overwritten=self.overwritten, out_of_order=self.out_of_order)
        record=dict(state=state, error=self.error, rejected_frames=self.rejected_frames,
                    last_rejection=self.last_rejection,last_bridge_error=self.last_bridge_error,
                    units="metres", initial_voxel_m=self.voxel_m,
                    max_voxels_per_segment=self.max_voxels, sample_stride_px=self.stride,
                    max_optical_z_m=self.max_range, max_environment_height_m=MAX_ENVIRONMENT_HEIGHT_M,
                    segments=self._segments,
                    coverage="Sampled measured endpoints only; missing space is unobserved. Known person boxes are excluded; unmasked frames may include movers.",
                    alignment="Relative RGB-D poses. Same-camera resets require continuous measured wheels or verified static RGB-D overlap; see bridges.jsonl. Separate PLYs have unrelated origins.",
                    **stats)
        raw=(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf-8")
        _atomic(self.root/"status.json",lambda stream: stream.write(raw))

    def _run(self):
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            if (self.root/"status.json").exists() or (self.root/"global.ply").exists():
                raise FileExistsError("cloud output directory already contains a prior run")
            try:
                if hasattr(os, "setpriority"):
                    tid=threading.get_native_id()
                    priority=os.getpriority(os.PRIO_PROCESS,tid)
                    os.setpriority(os.PRIO_PROCESS,tid,max(priority,5))
            except OSError:
                pass
            self._status("running")
            next_frame=0.
            next_write=time.monotonic()+self.write_interval
            while True:
                with self._cv:
                    while not self._closing:
                        now=time.monotonic()
                        if self._pending is not None and now>=next_frame or now>=next_write:
                            break
                        deadline=min(next_frame,next_write) if self._pending is not None else next_write
                        self._cv.wait(max(0.,deadline-now))
                    done=self._closing and self._pending is None
                    take=self._pending is not None and (self._closing or time.monotonic()>=next_frame)
                    frame=self._pending if take else None
                    if take:
                        self._pending=None
                        self._busy=True
                if done:
                    if self._deferred is not None:
                        pending, pts=self._deferred
                        self._resolve_boundary(pending,pts,pending.wheels,pending.received_at,split=True)
                        self._deferred=None
                    if self._dirty:
                        self._export()
                    self._status("closed")
                    return
                if frame is not None:
                    next_frame=time.monotonic()+self.frame_interval
                    try:
                        self._consume(frame)
                    except (ValueError,TypeError,IndexError) as exc:
                        self.rejected_frames+=1
                        self.last_rejection=dict(cap=int(frame.packet.cap),reason=str(exc))
                    finally:
                        with self._cv:
                            self._busy=False
                            self._cv.notify_all()
                if time.monotonic()>=next_write:
                    if self._dirty:
                        self._export()
                    self._status("running")
                    next_write=time.monotonic()+self.write_interval
        except Exception as exc:
            with self._cv:
                self.error=f"{type(exc).__name__}: {exc}"
                self._cv.notify_all()
            if not isinstance(exc, FileExistsError) and self.root.is_dir():
                try:
                    self._status("failed")
                except OSError:
                    pass

