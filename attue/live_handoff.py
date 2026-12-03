"""Use one current RGB-D exposure for driving while visual localization runs independently."""
from collections import deque
import math
import time

from .action_execution import motion_between_exposures
from .handoff_cells import complete_current
from .live_mapping import MappingResult, prepare_current
from .spatial_frames import compose_planar, inverse_planar


def pose_at(stamp, pose_stamp, pose, wheels, model, motion_since):
    """Express the axle at stamp in the same odometry frame as the visual anchor."""
    if pose is None or not all(map(math.isfinite, (stamp, pose_stamp, *pose))):
        return None
    if stamp == pose_stamp:
        return pose
    try:
        movement, _ = motion_since(wheels, min(stamp, pose_stamp), max(stamp, pose_stamp),
                                        model, max_interval_sec=.60)
    except ValueError:
        return None
    return compose_planar(pose,inverse_planar(movement) if stamp<pose_stamp else movement)


class CurrentView:
    """Only wheel travel since a confirmed visual pose is used to locate a new depth frame."""
    def __init__(self, mount, model, motion_since, clock=time.monotonic):
        self.mount, self.model, self.motion_since, self.clock = mount, model, motion_since, clock
        self.exposure_motion = motion_between_exposures if model is not None else motion_since
        self.frames = deque(maxlen=40)
        self.reason = "waiting_for_visual_anchor"

    def remember(self, packet, grid):
        stamp = packet.depth_exposure_s
        if self.frames and self.frames[-1][0] != packet.camera_generation:
            self.frames.clear()
        if not self.frames or self.frames[-1][1] < stamp:
            self.frames.append((packet.camera_generation, stamp, grid))
        while self.frames and stamp-self.frames[0][1] > .60:
            self.frames.popleft()

    def observe(self, packet, anchor, wheels, *, layers=None):
        if (anchor is None or anchor.pose is None or anchor.camera_generation != packet.camera_generation
                or not 0 <= packet.depth_exposure_s-anchor.depth_exposure_s <= .60):
            self.reason = "waiting_for_visual_anchor"
            return None
        stamp, ref = packet.depth_exposure_s, anchor.depth_exposure_s
        pose = pose_at(stamp, ref, anchor.pose, wheels, self.model, self.exposure_motion)
        if pose is None:
            self.reason = "wheel_history_gap"
            return None
        if (packet.cap == anchor.cap and stamp == ref
                and getattr(anchor,"source",None) != "registered_rgbd_pnp_visual_only"):
            return anchor
        grid, static, dynamic, _ = layers if layers is not None else prepare_current(packet,self.mount)
        self.remember(packet, grid)
        intermediate = []
        epoch = (anchor.camera_generation, anchor.epoch)
        for gen, t, raw in self.frames:
            if gen == epoch[0] and ref < t < stamp:
                at = pose_at(t, ref, anchor.pose, wheels, self.model, self.exposure_motion)
                if at is None:
                    intermediate = None
                    break
                intermediate.append((t, at, raw))
        static, dynamic = complete_current(grid, static, dynamic, pose, stamp, epoch,
                       anchor if intermediate is not None else None, intermediate or (),
                       origin=anchor.origin, resolution=anchor.resolution)
        self.reason = None
        return MappingResult(packet.cap, packet.camera_generation, anchor.epoch,
                  packet.color_device_us, packet.depth_device_us, packet.color_exposure_s, stamp,
                  self.clock(), pose, None, "wheel_aligned", "current_depth_at_measured_pose",
                  0, None, None, grid, static, dynamic, origin=anchor.origin, resolution=anchor.resolution,
                  source="current_rgbd_visual_anchor_wheels")
