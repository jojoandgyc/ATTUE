"""An explicit coordinate scope for the current live odometry epoch.

This is a frame declaration, not a graph snapshot or a localization bridge.
The identity transform names the existing odometry coordinates; empty hints
provide no occupied or free-space evidence. Each epoch has its own world.
"""
from dataclasses import dataclass, field, fields
import math
import threading
import time
from uuid import uuid4

import numpy as np

from .live_mapping import MappingResult, ExposureClockError, _validate_clock
from .spatial_frames import odom_frame_id


_IDENTITY = np.frombuffer(np.eye(4, dtype=np.float64).tobytes(), np.float64).reshape(4, 4)
_EMPTY_POINTS = np.frombuffer(b"", np.float64).reshape(0, 3)


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) and value >= 0


def _time(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_)) and math.isfinite(value) and value >= 0)


@dataclass(frozen=True)
class LocalOdometrySnapshot:
    session_id: str
    generation: int
    epoch: tuple
    source_cap: int
    source_stamp: float
    published_at: float
    submap_id: str = field(init=False)
    frame_id: str = field(init=False)
    revision: int = field(default=1, init=False)
    T_map_from_odom: np.ndarray = field(default_factory=lambda: _IDENTITY, init=False,
                                      repr=False, compare=False)
    static_points_map: np.ndarray = field(default_factory=lambda: _EMPTY_POINTS, init=False,
                                         repr=False, compare=False)
    keyframes: int = field(default=0, init=False)
    visual_edges: int = field(default=0, init=False)
    confidence: str = field(default="odometry_only", init=False)
    provenance: str = field(default="local_rgbd_odometry", init=False)
    schema_version: int = field(default=1, init=False)
    continuity_verified: bool = field(default=False, init=False)
    reference_scope: object = field(default=None, init=False)
    reference_caps: tuple = field(default=(), init=False)
    query_caps: tuple = field(default=(), init=False)
    link_status: str = field(default="local_odometry", init=False)

    def __post_init__(self):
        if not isinstance(self.session_id, str) or not self.session_id or len(self.session_id) > 256:
            raise ValueError("expected an explicit live odometry session identity")
        epoch = tuple(self.epoch)
        if (len(epoch) != 2 or not all(_integer(v) for v in (*epoch, self.generation, self.source_cap))
                or epoch[0] != self.generation or not _time(self.source_stamp)
                or not _time(self.published_at) or self.source_stamp > self.published_at):
            raise ValueError("invalid local odometry source or epoch")
        epoch = tuple(int(v) for v in epoch)
        object.__setattr__(self, "epoch", epoch)
        object.__setattr__(self, "generation", int(self.generation))
        object.__setattr__(self, "source_cap", int(self.source_cap))
        object.__setattr__(self, "submap_id", f"local-submap-g{epoch[0]}-e{epoch[1]}")
        object.__setattr__(self, "frame_id", odom_frame_id(epoch))

    @property
    def scope(self):
        return self.session_id, self.submap_id, self.frame_id, self.generation, self.epoch

    @property
    def world_scope(self):
        # Exploration consumers use the same three-part shape as graph worlds.
        # frame_id contains the epoch, so this never links two odometry origins.
        return self.session_id, self.frame_id, self.generation

    def matches(self, generation, epoch, *, session_id=None, submap_id=None, frame_id=None):
        try:
            epoch = tuple(epoch)
        except TypeError:
            return False
        return (_integer(generation) and len(epoch) == 2 and all(_integer(v) for v in epoch)
                and generation == self.generation and epoch == self.epoch
                and (session_id is None or session_id == self.session_id)
                and (submap_id is None or submap_id == self.submap_id)
                and (frame_id is None or frame_id == self.frame_id))

    def payload(self):
        return {item.name: getattr(self, item.name) for item in fields(self)}

    def __reduce__(self):
        # Reconstruct constants from immutable byte buffers after IPC/pickle.
        return type(self), (self.session_id, self.generation, self.epoch,
                            self.source_cap, self.source_stamp, self.published_at)


class LocalOdometryFrames:
    """One live session and one cached immutable declaration; no image history.

    A valid reset result retires an older epoch even while its pose is None.
    Re-reading an observation preserves its original exposure/publication times.
    """
    def __init__(self, session_id=None, *, clock=time.monotonic):
        session_id = uuid4().hex if session_id is None else session_id
        if not isinstance(session_id, str) or not session_id or len(session_id) > 256:
            raise ValueError("expected an explicit live odometry session identity")
        if not callable(clock):
            raise TypeError("odometry clock must be callable")
        self.session_id, self.clock = session_id, clock
        self._lock = threading.Lock()
        self._epoch = self._key = self._snapshot = None

    def snapshot(self, observation):
        if not isinstance(observation, MappingResult) or not _integer(observation.epoch):
            return None
        try:
            _validate_clock(observation)
        except (ExposureClockError, TypeError, ValueError, OverflowError):
            return None
        published, now = observation.published_at, self.clock()
        if (not _time(published) or not _time(now)
                or not max(observation.color_exposure_s, observation.depth_exposure_s) <= published <= now):
            return None
        epoch = int(observation.camera_generation), int(observation.epoch)
        with self._lock:
            if self._epoch is not None and epoch < self._epoch:
                return None
            if epoch != self._epoch:
                self._epoch, self._key, self._snapshot = epoch, None, None
            if observation.pose is None:
                return None
            try:
                pose = np.asarray(observation.pose, dtype=np.float64)
            except (TypeError, ValueError, OverflowError):
                return None
            if pose.shape != (3,) or not np.isfinite(pose).all():
                return None
            if observation.source in ("registered_rgbd_pnp", "registered_rgbd_pnp_visual_only"):
                usable = observation.quality == "tracking" and observation.reason == "estimated"
            elif observation.source == "current_rgbd_visual_anchor_wheels":
                usable = (observation.quality == "wheel_aligned"
                          and observation.reason == "current_depth_at_measured_pose")
            else:
                usable = False
            if not usable:
                return None
            key = epoch, observation.cap, observation.depth_exposure_s, published
            if key != self._key:
                self._snapshot = LocalOdometrySnapshot(self.session_id, epoch[0], epoch,
                    observation.cap, observation.depth_exposure_s, published)
                self._key = key
            return self._snapshot
