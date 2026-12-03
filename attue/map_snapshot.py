"""Immutable, bounded static-feature hints from one background graph submap.

T_A_from_B maps homogeneous column coordinates from B into A. Sparse ORB
points are positive surface hints, never proof that the gaps between them are
free. Different odometry epochs share a world frame only after independent
RGB-D geometric evidence verifies the bridge; the local scope never changes.
"""
from dataclasses import dataclass, fields
import math

import numpy as np


SCHEMA_VERSION = 1
MAX_POINTS = 8192
MAX_KEYFRAMES = 120


def rigid_transform(value):
    value = np.asarray(value, dtype=np.float64)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], (0., 0., 0., 1.), atol=1e-9)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-6)
            or not math.isclose(float(np.linalg.det(value[:3, :3])), 1., abs_tol=1e-6)):
        raise ValueError("expected finite proper SE(3) map transform")
    return np.frombuffer(value.tobytes(), dtype=np.float64).reshape(4, 4)


def _points(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 3 or not np.isfinite(value).all():
        raise ValueError("expected finite Nx3 map points")
    return value


@dataclass(frozen=True)
class MapSnapshot:
    session_id: str
    submap_id: str
    frame_id: str
    generation: int
    epoch: tuple
    revision: int
    source_cap: int
    source_stamp: float
    published_at: float
    T_map_from_odom: np.ndarray
    static_points_map: np.ndarray
    keyframes: int
    visual_edges: int
    confidence: str
    provenance: str = "person_masked_registered_rgbd_orb"
    schema_version: int = SCHEMA_VERSION
    continuity_verified: bool = False
    reference_scope: tuple | None = None
    reference_caps: tuple = ()
    query_caps: tuple = ()
    link_status: str = "new_submap"

    def __post_init__(self):
        for value in (self.session_id, self.submap_id, self.frame_id):
            if not isinstance(value, str) or not value or len(value) > 256:
                raise ValueError("expected explicit graph frame identity")
        epoch = tuple(self.epoch)
        integers = (self.generation, self.revision, self.source_cap,
                    self.keyframes, self.visual_edges, *epoch)
        if (len(epoch) != 2 or any(not isinstance(v, (int, np.integer))
                                  or isinstance(v, (bool, np.bool_)) or v < 0 for v in integers)
                or epoch[0] != self.generation or self.revision < 1
                or not 1 <= self.keyframes <= MAX_KEYFRAMES or self.schema_version != SCHEMA_VERSION
                or self.confidence not in ("odometry_only", "visual_loop_verified")
                or (self.visual_edges > 0) != (self.confidence == "visual_loop_verified")
                or self.provenance != "person_masked_registered_rgbd_orb"
                or not all(map(math.isfinite, (self.source_stamp, self.published_at)))
                or not 0 <= self.source_stamp <= self.published_at):
            raise ValueError("invalid graph snapshot scope or provenance")
        points = _points(self.static_points_map)
        if len(points) > MAX_POINTS:
            raise ValueError("graph snapshot exceeds bounded point budget")
        object.__setattr__(self, "epoch", epoch)
        reference = None if self.reference_scope is None else tuple(self.reference_scope)
        refs, queries = tuple(self.reference_caps), tuple(self.query_caps)
        if not isinstance(self.continuity_verified, bool):
            raise ValueError("invalid continuity evidence")
        if self.continuity_verified:
            if (reference is None or len(reference) != 5
                    or reference[0] != self.session_id or reference[2] != self.frame_id
                    or reference[3] != self.generation or reference[1] == self.submap_id
                    or self.link_status != "localized"
                    or len(set(refs)) < 2 or len(set(queries)) < 2
                    or any(not isinstance(v, (int, np.integer)) or isinstance(v, bool)
                           or v < 0 for v in (*refs, *queries))
                    or max(queries) > self.source_cap):
                raise ValueError("missing independent submap continuity evidence")
            reference = (*reference[:4], tuple(reference[4]))
        elif reference is not None or refs or queries or self.link_status == "localized":
            raise ValueError("unverified submap cannot claim a reference frame")
        object.__setattr__(self, "reference_scope", reference)
        object.__setattr__(self, "reference_caps", refs)
        object.__setattr__(self, "query_caps", queries)
        object.__setattr__(self, "T_map_from_odom", rigid_transform(self.T_map_from_odom))
        object.__setattr__(self, "static_points_map",
            np.frombuffer(points.tobytes(), dtype=np.float64).reshape(-1, 3))

    @property
    def scope(self):
        return self.session_id, self.submap_id, self.frame_id, self.generation, self.epoch

    @property
    def world_scope(self):
        """Coordinate identity shared only through verified submap links."""
        return self.session_id, self.frame_id, self.generation

    def matches(self, generation, epoch, *, session_id=None, submap_id=None, frame_id=None):
        return (generation == self.generation and tuple(epoch) == self.epoch
                and (session_id is None or session_id == self.session_id)
                and (submap_id is None or submap_id == self.submap_id)
                and (frame_id is None or frame_id == self.frame_id))

    def payload(self):
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def __reduce__(self):
        # Multiprocessing/pickle must re-run validation and immutable-buffer
        # construction; NumPy's default pickle otherwise recreates writable data.
        return type(self), tuple(getattr(self, field.name) for field in fields(self))


def from_keyframes(frames, poses, *, session_id, submap_id, epoch, source_stamp,
                   published_at, correction, visual_edges=0, max_points=MAX_POINTS,
                   frame_id=None, revision=None, continuity_verified=False,
                   reference_scope=None, reference_caps=(), query_caps=(), link_status="new_submap"):
    """Producer-only bounded sampling; optimization and file I/O stay elsewhere."""
    if (not frames or len(frames) != len(poses) or len(frames) > MAX_KEYFRAMES
            or not isinstance(max_points, int) or not 1 <= max_points <= MAX_POINTS):
        raise ValueError("invalid bounded keyframe snapshot input")
    mapped = []
    for frame, pose in zip(frames, poses):
        points = _points(frame.points)
        pose = rigid_transform(pose)
        # At most 256 points/keyframe keeps snapshot cost independent of camera
        # resolution or an accidental extractor feature-count increase.
        if len(points) > 256:
            points = points[np.linspace(0, len(points)-1, 256, dtype=int)]
        mapped.append(points @ pose[:3, :3].T + pose[:3, 3])
    mapped = np.concatenate(mapped)
    if len(mapped):
        _, index = np.unique(np.floor(mapped/.10).astype(np.int64), axis=0, return_index=True)
        mapped = mapped[np.sort(index)]
        if len(mapped) > max_points:
            mapped = mapped[np.linspace(0, len(mapped)-1, max_points, dtype=int)]
    return MapSnapshot(session_id, submap_id, frame_id or submap_id, int(epoch[0]), tuple(epoch),
        len(frames) if revision is None else revision, int(frames[-1].cap), float(source_stamp), float(published_at),
        correction, mapped, len(frames), int(visual_edges),
        "visual_loop_verified" if visual_edges else "odometry_only",
        continuity_verified=continuity_verified, reference_scope=reference_scope,
        reference_caps=reference_caps, query_caps=query_caps, link_status=link_status)


def map_points_to_odom(snapshot, points, *, generation, epoch, session_id=None,
                       submap_id=None, frame_id=None):
    """Project only with the explicitly matching local odometry reference."""
    if not snapshot.matches(generation, epoch, session_id=session_id,
                            submap_id=submap_id, frame_id=frame_id):
        raise ValueError("graph snapshot has no verified transform to this odometry scope")
    points = _points(points)
    transform = snapshot.T_map_from_odom
    return (points-transform[:3, 3]) @ transform[:3, :3]


def map_xy_to_odom(snapshot, xy, *, generation, epoch, map_z=0., **scope):
    """Planar map goal helper; caller explicitly chooses its map-plane height."""
    xy = np.asarray(xy, dtype=np.float64)
    if xy.shape != (2,) or not np.isfinite(xy).all() or not math.isfinite(map_z):
        raise ValueError("expected finite planar map goal")
    return tuple(map_points_to_odom(snapshot, [[*xy, map_z]], generation=generation,
                                   epoch=epoch, **scope)[0, :2])


def occupied_hints_odom(snapshot, *, generation, epoch, min_height=.12,
                        max_height=1.25, **scope):
    """Return sparse positive hints in current axle-odometry coordinates.

    Height filtering assumes the existing local z-up odometry reference. It
    does not classify unseen space, clear cells, or certify a drivable corridor.
    """
    if not all(map(math.isfinite, (min_height, max_height))) or min_height >= max_height:
        raise ValueError("invalid static hint height interval")
    points = map_points_to_odom(snapshot, snapshot.static_points_map,
                               generation=generation, epoch=epoch, **scope)
    return points[(points[:, 2] >= min_height) & (points[:, 2] <= max_height), :2]
