"""Geometrically verify an older map against a new local odometry segment."""
from dataclasses import dataclass
import math

import numpy as np

from experimental.slam.graph import candidates, geometry, pose_delta


@dataclass(frozen=True)
class SubmapLink:
    status: str
    map_from_new_odom: tuple | None = None
    reference_caps: tuple = ()
    query_caps: tuple = ()


def link_submap(atlas, queries, camera_matrix, *, max_queries=3):
    """Estimate a planar map transform from independent RGB-D keyframe pairs.

    The atlas poses are in one already-verified map frame. Query poses are in
    one new local odometry frame. All RGB-D features use the same calibrated
    camera. Run this beside the existing background graph optimization.
    """
    if not isinstance(max_queries, int) or max_queries < 2:
        raise ValueError("relocalization requires at least two query slots")
    if len({f.cap for f in atlas}) < 2 or len({f.cap for f in queries}) < 2:
        return SubmapLink("insufficient_keyframes")
    votes = []
    for query in queries[-max_queries:]:
        indices = [i for i, frame in enumerate(atlas) if frame.device_us < query.device_us]
        for i in candidates(atlas, query, indices):
            ref = atlas[i]
            verified = geometry(ref, query, camera_matrix)
            if verified is None:
                continue
            relative, metrics = verified
            transform = ref.pose @ relative @ np.linalg.inv(query.pose)
            if not np.isfinite(transform).all():
                continue
            # Camera extrinsics cancel here: this transform maps the new axle
            # odometry frame to the reference map. There is no 3-D route in ATTUE.
            tilt = math.acos(float(np.clip(transform[2, 2], -1., 1.)))
            if tilt > math.radians(3.) or abs(transform[2, 3]) > .15:
                continue
            votes.append((ref.cap, query.cap, transform, metrics))

    groups = []
    for i, (_, _, representative, _) in enumerate(votes):
        support = []
        for j, (_, _, transform, _) in enumerate(votes):
            distance, angle = pose_delta(representative, transform)
            if distance <= .15 and angle <= 5.:
                support.append(j)
        references = tuple(sorted({votes[j][0] for j in support}))
        queries = tuple(sorted({votes[j][1] for j in support}))
        if len(references) >= 2 and len(queries) >= 2:
            inliers = sum(votes[j][3]["inliers"] for j in support)
            groups.append((len(support), inliers, i, frozenset(support), references, queries))
    if not groups:
        return SubmapLink("no_independent_alignment")
    groups.sort(key=lambda g: g[:3], reverse=True)
    votes_count, _, index, support, references, query_caps = groups[0]
    if any(g[0] >= votes_count - 1 and not g[3].intersection(support) for g in groups[1:]):
        return SubmapLink("ambiguous_alignment")

    # Emit a rigid planar matrix. Do not rewrite any odometry estimate or
    # blend discrete corrections into the local wheel loop.
    t = votes[index][2]
    yaw = math.atan2(t[1, 0], t[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    planar = ((c,-s,0.,float(t[0,3])), (s,c,0.,float(t[1,3])),
              (0.,0.,1.,0.), (0.,0.,0.,1.))
    return SubmapLink("localized", planar, references, query_caps)
