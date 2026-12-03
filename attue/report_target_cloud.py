"""Recover measured surfaces of the selected person for the offline run viewer.

The live scene cloud intentionally masks person boxes. Use the registered depth
of the same exposure and the actual tracker binding to reconstruct this separate
layer. Each set of points belongs to one exposure and to one local map segment.
"""
import math
from pathlib import Path

import cv2
import numpy as np

from . import perception
from .live_pointcloud import _rays


_SAMPLE_STRIDE = 6
_TARGET_VOXEL_M = .04


def _surface(depth, geom, mount, event, reference):
    target = event["target"]
    measurement = perception.target_observation(depth, geom, mount, event, reference)
    if measurement["target_status"] != "valid" or measurement["range_reference_m"] is None:
        return None
    torso_z = measurement["target_optical_xyz"][2]
    seed_u, seed_v = measurement["torso_registered_pixel_uv"]
    x0, y0, x1, y1 = target["bbox"]
    w, h = x1-x0, y1-y0
    rays, raw_uv = _rays(geom, _SAMPLE_STRIDE)
    u, v = raw_uv[..., 0], raw_uv[..., 1]
    start = _SAMPLE_STRIDE//2
    z = depth[start::_SAMPLE_STRIDE, start::_SAMPLE_STRIDE].astype(np.float32)*.001

    # In the same optical plane as the measured torso. Also inspect a little
    # outside each flank so a broad wall continuous with the seed is detectable.
    depth_band = min(.26, max(.15, .08*torso_z))
    valid = ((np.abs(z-torso_z) <= depth_band) & (z >= .15) & (z <= 8.) &
             (u >= x0-.14*w) & (u <= x1+.14*w) & (v >= y0+.02*h) & (v <= y1-.04*h))
    for person in event["candidates"]:
        if (not isinstance(person, dict) or person.get("track_id") == target["track_id"]
                or not perception._valid_box(person.get("bbox"))):
            continue
        l, t, r, b = person["bbox"]
        valid &= ~((u >= l) & (u <= r) & (v >= t) & (v <= b))
    # Pick the spatially connected depth layer containing the known torso
    # support. Never substitute the largest component elsewhere in the box.
    n, labels = cv2.connectedComponents(valid.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    rr, cc = np.nonzero(valid & (u >= x0+.30*w) & (u <= x0+.70*w) &
                        (v >= y0+.18*h) & (v <= y0+.68*h))
    if not len(rr):
        return None
    distances = (cc*_SAMPLE_STRIDE+start-seed_u)**2 + (rr*_SAMPLE_STRIDE+start-seed_v)**2
    nearest = int(distances.argmin())
    if distances[nearest] > (2*_SAMPLE_STRIDE)**2:
        return None
    surface = labels == labels[rr[nearest], cc[nearest]]
    torso_height = (v >= y0+.25*h) & (v <= y0+.60*h)
    for lo, hi in ((x0-.14*w, x0-.03*w), (x1+.03*w, x1+.14*w)):
        flank = (u >= lo) & (u <= hi) & torso_height
        if flank.sum() >= 6 and np.count_nonzero(surface & flank) > .50*flank.sum():
            return None
    surface &= (u >= x0+.025*w) & (u <= x1-.025*w)
    if np.count_nonzero(surface) < 8:
        return None
    # Every vertex is a measured pixel endpoint. Keep one such endpoint per
    # small voxel, so a person close to the camera does not dominate the export.
    base = perception.to_base(rays[surface]*z[surface,None], mount)
    base = base[base[:, 2] > .06]
    if len(base) < 8:
        return None
    _, indices = np.unique(np.floor(base/_TARGET_VOXEL_M).astype(np.int32), axis=0, return_index=True)
    return base[indices]


def extract_target_clouds(run, parts, mount):
    """Set part['targets'][depth_exposure_s] to float32 segment-local XYZ."""
    run = Path(run)
    for part in parts:
        part["targets"] = {}
    if not mount or not any(part["scenes"] for part in parts) or not (run/"events.jsonl").is_file():
        return
    try:
        events = perception.archive_events(run)
    except (OSError, ValueError, KeyError, TypeError):
        # Missing provenance cannot relabel a valid environment cloud.
        return
    for part in parts:
        for row, pose in part["scenes"]:
            stamp = row["depth_exposure_s"]
            key = row["camera_generation"], row["color_exposure_s"]
            cap = row["cap"]
            event = events["targets"].get(key)
            if (events["captures"].get(key) != cap or not event or
                    not isinstance(event.get("candidates"), list) or
                    event["target"].get("detected") is not True or
                    abs(key[1]-stamp) > .04):
                continue
            depth_path = run/"scenes"/f"{int(key[0])}-{int(cap)}-depth-mm.png"
            if not depth_path.is_file():
                continue
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
                continue
            try:
                geom = perception.camera_geometry(row["binding"], depth.shape)
                base = _surface(depth, geom, mount, event, events["ranges"].get(key))
            except (ValueError, KeyError, TypeError, IndexError, cv2.error):
                continue
            if base is not None:
                c, s = math.cos(pose[2]), math.sin(pose[2])
                base[:, :2] = base[:, :2] @ np.array([[c, s], [-s, c]]) + pose[:2]
                part["targets"][stamp] = np.asarray(base, dtype="<f4")
