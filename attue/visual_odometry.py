"""Estimate independent short RGB-D odometry steps from a recorded follow run."""
import argparse
import csv
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .archive import read_images, registered_depth


def camera_parameters(metadata, shape):
    cal = metadata["rgbd_calibration"]
    intr, dist = cal["color_intrinsics"], cal["color_distortion"]
    if (not cal.get("calibration_valid") or cal.get("orientation_deg") != 0
            or dist.get("model_id") != 4 or not dist.get("model", "").endswith("BROWN_CONRADY_K6")):
        raise ValueError("expected unrotated, calibrated Brown-Conrady K6 color stream")
    if shape != ((intr["height"] + 1) // 2, (intr["width"] + 1) // 2):
        raise ValueError("gray dimensions disagree with source[::2, ::2] color calibration")
    camera = np.array([[intr["fx"] / 2, 0, intr["cx"] / 2],
                       [0, intr["fy"] / 2, intr["cy"] / 2], [0, 0, 1]], np.float64)
    distortion = np.array([dist[k] for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")],
                          np.float64)
    if not np.isfinite(camera).all() or not np.isfinite(distortion).all() or min(camera[0, 0], camera[1, 1]) <= 0:
        raise ValueError("invalid camera calibration")
    return camera, distortion


def target_events(path):
    captures, detections = {}, []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "capture":
                gen = event["camera_timing"].get("capture_generation")
                if gen is not None:
                    captures[event["capture_id"]] = int(gen)
            elif event["event"] == "target":
                target = event["target"]
                boxes = [c.get("bbox") for c in event.get("candidates", [])]
                boxes.append(target.get("bbox"))
                for rejected in event.get("person_filter_rejections", []):
                    boxes.append(rejected.get("bbox"))
                boxes = [b for b in boxes if b is not None and len(b) == 4 and np.isfinite(b).all()]
                detections.append((target["capture_id"], target["captured_at"], boxes))
    groups = defaultdict(list)
    for cap, time, boxes in detections:
        if cap in captures:
            groups[captures[cap]].append((time, boxes))
    result = {}
    for gen, rows in groups.items():
        rows.sort(key=lambda row: row[0])
        result[gen] = ([r[0] for r in rows], [r[1] for r in rows])
    return result


def background(shape, group, timestamp):
    """Union observed people in a short neighborhood of this exposure."""
    times, boxes = group
    lo, hi = bisect_left(times, timestamp - 0.20), bisect_right(times, timestamp + 0.20)
    if lo == hi:
        return None
    mask = np.full(shape, 255, np.uint8)
    h, w = shape
    for candidates in boxes[lo:hi]:
        for x0, y0, x1, y1 in candidates:
            # Pad normalized detector boxes to remove boundary pixels and limbs.
            xa, ya = np.floor([x0 * w - 5, y0 * h - 5]).astype(int)
            xb, yb = np.ceil([x1 * w + 5, y1 * h + 5]).astype(int)
            mask[max(0, ya):min(h, max(0, yb + 1)), max(0, xa):min(w, max(0, xb + 1))] = 0
    return mask


def static_tracks(reference, following, depth, first_mask, next_mask):
    corners = cv2.goodFeaturesToTrack(reference, 480, 0.012, 6, mask=first_mask, blockSize=5)
    empty = np.empty((0, 2), np.float32)
    if corners is None:
        return empty, empty, np.empty(0)
    settings = dict(winSize=(21, 21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01))
    forward, first_ok, _ = cv2.calcOpticalFlowPyrLK(reference, following, corners, None, **settings)
    if forward is None:
        return empty, empty, np.empty(0)
    back, second_ok, _ = cv2.calcOpticalFlowPyrLK(following, reference, forward, None, **settings)
    if back is None:
        return empty, empty, np.empty(0)
    src, dst = corners[:, 0], forward[:, 0]
    good = (first_ok.ravel() != 0) & (second_ok.ravel() != 0)
    good &= (np.linalg.norm(back[:, 0] - src, axis=1) <= 0.8) & np.isfinite(dst).all(axis=1)
    h, w = reference.shape
    good &= (dst[:, 0] >= 0) & (dst[:, 0] <= w-1) & (dst[:, 1] >= 0) & (dst[:, 1] <= h-1)
    indices = np.flatnonzero(good)
    matched, z_values = [], []
    for index in indices:
        x, y = np.rint(dst[index]).astype(int)
        if not next_mask[y, x]:
            continue
        # The recorder keeps full color pixels (0,0),(2,0),...; depth is registered at full size.
        u, v = np.rint(2 * src[index]).astype(int)
        patch = depth[max(0, v-1):v+2, max(0, u-1):u+2]
        valid = patch[(patch >= 250) & (patch <= 6000)]
        if valid.size < 5:
            continue
        z = float(np.median(valid))
        if float(valid.max()) - float(valid.min()) > max(40.0, z * 0.04):
            continue
        matched.append(index)
        z_values.append(z / 1000.0)
    return src[matched], dst[matched], np.asarray(z_values)


def estimate_step(src, dst, z, camera, distortion, shape):
    """Return pose of the second camera in the first camera's optical coordinates."""
    n = len(z)
    result = dict(depth_tracks=n, inliers=0)
    if n < 12:
        return dict(result, status="insufficient_depth_tracks")
    rays = cv2.undistortPoints(np.asarray(src, np.float64).reshape(-1, 1, 2),
                               camera, distortion).reshape(-1, 2)
    xyz = np.column_stack((rays, np.ones(n))) * np.asarray(z).reshape(-1, 1)
    pixels = np.asarray(dst, np.float64)
    ok, rv, tv, idx = cv2.solvePnPRansac(xyz, pixels, camera, distortion,
                                        iterationsCount=160, reprojectionError=1.8,
                                        confidence=0.995, flags=cv2.SOLVEPNP_EPNP)
    if not ok or idx is None:
        return dict(result, status="pnp_failed")
    idx = idx.ravel()
    result.update(inliers=len(idx), inlier_fraction=len(idx) / n)
    if len(idx) < 12 or len(idx) < 0.55 * n:
        return dict(result, status="insufficient_consensus")
    uv = pixels[idx] / np.array([shape[1], shape[0]])
    if np.linalg.eigvalsh(np.cov(uv.T))[0] < 0.0016:
        return dict(result, status="insufficient_image_spread")
    rv, tv = cv2.solvePnPRefineLM(xyz[idx], pixels[idx], camera, distortion, rv, tv)
    rot = cv2.Rodrigues(rv)[0]
    predicted = cv2.projectPoints(xyz[idx], rv, tv, camera, distortion)[0][:, 0]
    residual = np.linalg.norm(predicted - pixels[idx], axis=1)
    if (not np.isfinite(residual).all() or np.median(residual) > 1.0
            or np.any((xyz[idx] @ rot.T + tv.ravel())[:, 2] <= 0)):
        return dict(result, status="invalid_refined_pose")
    reference_from_next = rot.T
    translation = -reference_from_next @ tv.ravel()
    return dict(result, status="estimated",
                R_reference_from_next=reference_from_next.tolist(),
                next_center_in_reference_m=translation.tolist(),
                camera_heading_right_deg=float(np.degrees(np.arctan2(reference_from_next[0, 2],
                                                                    reference_from_next[2, 2]))),
                reprojection_median_gray_px=float(np.median(residual)))


def replay(run):
    run = Path(run)
    folder = run / "vio_recording"
    metadata = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if metadata.get("schema") != "gemini.vio.sidecar.v1" or "source[::2,::2]" not in metadata["image_encoding"]:
        raise ValueError("unknown gray recorder or sampling convention")
    images, _ = read_images(folder)
    with (folder / "gray_index.csv").open(encoding="utf-8", newline="") as stream:
        index = list(csv.DictReader(stream))
    matches = registered_depth(run, images)
    lookup = {(im.gen, im.cap): i for i, im in enumerate(images)}
    masks = target_events(run / "events.jsonl")
    steps = []
    cv2.setRNGSeed(0)
    intr = metadata["rgbd_calibration"]["color_intrinsics"]
    source_shape = (intr["height"], intr["width"])
    with (folder / "gray8.bin").open("rb") as stream:
        for ref in matches["matches"]:
            i = lookup[ref["camera_generation"], ref["capture_id"]]
            image = images[i]
            step = dict(reference_cap=image.cap, generation=image.gen, depth_file=ref["file"],
                        reference_device_us=image.device)
            steps.append(step)
            if i+1 >= len(images):
                step["status"] = "no_next_frame"
                continue
            nxt = images[i+1]
            step.update(next_cap=nxt.cap, next_device_us=nxt.device,
                        dt_ms=(nxt.device-image.device)/1000)
            if (nxt.gen != image.gen or nxt.cap <= image.cap or not 0 < step["dt_ms"] <= 200
                    or not 0 < nxt.host - image.host <= 0.20):
                step["status"] = "image_cadence_break"
                continue
            pair = []
            for row in index[i:i+2]:
                shape = (int(row["height"]), int(row["width"]))
                if (int(row["source_height"]), int(row["source_width"])) != source_shape:
                    raise ValueError("gray index dimensions disagree with active camera profile")
                stream.seek(int(row["offset"]))
                pair.append(np.frombuffer(stream.read(int(row["bytes"])), np.uint8).reshape(shape))
            camera, distortion = camera_parameters(metadata, pair[0].shape)
            depth = cv2.imread(str(run / ref["file"]), cv2.IMREAD_UNCHANGED)
            if depth is None or depth.dtype != np.uint16 or depth.shape != source_shape:
                raise ValueError("invalid registered uint16 millimeter depth image: " + ref["file"])
            group = masks.get(image.gen, ([], []))
            backgrounds = [background(shape, group, t) for t in (image.host, nxt.host)]
            if any(m is None for m in backgrounds):
                step["status"] = "missing_person_observations"
                continue
            src, dst, z = static_tracks(*pair, depth, *backgrounds)
            step.update(estimate_step(src, dst, z, camera, distortion, shape))
    counts = Counter(s["status"] for s in steps)
    return dict(schema="attue.visual_odometry.v1", run=run.name,
                method="Independent registered RGB-D PnP steps, no IMU, no global trajectory",
                coordinates="Reference color optical frame: x right, y down, z forward. "
                            "Heading is the horizontal angle of the next optical axis, positive right.",
                gray_frames=len(images), depth_reference_count=len(steps),
                estimated=counts["estimated"], failed=len(steps)-counts["estimated"],
                status_counts=dict(counts), mask_time_half_window_s=0.20, steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(replay(args.run), ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
