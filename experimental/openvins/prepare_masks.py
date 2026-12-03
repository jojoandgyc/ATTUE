"""Prepare offline exclusion masks on the exact cropped, rectified EuRoC image plane."""
import argparse
import json
import os
from bisect import bisect_left, bisect_right
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from attue.archive import read_images
from attue.visual_odometry import target_events, background


def published_observations(path, generation):
    """Keep both source exposure and the actual recorded target publication clock."""
    captures, observations = {}, []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "capture":
                captures[event["capture_id"]] = event["camera_timing"].get("capture_generation")
            elif event["event"] == "target":
                target = event["target"]
                people = event.get("candidates", []) + event.get("person_filter_rejections", []) + [target]
                boxes = [p["bbox"] for p in people if p.get("bbox") is not None and len(p["bbox"]) == 4
                         and np.isfinite(p["bbox"]).all()]
                observations.append((target["capture_id"], target["captured_at"], event.get("target_published_at"), boxes))
    same = [o for o in observations if captures.get(o[0]) == generation]
    rows = sorted([(float(t), float(pub), boxes) for _, t, pub, boxes in same
                   if pub is not None and np.isfinite(t) and np.isfinite(pub) and pub >= t], key=lambda r: r[0])
    return [row[0] for row in rows], rows, len(same) - len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "dataset", "new_directory"):
        p.add_argument(arg, type=Path)
    p.add_argument("--past-only", action="store_true", help="only detections already published by this exposure")
    args = p.parse_args()
    meta = json.loads((args.dataset / "metadata.json").read_text(encoding="utf-8"))
    recording = args.run / "vio_recording"
    manifest = json.loads((recording / "manifest.json").read_text(encoding="utf-8"))
    if args.run.name != meta["run"] or args.new_directory.exists():
        raise ValueError("run mismatch or mask directory already exists")
    images, _ = read_images(recording)
    generation = meta["camera_generation"]
    by_cap = {im.cap: im for im in images if im.gen == generation}
    events = args.run / "events.jsonl"
    if args.past_only:
        source_times, observations, unusable = published_observations(events, generation)
    else:
        targets = target_events(events).get(generation, ([], []))
    intr = manifest["rgbd_calibration"]["color_intrinsics"]
    shape = ((intr["height"] + 1) // 2, (intr["width"] + 1) // 2)
    size = tuple(meta["size"])
    lookup_x, lookup_y = cv2.initUndistortRectifyMap(
        np.array(meta["source_K"]), np.array(meta["source_distortion_cv"]), np.eye(3),
        np.array(meta["K_rectified"]), size, cv2.CV_32FC1)
    missing, area, freshest_ages_ms = [], [], []
    with TemporaryDirectory(dir=args.new_directory.parent) as tmp:
        stage = Path(tmp) / "masks"
        stage.mkdir()
        for cap in meta["image_caps"]:
            im = by_cap[cap]
            # The mask used for OpenVINS has white excluded pixels. cv optical-flow masks use the opposite polarity.
            if args.past_only:
                i = bisect_left(source_times, im.host - 0.2)
                j = bisect_right(source_times, im.host)
                ready = [row for row in observations[i:j] if row[1] <= im.host]
                group = ([r[0] for r in ready], [r[2] for r in ready])
                bg = background(shape, group, im.host)
                if ready:
                    freshest_ages_ms.append(1000 * (im.host - ready[-1][0]))
            else:
                bg = background(shape, targets, im.host)
            if bg is None:
                missing.append(cap)
                mask = np.zeros(size[::-1], np.uint8)
            else:
                mask = cv2.remap(255-bg, lookup_x, lookup_y, cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=255)
                mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
            area.append(float(np.mean(mask > 127)))
            if not cv2.imwrite(str(stage / (str(im.device * 1000) + ".png")), mask):
                raise OSError("failed to save rectified mask")
        stats = dict(images=len(area), missing_observation_caps=missing,
                     frames_with_exclusions=int(np.sum(np.asarray(area)>0)),
                     masked_fraction_p50_p95=np.percentile(area, [50, 95]).tolist(),
                     policy="Recorded candidate, selected and rejected-person boxes within +/-0.20s; "
                            "5 raw gray pixels pad and 1 rectified pixel dilation. Missing observations use baseline zero mask. "
                            "Uses future observations for this retrospective A/B only.")
        if args.past_only:
            stats.update(policy="Only past detections whose recorded target_published_at <= color_capture_monotonic "
                                "of this frame and whose source exposure is <=200ms old. Same rectification and padding. "
                                "No eligible published observation gives the baseline zero mask.",
                         observations_excluded_invalid_publication_timestamp=unusable,
                         most_recent_source_age_ms_p50_p95=(np.percentile(freshest_ages_ms,[50,95]).tolist()
                                                            if freshest_ages_ms else []))
        (stage / "mask_report.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
        os.rename(stage, args.new_directory)


if __name__ == "__main__":
    main()
