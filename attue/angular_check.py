"""Compare independent short RGB-D rotations with raw gyroscope integration on the device clock."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .archive import generation, percentiles


def proper_rotation(value):
    rotation = np.asarray(value, np.float64).reshape(3, 3)
    if (not np.isfinite(rotation).all() or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or abs(np.linalg.det(rotation) - 1) > 1e-4):
        raise ValueError("expected a finite proper rotation")
    return rotation


def gyro_to_color(metadata):
    extr = metadata["imu_to_color"]
    gyro = extr["sensors"]["gyro"]
    device_serial = metadata["rgbd_calibration"]["device"]["serial"]
    if (not extr.get("valid") or not gyro.get("valid") or extr.get("serial") != device_serial
            or extr.get("direction") != "source_IMU_profile_to_target_active_COLOR_profile"
            or extr.get("rotation_order") != "row_major_3x3" or metadata["imu_units"]["gyro"] != "rad/s"):
        raise ValueError("missing or mismatched IMU-to-color calibration or gyro units")
    return proper_rotation(gyro["rotation"])


def gyro_epochs(rows, gap):
    """Split in recording order before any interpolation across resets, gaps or provider changes."""
    epochs = defaultdict(list)
    key, times, rates = None, [], []
    for row in rows:
        if row["kind"] != "gyro":
            continue
        clock = int(row["device_us"])
        omega = [float(row[k]) for k in ("x", "y", "z")]
        new = (generation(row["camera_generation"]), generation(row["provider_generation"]))
        if clock <= 0 or not np.isfinite(omega).all():
            raise ValueError("invalid device timestamp or gyro sample")
        if times and (key != new or not 0 < clock - times[-1] <= gap):
            epochs[key[0]].append((key[1], np.asarray(times), np.asarray(rates)))
            times, rates = [], []
        key = new
        times.append(clock)
        rates.append(omega)
    if times:
        epochs[key[0]].append((key[1], np.asarray(times), np.asarray(rates)))
    return epochs


def integrate(times, rates, start, end, color_from_gyro):
    """Interpolate boundary rates, then integrate body-frame rates by right multiplication."""
    if not times[0] <= start < end <= times[-1]:
        raise ValueError("interval not bracketed by this gyro epoch")
    interior = slice(np.searchsorted(times, start, "right"), np.searchsorted(times, end, "left"))
    knots = np.r_[start, times[interior], end]
    edge_rates = np.stack([np.interp([start, end], times, rates[:, k]) for k in range(3)], axis=1)
    omega = np.vstack((edge_rates[0], rates[interior], edge_rates[1])) @ color_from_gyro.T
    rotation = np.eye(3)
    for dt_us, midpoint in zip(np.diff(knots), (omega[:-1] + omega[1:]) * 0.5):
        rotation = rotation @ cv2.Rodrigues(midpoint * (float(dt_us) * 1e-6))[0]
    return rotation, len(knots)-1


def heading_deg(rotation):
    return float(np.degrees(np.arctan2(rotation[0, 2], rotation[2, 2])))


def compare(run, visual):
    folder = run / "vio_recording"
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if visual.get("schema") != "attue.visual_odometry.v1" or visual["run"] != run.name:
        raise ValueError("visual odometry result belongs to a different run or schema")
    color_from_gyro = gyro_to_color(meta)
    hz = float(meta["nominal_hz"])
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("invalid nominal gyro rate")
    gap = 1.75e6 / hz
    with (folder / "imu.csv").open(encoding="utf-8", newline="") as f:
        epochs = gyro_epochs(csv.DictReader(f), gap)
    with (folder / "gray_index.csv").open(encoding="utf-8", newline="") as f:
        frame_clock = {(generation(r["camera_generation"]), int(r["capture_frame_id"])): int(r["color_device_us"])
                       for r in csv.DictReader(f)}

    rows = []
    for step in visual["steps"]:
        if step["status"] != "estimated":
            continue
        gen, start, end = step["generation"], step["reference_device_us"], step["next_device_us"]
        ref, nxt = step["reference_cap"], step["next_cap"]
        row = dict(reference_cap=ref, next_cap=nxt, generation=gen, start_device_us=start, end_device_us=end)
        rows.append(row)
        if frame_clock.get((gen, ref)) != start or frame_clock.get((gen, nxt)) != end or end <= start:
            raise ValueError("visual CAP timestamps disagree with the original gray index")
        if gen != meta["camera_generation"]:
            row["status"] = "no_epoch_calibration"
            continue
        matches = [(provider, t, w) for provider, t, w in epochs[gen] if t[0] <= start < end <= t[-1]]
        if len(matches) != 1:
            row["status"] = "gyro_gap_or_out_of_range" if not matches else "ambiguous_gyro_epoch"
            continue
        provider, t, w = matches[0]
        gyro, intervals = integrate(t, w, start, end, color_from_gyro)
        vision = proper_rotation(step["R_reference_from_next"])
        visual_yaw, gyro_yaw = heading_deg(vision), heading_deg(gyro)
        residual = (gyro_yaw - visual_yaw + 180) % 360 - 180
        rotation_error = np.arccos(np.clip((np.trace(vision.T @ gyro) - 1) / 2, -1, 1))
        row.update(status="compared", provider_generation=provider, integration_intervals=intervals,
                   visual_heading_deg=visual_yaw, gyro_heading_deg=gyro_yaw,
                   gyro_minus_visual_heading_deg=residual,
                   relative_rotation_distance_deg=float(np.degrees(rotation_error)))

    good = [r for r in rows if r["status"] == "compared"]
    moving = [r for r in good if abs(r["visual_heading_deg"]) >= 0.5]
    deltas = [r["gyro_minus_visual_heading_deg"] for r in good]
    return dict(schema="attue.angular_check.v1", run=run.name,
                convention="Both rotations express the next color camera in the reference optical frame "
                           "(right, down, forward). Horizontal heading atan2(R[0,2],R[2,2]) is positive right.",
                method="Device time bracketing, linear endpoint interpolation, raw gyro in rad/s mapped "
                       "to the camera with factory R_color_from_gyro; midpoint SO(3), no fitted bias or time shift.",
                interpretation="Relative angle agreement only; translation and external ground truth unavailable.",
                saved_gray_frames=visual["gray_frames"], depth_reference_frames=visual["depth_reference_count"],
                vision_estimates=len(rows), compared_steps=len(good), max_gyro_gap_us=gap,
                status_counts=dict(Counter(r["status"] for r in rows)),
                signed_heading_residual_median_deg=float(np.median(deltas)) if deltas else None,
                absolute_heading_residual_deg=percentiles([abs(x) for x in deltas]),
                relative_rotation_distance_deg=percentiles([r["relative_rotation_distance_deg"] for r in good]),
                moving_definition="absolute visual horizontal heading >= 0.5 deg",
                moving_steps=len(moving),
                moving_same_heading_sign=sum(r["visual_heading_deg"] * r["gyro_heading_deg"] > 0 for r in moving),
                steps=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--visual", required=True, type=Path, help="JSON from attue.visual_odometry")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.run, json.loads(args.visual.read_text(encoding="utf-8")))
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
