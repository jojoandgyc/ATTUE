"""Compare an OpenVINS trajectory to same-window wheel feedback and stationary accelerometer samples."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(run, dataset, trajectory, engine_log=None):
    meta = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
    clock = np.array([int(r["#timestamp [ns]"]) for r in read_csv(dataset / "mav0/cam0/data.csv")])
    caps = meta["image_caps"]
    if meta["run"] != run.name or len(caps) != len(clock):
        raise ValueError("dataset and original run mismatch")
    captures, feedback, wheel_m = {}, [], None
    with (run / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            e = json.loads(line)
            if e["event"] == "startup":
                wheel_m = float(e["controller"]["wheel_circumference_m"])
            if e["event"] == "capture":
                captures[e["capture_id"]] = e["captured_at"]
            transactions = e.get("transactions", [])
            if (e["event"] == "feedback" and len(transactions) == 2 and
                    all(s.get("stage") == "complete" and s.get("rx_uncertain") is False and s.get("rx_length", 0) > 0
                        and s.get("rx_length") == s.get("expected_rx_length") for s in transactions)):
                feedback.append([e["timestamp"], e["left_rpm"], e["right_rpm"]])
    if wheel_m is None or not feedback:
        raise ValueError("missing measured wheel geometry or feedback")
    wheel = np.asarray(feedback)
    if np.any(np.diff(wheel[:, 0]) <= 0):
        raise ValueError("nonmonotonic wheel telemetry")
    host = np.array([captures[c] for c in caps])
    times = [int(r["#timestamp [ns]"]) for r in read_csv(dataset / "mav0/imu0/data.csv")]
    imu = np.asarray([[float(r[k]) for k in ("a_RS_S_x [m s^-2]", "a_RS_S_y [m s^-2]", "a_RS_S_z [m s^-2]")]
                      for r in read_csv(dataset / "mav0/imu0/data.csv")])
    # IMU and image use the device clock; map to captured_at only to compare with host wheel telemetry.
    mapped = np.interp(times, clock, host)
    hi = np.clip(np.searchsorted(wheel[:, 0], mapped), 1, len(wheel)-1)
    lo = hi - 1
    stopped = ((np.asarray(times) >= clock[0]) & (np.asarray(times) <= clock[-1])
               & (mapped >= wheel[lo, 0]) & (mapped <= wheel[hi, 0])
               & (wheel[hi, 0]-wheel[lo, 0] <= .30) & (wheel[lo, 1:] == 0).all(axis=1)
               & (wheel[hi, 1:] == 0).all(axis=1))
    stationary = imu[stopped]
    rows = read_csv(trajectory)
    out = dict(dataset_first_cap=caps[0], dataset_last_cap=caps[-1], input_images=len(clock),
               input_imu_rows=len(times), filter_output_poses=len(rows),
               gyro_and_accel_frame="factory gyro axes, accelerometer rotated to gyro axes by exporter",
               wheel_circumference_m=wheel_m,
               stationary_definition="Two enclosing measured zero/zero wheel samples, each with two complete replies, gap <=0.30 s",
               stopped_accel_samples=len(stationary))
    if engine_log:
        raw = re.sub(r"\x1b\[[;\d]*m", "", engine_log.read_text(encoding="utf-8", errors="replace"))
        # Save the evidence for the initializer separately from the first emitted up-to-date filter state.
        lines = raw.splitlines()
        out["initializer_evidence"] = [s for s in lines if s.startswith(("[init-d]: gravity in I0", "[init-d]: velocity in I0",
                                                                        "[init]: successful initialization", "[init]: velocity =",
                                                                        "[init]: bias accel", "[init]: bias gyro"))]
    if len(stationary):
        norms = np.linalg.norm(stationary, axis=1)
        a = np.median(stationary, axis=0)
        color = np.asarray(meta["T_cam0_from_imu0_factory"])[:3, :3] @ a
        out.update(stopped_specific_force_xyz_m_s2=a.tolist(),
                   stopped_specific_force_color_xyz_m_s2=color.tolist(),
                   stopped_specific_force_norm_m_s2_p05_p50_p95=np.percentile(norms, [5, 50, 95]).tolist(),
                   first_2s_stopped_samples=int(np.sum(stopped & (mapped <= host[0]+2))))
    if not rows:
        return out
    t = np.asarray([int(r["color_device_ns"]) for r in rows])
    indices = np.searchsorted(clock, t)
    if any(indices >= len(clock)) or np.any(clock[indices] != t) or np.any(np.diff(t) <= 0):
        raise ValueError("unmapped or unordered state timestamps")
    p = np.array([[float(r[k]) for k in ("px_m", "py_m", "pz_m")] for r in rows])
    lo, hi = host[indices[0]], host[indices[-1]]
    in_window = wheel[(wheel[:, 0] >= lo) & (wheel[:, 0] <= hi)]
    # No wheel extrapolation beyond first/last complete wheel feedback inside the state window.
    if len(in_window) >= 2:
        speeds = np.abs(in_window[:, 1:].mean(axis=1)) * wheel_m / 60.
        out.update(wheel_feedback_count=len(in_window), wheel_coverage_s=in_window[-1, 0]-in_window[0, 0],
                   wheel_max_gap_s=float(np.diff(in_window[:, 0]).max()),
                   wheel_axle_center_path_m=float(np.trapz(speeds, in_window[:, 0])))
    out.update(first_pose_cap=caps[indices[0]], last_pose_cap=caps[indices[-1]], state_duration_s=(t[-1]-t[0])*1e-9,
               vio_path_m=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
               vio_net_m=float(np.linalg.norm(p[-1]-p[0])), vio_z_change_m=float(p[-1, 2]-p[0, 2]),
               frames_with_msckf_features=sum(int(r["features_msckf"])>0 for r in rows),
               frames_with_slam_features=sum(int(r["features_slam"])>0 for r in rows))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "dataset", "trajectory", "new_report"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--engine-log", type=Path)
    args = parser.parse_args()
    report = summarize(args.run, args.dataset, args.trajectory, args.engine_log)
    with args.new_report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
