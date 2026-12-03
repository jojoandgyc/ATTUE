"""Offline short-window map registration using measured wheel feedback (SI, positive yaw left)."""
import argparse
import bisect
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Pose:
    segment: int
    x: float
    y: float
    yaw: float


def advance(pose, travel, angle):
    half = angle / 2
    chord = travel if abs(half) < 1e-9 else travel * math.sin(half) / half
    return Pose(pose.segment, pose.x + chord * math.cos(pose.yaw + half),
                pose.y + chord * math.sin(pose.yaw + half), pose.yaw + angle)


class WheelReference:
    """Independent wheel-only baseline. A gap starts a new local frame."""
    def __init__(self, samples, circumference=0.816814, max_gap=0.35):
        if min(circumference, max_gap) <= 0 or not all(map(math.isfinite, (circumference, max_gap))):
            raise ValueError("invalid wheel reference configuration")
        self.stamps, self.poses, self.twists = [], [], []
        prev = None
        segment = -1
        for sample in samples:
            time = sample["timestamp"]
            values = (time, sample.get("left_rpm"), sample.get("right_rpm"),
                      sample.get("wheel_yaw_rate_deg_s"))
            if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in values):
                prev = None
                continue
            if not sample.get("wheel_feedback_accepted") or not sample.get("forward_feedback_accepted"):
                prev = None
                continue
            if self.stamps and time <= self.stamps[-1]:
                raise ValueError("wheel timestamps out of order within this run")
            speed = (values[1] + values[2]) * circumference / 120
            # The archive's wheel yaw field is positive for right turns.
            yaw_rate = -math.radians(values[3])
            if prev is None or time - prev[0] > max_gap:
                segment += 1
                pose = Pose(segment, 0., 0., 0.)
            else:
                dt = time - prev[0]
                travel = dt * (prev[1] + speed) / 2
                angle = dt * (prev[2] + yaw_rate) / 2
                pose = advance(self.poses[-1], travel, angle)
            self.stamps.append(time)
            self.poses.append(pose)
            self.twists.append((speed, yaw_rate))
            prev = (time, speed, yaw_rate)

    def at(self, time):
        j = bisect.bisect_left(self.stamps, time)
        if j < len(self.stamps) and self.stamps[j] == time:
            return self.poses[j]
        if j == 0 or j == len(self.stamps):
            return None
        a, b = self.poses[j - 1:j + 1]
        if a.segment != b.segment:
            return None
        w = (time - self.stamps[j-1]) / (self.stamps[j] - self.stamps[j-1])
        speed, yaw_rate = self.twists[j-1]
        end_speed, end_rate = self.twists[j]
        elapsed = time - self.stamps[j-1]
        return advance(a, elapsed*(speed+w*(end_speed-speed)/2),
                       elapsed*(yaw_rate+w*(end_rate-yaw_rate)/2))


def transform(pose, x, y, inverse=False):
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    if inverse:
        dx, dy = x - pose.x, y - pose.y
        return c*dx + s*dy, -s*dx + c*dy
    return pose.x + c*x - s*y, pose.y + s*x + c*y


def register_window(grids, observations, index, duration, resolution, origin):
    """Resample historical measured cells into the current frame, oldest first.
    Unknown adds no evidence. No evidence survives the time or odometry segment boundary.
    """
    if not all(map(math.isfinite, (duration, resolution, *origin))) or duration < 0 or resolution <= 0:
        raise ValueError("invalid window or resolution")
    current_time, current_pose = observations[index]
    out = np.full_like(grids[index], -1)
    if current_pose is None or duration == 0:
        return grids[index].copy(), 1
    rows, cols = np.indices(out.shape)
    x = origin[0] + (cols + .5)*resolution
    y = origin[1] + (rows + .5)*resolution
    wx, wy = transform(current_pose, x, y)
    start = index
    while start and current_time - observations[start-1][0] <= duration:
        if observations[start-1][1] is None or observations[start-1][1].segment != current_pose.segment:
            break
        start -= 1
    for j in range(start, index):
        old_x, old_y = transform(observations[j][1], wx, wy, inverse=True)
        ix = np.floor((old_x-origin[0])/resolution).astype(int)
        iy = np.floor((old_y-origin[1])/resolution).astype(int)
        inside = (ix >= 0) & (ix < out.shape[1]) & (iy >= 0) & (iy < out.shape[0])
        src = np.full_like(out, -1)
        src[inside] = grids[j][iy[inside], ix[inside]]
        observed = src != -1
        out[observed] = src[observed]
    # Current data has priority. Dynamic returns may persist only within the short window.
    current = grids[index]
    observed = current != -1
    out[observed] = current[observed]
    return out, index - start + 1


def load_motion(run):
    """Read relative wheel odometry and exposure times from an archived run."""
    events = run / "events.jsonl"
    capture_times, feedback = {}, []
    with events.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] == "capture":
                cap = (row.get("camera_generation", 1), row["capture_id"])
                if cap in capture_times:
                    raise ValueError("capture IDs repeat; split acquisition generations before replay")
                capture_times[cap] = row["captured_at"]
            elif row["event"] == "feedback":
                feedback.append(row)
    return capture_times, WheelReference(feedback)


def analyze(run, snapshots, output, window, front, rear, follow_distance, max_expansions):
    from .planner import plan_grid

    capture_times, reference = load_motion(run)
    with np.load(snapshots, allow_pickle=False) as data:
        grids = data["grid"]
        caps = data["capture_id"].astype(int)
        targets = data["target_xy"]
        origin = (float(data["x_min"].item()), float(data["y_min"].item()))
        res = float(data["resolution"].item())
        generations = data["camera_generation"] if "camera_generation" in data else np.ones(len(caps), int)
        if "sampled_at" in data:
            times = data["sampled_at"].astype(float)
        else:
            times = np.array([capture_times.get((int(g), int(cap)), np.nan) for g, cap in zip(generations, caps)])
    if (grids.ndim != 3 or grids.dtype != np.int8 or len(grids) != len(caps)
            or targets.shape != (len(caps), 2) or times.shape != caps.shape or generations.shape != caps.shape
            or not np.isin(grids, [-1, 0, 1]).all()):
        raise ValueError("snapshot dimensions or occupancy codes invalid")
    # Unmatched CAPs may have a valid depth view without an exposure association.
    valid = np.isfinite(times)
    unmatched = int(np.sum(~valid))
    order = np.flatnonzero(valid)[np.argsort(times[valid], kind="stable")]
    times, grids, caps, targets = times[order], grids[order], caps[order], targets[order]
    observations = []
    segment_ids = {}
    for t, generation in zip(times, generations[order]):
        pose = reference.at(t)
        if pose is not None:
            segment = segment_ids.setdefault((int(generation), pose.segment), len(segment_ids))
            pose = Pose(segment, pose.x, pose.y, pose.yaw)
        observations.append((float(t), pose))
    output.mkdir(exist_ok=True, parents=True)
    routes = []
    summary = {"source_run": run.name, "source": "wheel-only odometry; offline registered depth",
               "window_s": window, "wheel_circumference_m": 0.816814, "max_wheel_gap_s": .35,
               "footprint_m": {"front": front, "rear": rear, "width": .62},
               "footprint_source": "measured wheel outer width; front/rear supplied by replay operator, not a chassis survey",
               "unmatched_time": unmatched, "views": len(grids), "multi_view": 0, "target_views": 0,
               "routes_by_status": {}, "body_assumption_routes": {}, "target_views_with": {},
               "actuation": False}
    with (output/"views.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("capture_id", "exposure_s", "odom_segment", "axle_x_m", "axle_y_m", "yaw_rad",
                         "views_used", "current_known_cells", "registered_known_cells", "route_state"))
        for i, (t, pose) in enumerate(observations):
            merged, count = register_window(grids, observations, i, window, res, origin)
            summary["multi_view"] += int(count > 1)
            state = "no_target"
            if np.isfinite(targets[i]).all():
                summary["target_views"] += 1
                options = dict(start=(0., 0., 0.), target_xy=tuple(targets[i]),
                               follow_distance=follow_distance, front=front, rear=rear, width=.62,
                               max_expansions=max_expansions)
                route = plan_grid(merged, origin, res, **options)
                state = route["status"]
                start = route["start_assessment"]
                for key in ("outside_map", "map_edge_contact", "occupied", "unknown_inside",
                            "unknown_boundary", "target_overlap"):
                    if start[key]:
                        summary["target_views_with"][key] = summary["target_views_with"].get(key, 0) + 1
                # Counterfactual: assume the initial rectangular footprint represents solid body.
                # If even its start check fails, a second search can only return start_blocked.
                alternative = "start_blocked"
                if start["known_current_body_clear"]:
                    alternative = plan_grid(merged, origin, res, known_current_body=True, **options)["status"]
                counts = summary["body_assumption_routes"]
                counts[alternative] = counts.get(alternative, 0) + 1
                # All poses in this record are hypothetical, in the current axle frame.
                routes.append(dict(cap=int(caps[i]), target_m=targets[i].tolist(),
                                   body_assumption_status=alternative, **route))
            summary["routes_by_status"][state] = summary["routes_by_status"].get(state, 0) + 1
            writer.writerow((int(caps[i]), t, *(("",)*4 if pose is None else
                             (pose.segment, pose.x, pose.y, pose.yaw)), count,
                             np.count_nonzero(grids[i] != -1), np.count_nonzero(merged != -1), state))
    (output/"routes.json").write_text(json.dumps(routes, allow_nan=False), encoding="utf-8")
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=float, default=1.)
    parser.add_argument("--front", type=float, required=True, help="drive axle to front, metres")
    parser.add_argument("--rear", type=float, required=True, help="drive axle to rear, metres")
    parser.add_argument("--follow-distance", type=float, default=1.4)
    parser.add_argument("--max-expansions", type=int, default=2000)
    args = parser.parse_args()
    if args.window < 0 or not math.isfinite(args.window):
        parser.error("window must be finite and nonnegative")
    print(json.dumps(analyze(args.run, args.snapshots, args.output, args.window, args.front,
                             args.rear, args.follow_distance, args.max_expansions), indent=2))


if __name__ == "__main__":
    main()

