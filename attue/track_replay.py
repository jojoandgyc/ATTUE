"""Project one explicitly bound archived track into segmented wheel odometry."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from .replay import load_motion
from .target_track import Observation, TargetTrack


def read_observation(row):
    if row["target_status"] in ("ambiguous_identity", "overlapping_person_on_torso"):
        return Observation(None, None)
    keys = ("target_session_id", "target_binding", "target_track_id")
    identity = tuple(row[k] for k in keys)
    if not all(identity):
        return None
    position = None
    if row["target_status"] == "valid":
        position = (float(row["target_x_m"]), float(row["target_y_m"]))
    return Observation(json.dumps(identity), position)


def replay(run, frames, output, selected):
    _, wheels = load_motion(run)
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    previous_generation = None
    with frames.open(encoding="utf-8", newline="") as source, (output/"target.csv").open(
            "w", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(("capture_id", "exposure_s", "camera_generation", "odom_segment",
                         "status", "reason", "target_odom_x_m", "target_odom_y_m", "velocity_x_m_s",
                         "velocity_y_m_s", "last_measured_s"))
        for row in csv.DictReader(source):
            generation = int(row["camera_generation"])
            if generation != previous_generation:
                track = TargetTrack(json.dumps(selected))
                previous_generation = generation
            t = float(row["sampled_at"])
            observation = read_observation(row)
            measurements = None if observation is None else [observation]
            state = track.update(t, wheels.at(t), measurements)
            counts[state.status] += 1
            writer.writerow((row["capture_id"], t, generation, state.segment, state.status,
                             state.reason, *(state.position or (None, None)),
                             *(state.velocity or (None, None)), state.last_observed_s))
    report = dict(source=run.name, selected_session_binding_track=selected,
                  model="archived identity association; torso surface; wheel odometry at exposure",
                  prediction_s=.35, frame_counts=dict(counts))
    (output/"summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identity", nargs=3, required=True, metavar=("SESSION", "BINDING", "TRACK"))
    args = parser.parse_args()
    print(json.dumps(replay(args.run, args.frames, args.output, args.identity), indent=2))


if __name__ == "__main__":
    main()
