"""Replay archived Gemini 335 imagery, target observations, depth maps and wheel feedback."""
import argparse
import json
import tempfile
from pathlib import Path

from . import angular_check, archive, perception, replay, track_replay, visual_odometry


def run_offline(run, output, front, rear, identity, follow_distance, preview_caps):
    from .planner import Footprint

    run, output = run.resolve(strict=True), output.resolve()
    Footprint(front, rear, .62)
    if output == run or run in output.parents or output in run.parents:
        raise ValueError("source recording and replay output must be separate directories")
    if output.exists():
        raise FileExistsError(f"choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".attue-", dir=output.parent) as stage:
        product = Path(stage)/"replay"
        product.mkdir()
        data = archive.audit(run)
        visual = visual_odometry.replay(run)
        angular = angular_check.compare(run, visual)
        for name, value in (("archive", data), ("visual_odometry", visual), ("angular_check", angular)):
            (product/(name+".json")).write_text(json.dumps(value, indent=2, allow_nan=False),
                                                encoding="utf-8")
        sensed = perception.generate(run, product/"perception", preview_caps)
        tracked = track_replay.replay(run, product/"perception/frames.csv", product/"target", identity)
        navigation = replay.analyze(run, product/"perception/snapshots.npz", product/"local", 1.,
                                    front, rear, follow_distance, 2000)
        summary = dict(source_run=run.name, camera=data["device"], gray_frames=data["gray_frames"],
                       depth_maps=sensed["snapshot_count"], same_capture_targets=sensed["same_capture_depth_target"],
                       visual_steps=visual["estimated"], gyro_comparisons=angular["compared_steps"],
                       track_frames=tracked["frame_counts"], routes=navigation["routes_by_status"],
                       mode="archived observations only; no actuation")
        (product/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        product.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new replay directory")
    parser.add_argument("--front", required=True, type=float, help="drive axle to front, metres")
    parser.add_argument("--rear", required=True, type=float, help="drive axle to rear, metres")
    parser.add_argument("--identity", required=True, nargs=3, metavar=("SESSION", "BINDING", "TRACK"))
    parser.add_argument("--follow-distance", type=float, default=1.4, help="drive axle to target, metres")
    parser.add_argument("--preview-caps", nargs="+", type=int)
    args = parser.parse_args()
    try:
        result = run_offline(args.run, args.output, args.front, args.rear, args.identity,
                             args.follow_distance, args.preview_caps)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.exit(2, f"replay failed: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
