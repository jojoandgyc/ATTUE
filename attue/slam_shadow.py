"""Run recorded local navigation alongside a separate, retrospective SLAM worker."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def run(run_dir, products, trajectory, caps, output, identity, baseline):
    if not run_dir.is_dir() or not products.is_dir() or not trajectory.is_dir():
        raise ValueError("expected archive, perception products, and one continuous VIO segment")
    if caps[0] > caps[1]:
        raise ValueError("first CAP must precede last CAP")
    output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-B", "-m", "attue.navigation_shadow",
               str(run_dir), str(products), str(trajectory), "--caps", *map(str, caps),
               "--identity", *identity]
    def navigate(label):
        result_file = output / (label + ".json")
        with (output / (label + ".log")).open("w", encoding="utf-8") as log:
            subprocess.run([*command, "--output", str(result_file)], stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        result = json.loads(result_file.read_text(encoding="utf-8"))
        return {key: result[key] for key in ("saved_depth_count", "matched_depth_pose_count",
                "eligible_shadow_prefixes", "actual_revalidations", "reasons", "latency_ms")}

    results = {}
    if baseline:
        results["navigation_alone"] = navigate("alone")
    graph_dir = output / "global"
    with (output / "graph.log").open("w", encoding="utf-8") as log:
        graph = subprocess.Popen([sys.executable, "-B", "-m", "experimental.slam.graph",
                                  str(run_dir), str(trajectory), "--output", str(graph_dir)],
                                 stdout=log, stderr=subprocess.STDOUT)
        try:
            results["navigation_with_backend"] = navigate("local")
            if graph.wait() != 0:
                raise RuntimeError(f"global graph failed; see {output / 'graph.log'}")
        finally:
            if graph.poll() is None:
                graph.terminate()
                graph.wait()
    results["global_graph"] = json.loads((graph_dir / "report.json").read_text(encoding="utf-8"))["summary"]
    results["scope"] = ("Both workers replay files. Navigation uses the causal evidence map and a saved VIO "
                        "trajectory. The global worker processes the whole initialized segment; optimized "
                        "poses are retrospective and are never injected into earlier local decisions. "
                        "Concurrent replay measures shared workload, not live sensor-to-actuator time.")
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "products", "trajectory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--caps", nargs=2, type=int, required=True)
    parser.add_argument("--identity", nargs=3, default=["1", "1", "1"])
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--baseline", action="store_true", help="also measure local navigation running alone")
    args = parser.parse_args()
    run(args.archive, args.products, args.trajectory, args.caps, args.output, args.identity, args.baseline)
