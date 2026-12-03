#!/usr/bin/env python3
"""Run the CPU-only production VIO/navigation stall reproduction and save evidence."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from test_vio_independent_delivery import (audit_navigation_stall, audit_bounded_inbox_and_resets,
                                         reset_checks, source_hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="candidate")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--delivery-only", action="store_true",
                        help="collect only the navigation stall, including on the unfixed baseline")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite existing evidence: " + str(args.output))
    initial_hashes = source_hashes()
    try:
        report = audit_navigation_stall()
        if not args.delivery_only:
            report["reset_audit"] = audit_bounded_inbox_and_resets()
            report["reset_checks"] = reset_checks(report["reset_audit"])
        report["checks"] = dict(
            independent=report["independent"],
            real_source_cadence=report["max_source_gap_s"] < .20,
            known_masks=report["known_mask_inputs"],
            exact_navigation_pairing=not report["pairing_failures"],
            exact_publication_pairing=not report["publication_pair_failures"],
            bounded_current_epoch_history=not report["publication_history_failures"],
            navigation_received_consistent_history=not report["navigation_history_failures"],
            latest_navigation_consumed=(report["navigation_consumed"]["generation"],
                                       report["navigation_consumed"]["cap"]) == (1, 10),
            graph_disabled=report["graph_disabled"],
            no_graph_calls=not report["graph_calls"],
            no_navigation_error=report["navigation_error"] is None,
            no_worker_error=report["worker_error"] is None,
            source_unchanged_during_audit=initial_hashes == source_hashes())
        report["passed"] = all(report["checks"].values()) and all(report.get("reset_checks",{}).values())
    except Exception:
        report = dict(source_hashes=initial_hashes, passed=False, error=traceback.format_exc())
    report["label"] = args.label
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        report["baseline_comparison"] = dict(path=str(args.baseline.resolve()),
            source_hashes=baseline["source_hashes"], independent=baseline.get("independent"),
            max_mapper_input_gap_s=baseline.get("max_mapper_input_gap_s"),
            after_resume=baseline.get("after_resume"),
            source_changed=baseline["source_hashes"] != report["source_hashes"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = dict(output=str(args.output), passed=report["passed"], error=report.get("error"))
    if "independent" in report:
        summary.update(independent=report["independent"], processed_caps=report["processed_caps"],
            during_block=len(report["publications_during_block"]), blocked_wall_s=report["blocked_wall_s"],
            max_source_gap_s=report["max_source_gap_s"], max_mapper_input_gap_s=report["max_mapper_input_gap_s"],
            before_epoch=report["before_block"]["epoch"], after_epoch=report["after_resume"]["epoch"],
            reset_checks=report.get("reset_checks"))
    print(json.dumps(summary, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
