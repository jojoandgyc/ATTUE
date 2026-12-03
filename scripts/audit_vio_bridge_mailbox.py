#!/usr/bin/env python3
"""Save immutable before/after evidence for the CPU-only real-PnP bridge audit."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from test_vio_bridge_mailbox import audit_bridge_stall,audit_additional_cases,additional_checks,source_hashes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--label",default="candidate")
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--stall-only",action="store_true")
    args=parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite existing evidence")
    before=source_hashes()
    try:
        report=audit_bridge_stall()
        if not args.stall_only:
            report["additional_cases"]=audit_additional_cases()
            report["additional_checks"]=additional_checks(report["additional_cases"])
        report["checks"]=dict(kept_epoch=report["kept_epoch"],bridge_hidden=report["bridge_hidden"],
            actual_30hz_input=report["max_source_gap_s"]<.10,
            actual_over_350ms_stall=report["latest_gap_from_held_s"]>.35,
            valid_processed_steps=report["max_processed_gap_s"]<=.35,
            exact_packet_pairing=not report["publication_pairing_errors"],
            one_bridge_processed=len(report["while_final_held"]["processed_bridge_caps"])==1,
            bounded_mailbox=all(report["mailbox_bound_checks"].values()),
            no_worker_error=report["worker_error"] is None,
            unchanged_source=before==source_hashes())
        report["passed"]=all(report["checks"].values()) and all(report.get("additional_checks",{}).values())
    except Exception:
        report=dict(source_hashes=before,passed=False,error=traceback.format_exc())
    report["label"]=args.label
    if args.baseline:
        base=json.loads(args.baseline.read_text())
        report["baseline_comparison"]=dict(path=str(args.baseline.resolve()),
            source_hashes=base["source_hashes"],passed=base.get("passed"),
            kept_epoch=base.get("kept_epoch"),max_processed_gap_s=base.get("max_processed_gap_s"),
            source_changed=base["source_hashes"]!=report["source_hashes"])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:report[k] for k in
        ("label","passed","checks","blocked_wall_s","max_source_gap_s","max_processed_gap_s","kept_epoch","error")
        if k in report},indent=2))
    return 0 if report["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
