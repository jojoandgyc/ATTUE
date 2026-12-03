#!/usr/bin/env python3
"""Preserve immutable real Hub/Frontend late-mask before/after evidence."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from test_vio_late_visual import (audit_same_cap_late,audit_hub_causal_selection,
    audit_frontend_admission,audit_reader_and_publication_deadlines,late_checks,deadline_checks,source_hashes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--label",default="candidate")
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--same-cap-only",action="store_true")
    args=parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite existing evidence")
    before=source_hashes()
    try:
        report=audit_same_cap_late()
        if not args.same_cap_only:
            report["hub_audit"]=audit_hub_causal_selection()
            report["frontend_audit"]=audit_frontend_admission()
            report["additional_checks"]=late_checks(report["hub_audit"],report["frontend_audit"])
            report["deadline_audit"]=audit_reader_and_publication_deadlines()
            report["deadline_checks"]=deadline_checks(report["deadline_audit"])
            report["passed"] &= all(report["additional_checks"].values())
            report["passed"] &= all(report["deadline_checks"].values())
        report["unchanged_source"]=before==source_hashes()
        report["passed"] &= report["unchanged_source"]
    except Exception:
        report=dict(source_hashes=before,passed=False,error=traceback.format_exc())
    report["label"]=args.label
    if args.baseline:
        base=json.loads(args.baseline.read_text())
        report["baseline_comparison"]=dict(path=str(args.baseline.resolve()),
            source_hashes=base["source_hashes"],passed=base.get("passed"),visual_count=base.get("visual_count"),
            source_changed=base["source_hashes"]!=report["source_hashes"])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({key:report[key] for key in
        ("label","passed","visual_count","grids_prepared","target_arrival_delay_s","late_dispatch_delay_s","error")
        if key in report},indent=2))
    return 0 if report["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
