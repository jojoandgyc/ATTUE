#!/usr/bin/env python3
"""Audit the real local Navigation entry, RGB-D PnP and guarded dual writer."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from test_local_navigation import (audit_startup,audit_local_flow,
    audit_pause_epoch_and_frozen_depth,startup_checks,flow_checks,barrier_checks,source_hashes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--label",default="candidate")
    parser.add_argument("--startup-only",action="store_true")
    args=parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite evidence")
    hashes=source_hashes()
    try:
        startup=audit_startup()
        report=dict(source_hashes=hashes,startup=startup)
        report["startup_checks"]=startup_checks(startup)
        if not args.startup_only:
            report["flow"]=audit_local_flow()
            report["flow_checks"]=flow_checks(report["flow"])
            report["barriers"]=audit_pause_epoch_and_frozen_depth()
            report["barrier_checks"]=barrier_checks(report["barriers"])
        report["passed"]=all(report["startup_checks"].values())
        if "flow" in report:
            report["passed"] &= all(report["flow_checks"].values())
            report["passed"] &= all(report["barrier_checks"].values())
        report["source_unchanged"]=hashes==source_hashes()
        report["passed"] &= report["source_unchanged"]
    except Exception:
        report=dict(source_hashes=hashes,passed=False,error=traceback.format_exc())
    report["label"]=args.label
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(output=str(args.output),passed=report["passed"],
        startup_checks=report.get("startup_checks"),flow_checks=report.get("flow_checks"),
        barrier_checks=report.get("barrier_checks"),error=report.get("error")),indent=2))
    return 0 if report["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
