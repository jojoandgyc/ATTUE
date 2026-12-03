#!/usr/bin/env python3
"""Offline source timeline + unchanged production paired-writer timing replay."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source-root',required=True,type=Path)
p.add_argument('--output',required=True,type=Path)
p.add_argument('--right-ack-ms',type=float,default=40.)
a=p.parse_args()
sys.path.insert(0,str(a.source_root.resolve()))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from test_pair_feedback_schedule import build_case,run_case
case=build_case(a.right_ack_ms/1000.)
result=run_case(case)
result.update(schema_version=1,hardware_opened=False,
    source_root=str(a.source_root.resolve()),original_log=
    '/home/topeet/Desktop/ATTUE/runs/run_20261123_111804_11b61d84/events.jsonl',
    timing_split='simulated; failed right-side wire timing was not saved',
    simulated_right_ack_ms=a.right_ack_ms,
    simulated_pre_dispatch_stall_ms=case.log.stall*1000.,
    simulated_post_right_validation_ms=10.,simulated_refresh_read_ms=20.,
    bus_simulation='timed driver API only; no byte-level CRC or physical wheel dynamics',
    original_tick=case.source['tick']['t'],
    original_latest_feedback=case.source['feedback'][-1]['sampled_at'],
    original_second_guard_failure=case.source['finish']['t'],
    source_hashes={name:hashlib.sha256((a.source_root/'attue'/name).read_bytes()).hexdigest()
                   for name in ('live_board.py','live_control.py','action_execution.py')})
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('guards','wire','events')},ensure_ascii=False))
