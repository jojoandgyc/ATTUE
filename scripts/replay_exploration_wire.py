#!/usr/bin/env python3
"""Export the synthetic map/loss -> real production paired-writer test trace."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
from test_exploration_wire import ExplorationWireTest


def hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'attue').glob('*.py'))}


p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',required=True,type=Path)
a=p.parse_args()
before=hashes()
test=ExplorationWireTest()
try:
    f,worker=test.fixture()
    result=dict(schema_version=1,hardware_opened=False,
        inputs='Synthetic RGBD, exact joined target/distance and negative loss events on a synthetic 10s clock; no field CAP relabelled',
        wire_adapter='Timed low-level API driver; production BoardMotor/Mssd write checks, ordering, ACK and faults unchanged; no CRC bytes or physical dynamics simulated',
        target_binding=f.hub.authority()[1],
        global_result=asdict(worker.latest()),
        local_plan=asdict(f.nav.route.plan),
        guards=f.guards,wire=f.driver.trace,acknowledged_commands=f.motor.commands,
        backend_motion_fault=f.backend.motion_write_fault,
        latest_speed_receipt=asdict(f.backend.last_speed_receipt),
        source_hashes_before=before)
finally:
    test.doCleanups()
result['source_hashes_after']=hashes()
if result['source_hashes_before']!=result['source_hashes_after']:
    raise AssertionError('runtime source changed while producing the trace')
a.output.parent.mkdir(parents=True,exist_ok=True)
def describe_array(value):
    if isinstance(value,np.ndarray):
        return dict(shape=list(value.shape),dtype=str(value.dtype),
                    sha256=hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)

a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=describe_array)+'\n')
print(json.dumps(dict(output=str(a.output),hardware_opened=False,
    local_action=result['local_plan']['action'],target_stamp=result['local_plan']['target_stamp'],
    authority_stamp=result['local_plan']['authority_stamp'],
    speed_sides=[r['side'] for r in result['wire'] if r['operation']=='speed'],
    stops=sum(r['operation']=='stop' for r in result['wire']),
    backend_motion_fault=result['backend_motion_fault']),ensure_ascii=False))
