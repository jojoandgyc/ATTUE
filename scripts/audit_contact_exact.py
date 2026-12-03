#!/usr/bin/env python3
"""Same-input contact replay, optional controlled GIL load; no devices opened."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import zlib

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests'),'/home/topeet/Desktop/rk_car_runtime_module']
from attue.evidence_retention import ContactRetention
from attue import contact_native
from contact_reference import ReferenceContact
from continuous_follow.navigation_runtime import WheelModel


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    return dict(n=len(values),p50=float(np.median(values)),p95=float(np.percentile(values,95)),
                max=float(max(values))) if values else None


class Load:
    def __init__(self,enabled):
        self.stop=threading.Event();self.ready=threading.Event();self.turns=0
        self.thread=threading.Thread(target=self.run,name='contact-benchmark-gil',daemon=True) if enabled else None
    def run(self):
        value=1
        self.ready.set()
        while not self.stop.is_set():
            for i in range(4000):value=(value*33+i)&0xfffffff
            self.turns+=1
    def __enter__(self):
        if self.thread:self.thread.start();self.ready.wait()
        return self
    def __exit__(self,*_):
        self.stop.set()
        if self.thread:self.thread.join(timeout=2.)
        if self.thread and self.thread.is_alive():raise RuntimeError('load thread did not exit')


def inputs(report):
    result=[]
    for f in report['finite_replay']['fixture_entries']:
        arrays={k:np.frombuffer(zlib.decompress(base64.b64decode(v['zlib_base64'])),np.dtype(v['dtype'])).reshape(f['shape'])
                for k,v in f['layer_payload'].items()}
        packet=SimpleNamespace(cap=f['cap'],camera_generation=f['camera_generation'],
            depth_exposure_s=f['depth_exposure_s'],prepared_layers=(arrays['current'],arrays['static'],arrays['dynamic'],np.empty((0,3))))
        result.append((f,packet))
    return result


def trial(kind,fixtures,model,loaded):
    store=(ReferenceContact if kind=='python' else ContactRetention)()
    phases=[]
    for name in ('_observe','_output'):
        method=getattr(store,name)
        def timed(*args,_method=method,_name=name,**kwargs):
            wall,cpu=time.perf_counter(),time.thread_time()
            result=_method(*args,**kwargs)
            phases.append(dict(phase=_name,wall_ms=(time.perf_counter()-wall)*1000,
                               cpu_ms=(time.thread_time()-cpu)*1000))
            return result
        setattr(store,name,timed)
    rows=[]
    turns=0
    for f,packet in fixtures:
        active=loaded and f['cap'] in (1117,1379)
        # Limit optional artificial contention to the two named field cases;
        # their complete preceding real-input state is still replayed.
        with Load(active) as load:
            start=len(phases);wall,cpu=time.perf_counter(),time.thread_time()
            occupied,unresolved=store.update(packet,f['wheels'],model)
            rows.append(dict(cap=f['cap'],source_stamp=packet.depth_exposure_s,
                wall_ms=(time.perf_counter()-wall)*1000,cpu_ms=(time.thread_time()-cpu)*1000,
                occupied_sha256=hashlib.sha256(occupied.tobytes()).hexdigest(),
                world_sha256=hashlib.sha256(store._world.tobytes()).hexdigest(),
                time_bits_sha256=hashlib.sha256(store._measured_at.tobytes()).hexdigest(),
                unresolved=unresolved,unresolved_at=store.unresolved_contact_at,pending=len(store._pending),
                reference_stamp=store._world_reference,aligned_at=store._aligned_at,
                world_origin=store._world_origin,pose_from_actual_wheels=store._pose,loaded=active,
                phases=phases[start:],integer_aligned=store._aligned_slice(store._pose) is not None))
        turns+=load.turns
    after=[r for r in rows if not r['integer_aligned'] and (not loaded or r['loaded'])]
    return dict(kind=kind,loaded=loaded,load_turns=turns,rows=rows,
        wall_ms=stats([r['wall_ms'] for r in after]),cpu_ms=stats([r['cpu_ms'] for r in after]),
        observe_wall_ms=stats([p['wall_ms'] for r in after for p in r['phases'] if p['phase']=='_observe']),
        output_wall_ms=stats([p['wall_ms'] for r in after for p in r['phases'] if p['phase']=='_output']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--loaded',action='store_true')
    args=p.parse_args()
    if args.output.exists():p.error('refusing to overwrite evidence')
    if contact_native.observe_kernel is None or contact_native.output_kernel is None:
        p.error('native kernels required for a native performance claim')
    paths=['attue/evidence_retention.py','attue/contact_native.py','attue/contact_v1.c',
           'attue/_contact_v1.so','tests/contact_reference.py','scripts/audit_contact_exact.py']
    before={s:sha(ROOT/s) for s in paths}
    original=json.loads(args.fixture.read_text());fixtures=inputs(original)
    model=WheelModel(**original['config']['wheel_model'])
    runs=[]
    for mode in ('python','native','native','python'):
        r=trial(mode,fixtures,model,args.loaded);runs.append(r)
        print(json.dumps(dict(mode=mode,wall_ms=r['wall_ms'],cpu_ms=r['cpu_ms'])),flush=True)
    state_keys=('cap','source_stamp','occupied_sha256','world_sha256','time_bits_sha256','unresolved',
                'unresolved_at','pending','reference_stamp','aligned_at','world_origin','pose_from_actual_wheels')
    mismatch=[]
    for run in runs[1:]:
        for a,b in zip(runs[0]['rows'],run['rows']):
            bad=[k for k in state_keys if a[k]!=b[k]]
            if bad:mismatch.append(dict(mode=run['kind'],cap=a['cap'],fields=bad))
    old_trace=original['finite_replay']['replay_traces'][0]
    oracle_mismatch=[r['cap'] for r,o in zip(runs[0]['rows'],old_trace) if r['occupied_sha256']!=o['occupied_sha256']]
    # These are arithmetic replacements at the recorded contact start, not a
    # reproduction of the missing live queue or a new camera-to-control result.
    counterfactual=[]
    for run in runs:
        age=[(f['contact_start_estimate_s']-f['depth_exposure_s'])*1000+r['wall_ms']
             for (f,_),r in zip(fixtures,run['rows']) if f.get('contact_start_estimate_s') is not None]
        counterfactual.append(dict(kind=run['kind'],modeled_grid_age_ms=stats(age),
                                   modeled_grid_within_250_ratio=sum(a<=250 for a in age)/len(age)))
    out=dict(passed=not mismatch and not oracle_mismatch and before=={s:sha(ROOT/s) for s in paths},
        source_sha256=before,fixture=str(args.fixture),fixture_sha256=sha(args.fixture),runs=runs,
        equivalence_mismatches=mismatch,old_oracle_mismatch_caps=oracle_mismatch,
        control_deadline_s=.250,modeled_grid_delivery_at_original_contact_start=counterfactual,
        hardware_opened=False,source_times_changed=False,
        limitations=['Only the127 saved source-grid subset is available; original CAP140/141 depth and intermediate live contact states are missing.',
        'Actual original wheel samples determine every pose; archived scene.pose is not used for contact alignment.',
        'Sequential processing times are measured on this host. Loaded mode adds one fixed pure-Python GIL worker only at CAP1117/1379; two cases are a stress sanity check, not a statistical load benchmark or reconstructed NPU/camera/OS load.',
        'Modeled grid age replaces one measured phase at the original recorded start. It is not actual CurrentView publication, a full queue simulation or field end-to-end age.',
        'Original250ms map deadlines, generations, unknown/clear/contact semantics, wheel data and unresolved events are unchanged.'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    return 0 if out['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
