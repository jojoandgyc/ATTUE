#!/usr/bin/env python3
"""Read-only real RGB last-seen vs mapped-depth-anchor audit; no synthetic CAPs."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from attue.action_execution import motion_from_feedback
from attue.exploration_runtime import ExplorationWorker,TargetAnchor
from attue.live_planner import MEASURED_BODY
from attue.live_sensor import LossSearch

LEGACY=Path('/home/topeet/Desktop/rk_car_runtime_module')
sys.path.insert(0,str(LEGACY))
from continuous_follow.navigation_runtime import WheelModel
sys.path.remove(str(LEGACY))

DEFAULT_RUN=Path('/home/topeet/Desktop/ATTUE/runs/run_20261123_111804_11b61d84')
CAPS=(401,428,984)


def compose(a,b):
    c,s=math.cos(a[2]),math.sin(a[2])
    return a[0]+c*b[0]-s*b[1],a[1]+s*b[0]+c*b[1],a[2]+b[2]


def identity(target):
    return tuple(target[k] for k in ('session_id','binding','track_id'))


def audit(run):
    rows=[json.loads(line) for line in (run/'events.jsonl').read_text().splitlines()]
    positives={r['target']['capture_id']:r for r in rows if r.get('event')=='target'
               and r['target'].get('detected') is True}
    maps={r['cap']:r for r in rows if r.get('event')=='attue_map' and r.get('pose')}
    views=[r for r in rows if r.get('event')=='attue_control_view' and r.get('pose')]
    by_cap={r['cap']:r for r in views}
    config=next(r['config'] for r in rows if r.get('event')=='attue_session_config')
    model=WheelModel(**config['wheel_model'])
    wheel_rows=[r for r in rows if r.get('event')=='attue_feedback']
    # No worker or device starts; call only the exact current pure admission
    # predicate as a final comparison, after recording all original sources.
    worker=ExplorationWorker(lambda *a,**k:None,MEASURED_BODY)
    cases=[]
    for cap in CAPS:
        event=positives[cap];visual=event['target'];stamp=visual['captured_at'];owner=identity(visual)
        neg=next(r for r in rows if r.get('event')=='target' and r['target'].get('detected') is False
                 and r['target'].get('last_seen_at')==stamp and identity(r['target'])==owner)
        # The source epoch is picked from an actual already-exposed tracking
        # map; do not transfer coordinates across any recorded reset.
        frame=max((r for r in maps.values() if r['exposure']<=stamp),key=lambda r:r['exposure'])
        epoch=tuple(frame['epoch'])
        candidates=[]
        for p in rows:
            if (p.get('event')!='attue_plan' or p.get('target_odom') is None
                    or tuple(p.get('owner') or ())!=owner or p.get('person_cap') is None
                    or p['person_cap']>cap or p.get('plan_ready',p['emitted_at'])>neg['emitted_at']):
                continue
            ref=maps.get(p['cap'],by_cap.get(p['cap']))
            if ref is None:
                continue
            candidates.append(dict(metric_cap=p['person_cap'],metric_stamp=p['target_exposure'],
                mapped_by_cap=p['cap'],mapped_epoch=ref['epoch'],xy_odom=p['target_odom'],
                mapped_at=p['plan_ready'],visual_minus_metric_ms=(stamp-p['target_exposure'])*1000.))
        unique={}
        for c in candidates:
            key=c['metric_cap'],c['metric_stamp'],tuple(c['mapped_epoch'])
            if key not in unique or c['mapped_at']<unique[key]['mapped_at']:
                unique[key]=c
        candidates=list(unique.values())
        same=[c for c in candidates if tuple(c['mapped_epoch'])==epoch]
        strict=[c for c in same if c['metric_stamp']<=stamp]
        nearest=max(strict,key=lambda c:c['metric_stamp']) if strict else None
        exact=[c for c in same if c['metric_cap']==cap]
        exact=max(exact,key=lambda c:c['metric_stamp']) if exact else None
        center=(visual['bbox'][0]+visual['bbox'][2])/2
        direction=1 if center<.46 else -1 if center>.54 else 0
        loss=LossSearch(epoch[0],owner,cap,stamp,direction,neg['target']['capture_id'],
                        neg['target']['captured_at'],neg['emitted_at'])
        sources=[]
        for p in views:
            if tuple(p['epoch'])==epoch and p['exposure']<=stamp and p['published']<=neg['emitted_at']:
                sources.append(dict(kind='attue_control_view',cap=p['cap'],stamp=p['exposure'],
                                    pose=p['pose'],published=p['published']))
        for p in maps.values():
            if tuple(p['epoch'])==epoch and p['exposure']<=stamp and p['published']<=neg['emitted_at']:
                sources.append(dict(kind='attue_map',cap=p['cap'],stamp=p['exposure'],
                                    pose=p['pose'],published=p['published']))
        source=max(sources,key=lambda p:(p['stamp'],p['published'])) if sources else None
        projected_pose=None;projection_error=None
        if source:
            history=[(r['sampled_at'],r['left_rpm'],r['right_rpm'],True) for r in wheel_rows
                     if r['emitted_at']<=neg['emitted_at']]
            try:
                motion,_=motion_from_feedback(history,source['stamp'],stamp,model)
                projected_pose=compose(source['pose'],motion)
            except ValueError as exc:
                projection_error=str(exc)
        def supported(c):
            if c is None:return None
            result=dict(c)
            result['within_600ms_strict_prior']=0<=stamp-c['metric_stamp']<=.60
            if projected_pose is not None:
                dx,dy=c['xy_odom'][0]-projected_pose[0],c['xy_odom'][1]-projected_pose[1]
                cs,sn=math.cos(projected_pose[2]),math.sin(projected_pose[2])
                bx,by=cs*dx+sn*dy,-sn*dx+cs*dy
                bearing=math.atan2(by-config['mount']['camera_y_m'],bx-config['mount']['camera_x_m'])
                result.update(camera_bearing_deg=math.degrees(bearing),
                    last_visual_side_consistent=(direction*bearing>=-math.radians(15)) if direction else abs(bearing)<=math.radians(30))
                anchor=TargetAnchor(owner,epoch,c['metric_cap'],c['metric_stamp'],tuple(c['xy_odom']),
                    map_scope=('original_epoch',*epoch),xy_map=tuple(c['xy_odom']),visual_stamp=
                    positives.get(c['metric_cap'],{}).get('target',{}).get('captured_at'))
                result['current_metric_support_predicate']=worker._metric_support(anchor,loss,
                    SimpleNamespace(pose=projected_pose),(0.,0.,0.))
            return result
        ranges=[r for r in rows if r.get('event')=='range'
                and (r['range']['session_id'],r['range']['binding'])==owner[:2]
                and r['range']['capture_id']<=cap and r['range']['sampled_at']<=stamp
                and r['emitted_at']<=neg['emitted_at']]
        qualified=[r for r in ranges if r['range'].get('longitudinal_qualified') is True]
        old_qualified=[r for r in qualified if r['range']['capture_id']<cap]
        def range_summary(options):
            if not options:return None
            r=max(options,key=lambda r:r['range']['sampled_at']);q=r['range']
            return dict(cap=q['capture_id'],stamp=q['sampled_at'],distance_m=q['distance_m'],
                qualification=q['longitudinal_reason'],visual_minus_range_ms=(stamp-q['sampled_at'])*1000.,
                has_original_same_epoch_mapped_xy=any(c['metric_cap']==q['capture_id'] for c in same),
                note='Scalar range is not invented as a world XY; only original attue_plan XY candidates are evaluated.')
        pair=[r for r in rows if r.get('event')=='attue_exposure_clock' and r.get('capture_id')==cap]
        pair=pair[-1] if pair else None
        later=[r for r in rows if r.get('event')=='attue_plan' and r.get('person_cap')==cap
               and r.get('target_odom') is None]
        cases.append(dict(visual_cap=cap,visual_stamp=stamp,visual_received_at=event['emitted_at'],
            identity=list(owner),visual_bbox=visual['bbox'],visual_center_x=center,
            direction='left' if direction>0 else 'right' if direction<0 else 'center',epoch=list(epoch),
            first_negative=asdict(loss),first_negative_received_at=neg['emitted_at'],
            pose_source=source,pose_projected_to_visual=projected_pose,pose_projection_error=projection_error,
            nearest_same_epoch_strict_prior_metric=supported(nearest),same_cap_paired_metric=supported(exact),
            nearest_metric_any_epoch_before_visual=supported(max((c for c in candidates if c['metric_stamp']<=stamp),key=lambda c:c['metric_stamp']))
                if any(c['metric_stamp']<=stamp for c in candidates) else None,
            nearest_prior_qualified_range=range_summary(old_qualified),latest_qualified_range=range_summary(qualified),
            original_pair_clock=pair,metric_none_publications=[dict(cap=p['cap'],published_at=p['plan_ready'],
                target_stamp=p['target_exposure']) for p in later[:4]],
            no_same_epoch_metric=not same,
            usable_with_600ms_and_current_source_predicate=bool(projected_pose is not None and
                any(supported(c).get('current_metric_support_predicate') for c in same
                    if c['metric_stamp']<=stamp or c['metric_cap']==cap)),
            note='Original observations only. Source timestamps and loss signature are preserved; predicate output is offline evidence, not a live motion admission.'))
    return dict(schema_version=1,hardware_opened=False,run=str(run),cases=cases,
        checks='Same actual identity and recorded odometry epoch; first-negative receipt fences candidate availability; no raw scalar is projected into a fabricated metric point.',
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       (run/'events.jsonl',ROOT/'attue/exploration_runtime.py',ROOT/'attue/action_execution.py')})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=DEFAULT_RUN)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=audit(a.run)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    for r in result['cases']:
        print(json.dumps({k:r[k] for k in ('visual_cap','epoch','nearest_same_epoch_strict_prior_metric',
            'same_cap_paired_metric','pose_projection_error','no_same_epoch_metric',
            'usable_with_600ms_and_current_source_predicate')},ensure_ascii=False))


if __name__=='__main__':main()
