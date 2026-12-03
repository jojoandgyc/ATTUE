#!/usr/bin/env python3
"""Offline CPU audit of archived RGB-D; never opens camera or motor devices."""
import argparse
import cProfile
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import pstats
import sys
import time

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from attue import live_mapping as lm
from attue import perception as pc


def percentiles(values):
    return dict(zip(('min','p50','p95','max'),map(float,np.percentile(values,[0,50,95,100])))) if values else {}


def audit_events(events):
    reports={}
    specs={
        'attue_map':(('source_to_submit','submitted','exposure'),('worker_queue','started','submitted'),
                     ('worker_processing','published','started'),('source_to_map_event','emitted_at','exposure')),
        'attue_plan':(('step_wall','plan_ready','step_started'),('preplan_wall','plan_started','step_started'),
                      ('planner_wall','plan_ready','plan_started'),('map_age','plan_ready','map_exposure')),
        'attue_control_view':(('hub_age','hub_ready','exposure'),('grid_queue','grid_started','hub_ready'),
                              ('grid_processing','grid_finished','grid_started'),
                              ('grid_to_step','step_started','grid_finished'),
                              ('view_processing','published','view_started'))}
    for name,fields in specs.items():
        rows=[r for r in events if r['event']==name]
        report={'count':len(rows)}
        for label,a,b in fields:
            values=[(r[a]-r[b])*1000 for r in rows if r.get(a) is not None and r.get(b) is not None]
            report[label+'_ms']=percentiles(values)
        reports[name]=report
    rows=[r for r in events if r['event']=='attue_map']
    reports['localization']={'epochs':len({tuple(r['epoch']) for r in rows}),
        'reasons':{reason:sum(r['reason']==reason for r in rows) for reason in {r['reason'] for r in rows}}}
    registrations=[r for r in events if r['event']=='camera_registered_pair'
                   and r.get('status')=='published']
    captures={(r['camera_timing']['capture_generation'],r['camera_timing']['color_device_us']):r['capture_id']
        for r in events if r['event']=='capture' and (r.get('camera_timing') or {}).get('color_device_us')}
    targets=[r for r in events if r['event']=='target']
    gaps=[]
    for before,after in zip(rows,rows[1:]):
        if after['exposure']-before['exposure']<=lm.MAX_STEP_S:
            continue
        registered=[r for r in registrations if before['exposure']<r['source_monotonic']<=after['exposure']]
        available=[r for r in registered if r['registered_published_monotonic']<=after['submitted']]
        causal_masks=[]
        for pair in available:
            cap=captures.get((pair['capture_generation'],pair['color_device_us']))
            if cap is not None and any(t['emitted_at']<=pair['registered_published_monotonic']
                and t['target']['capture_id']<=cap
                and 0<=pair['source_monotonic']-t['target']['captured_at']<=.25 for t in targets):
                causal_masks.append(cap)
        gaps.append({'before_cap':before['cap'],'after_cap':after['cap'],
            'interval_ms':(after['exposure']-before['exposure'])*1000,
            'registered_pairs':len(registered),'registered_before_submit':len(available),
            'causal_person_mask_at_raw_publication_caps':causal_masks})
    reports['localization']['raw_pairs_inside_vio_gaps']=gaps
    maps={r['cap']:r for r in rows}
    views={r['cap']:r for r in events if r['event']=='attue_control_view'}
    first_poses={}
    for row in rows:
        if row.get('pose') is not None:
            first_poses.setdefault(tuple(row['epoch']),row)
    recoveries=[]
    for epoch,anchor in first_poses.items():
        fresh=[]
        for plan in events:
            if (plan['event']!='attue_plan' or plan['emitted_at']<anchor['emitted_at']
                    or plan['action']=='hold' or plan['plan_ready']>=plan['expires']):
                continue
            source=views.get(plan['cap']) or maps.get(plan['cap'])
            if source is not None and tuple(source['epoch'])==epoch:
                fresh.append(plan)
        plan=min(fresh,key=lambda p:p['plan_ready']) if fresh else None
        recoveries.append({'epoch':epoch,'first_pose_cap':anchor['cap'],
            'first_pose_published':anchor['published'],
            'first_fresh_plan_cap':plan['cap'] if plan else None,
            'first_pose_to_fresh_plan_ms':(plan['plan_ready']-anchor['published'])*1000 if plan else None})
    reports['localization']['recorded_first_pose_to_fresh_plan']=recoveries
    return reports


def profile(run,limit):
    events=[json.loads(line) for line in (run/'events.jsonl').open()]
    cfg=next(row['config'] for row in events if row['event']=='attue_session_config')
    records=[json.loads(line) for line in (run/'scenes/index.jsonl').open()]
    if limit:
        records=records[:limit]
    maps={r['cap']:r for r in events if r['event']=='attue_map'}
    views={r['cap']:r for r in events if r['event']=='attue_control_view'}
    captures={r['capture_id']:r for r in events if r['event']=='capture'}
    pairs={(r['capture_generation'],r['color_device_us']):r for r in events
           if r['event']=='camera_registered_pair' and r.get('status')=='published'}
    targets=[r for r in events if r['event']=='target']
    phases=[]
    recorded_epoch=None
    history=lm._StaticHistory()
    profiler=cProfile.Profile()
    source_hash=hashlib.sha256()
    for row in records:
        key=row['key'];cap=row['cap']
        depth=cv2.imread(str(run/'scenes'/f'{key}-depth-mm.png'),cv2.IMREAD_UNCHANGED)
        gray=cv2.imread(str(run/'scenes'/f'{key}-gray.png'),cv2.IMREAD_UNCHANGED)
        if depth is None or gray is None:
            continue
        source_hash.update(depth.tobytes());source_hash.update(gray.tobytes())
        # Mask reconstruction is causal but archived packets did not serialize
        # their mask. grid_started is an upper bound on take_frame's lookup;
        # otherwise mapper submit is a later upper bound. Report this limitation.
        available=views.get(cap,{}).get('grid_started',maps[cap]['submitted'])
        choices=[t for t in targets if t['emitted_at']<=available
                 and t['target']['capture_id']<=cap
                 and 0<=row['depth_exposure_s']-t['target']['captured_at']<=.25]
        boxes=tuple(tuple(b) for b in pc.person_boxes_for(choices[-1])) if choices else None
        capture=captures[cap]['camera_timing']
        pair=pairs[row['camera_generation'],capture['color_device_us']]
        p=lm.MappingInput(cap,row['camera_generation'],pair['color_device_us'],
            pair['depth_device_us'],row['color_exposure_s'],row['depth_exposure_s'],
            gray,depth,row['binding'],boxes)
        geom=pc.camera_geometry(p.binding,depth.shape)
        timing={'cap':cap,'camera_generation':p.camera_generation,
            'color_device_us':p.color_device_us,'depth_device_us':p.depth_device_us,
            'color_exposure_s':p.color_exposure_s,'depth_exposure_s':p.depth_exposure_s,
            'box_count':None if boxes is None else len(boxes)}
        def measure(name,fn):
            wall=time.perf_counter();cpu=time.thread_time()
            result=fn()
            timing[name+'_cpu_ms']=(time.thread_time()-cpu)*1000
            timing[name+'_wall_ms']=(time.perf_counter()-wall)*1000
            return result
        profiler.enable()
        layers=measure('projection',lambda:lm.prepare_current(p,cfg['mount']))
        grid,static,dynamic,bg=layers
        measure('gray_mask',lambda:lm._gray_mask(gray,geom,boxes))
        if row['epoch']!=recorded_epoch:
            history=lm._StaticHistory();recorded_epoch=row['epoch']
        if row['pose'] is not None:
            measure('history',lambda:history.merge(p,tuple(row['pose']),row['epoch'],grid,
                static.copy(),dynamic,bg,geom,cfg['mount']))
        profiler.disable()
        phases.append(timing)
    stats=pstats.Stats(profiler)
    hot=sorted(({'file':name[0],'line':name[1],'function':name[2],
        'calls':value[1],'own_cpu_s':value[2],'cumulative_s':value[3]}
        for name,value in stats.stats.items()),key=lambda r:r['cumulative_s'],reverse=True)[:35]
    summary={name:percentiles([r[name] for r in phases if name in r])
        for name in sorted({k for r in phases for k in r if k.endswith('_ms')})}
    return {'run':str(run),'input_frames':len(phases),'input_rgbd_sha256':source_hash.hexdigest(),
        'events_sha256':hashlib.sha256((run/'events.jsonl').read_bytes()).hexdigest(),
        'scene_index_sha256':hashlib.sha256((run/'scenes/index.jsonl').read_bytes()).hexdigest(),
        'event_audit':audit_events(events),'phase_summary':summary,'phases':phases,'hotspots':hot,
        'limitations':['CPU-only archived original depth and image projection/history replay.',
            'Uses original archived poses/epochs, not rerun VIO or simulated vehicle motion.',
            'Person masks reconstructed using already-published causal target boxes; original packet masks not serialized.',
            'No global graph or hardware; offline phase timing does not predict loaded-board wall latency.',
            'cProfile overhead is included; these measurements are phase diagnosis, not end-to-end latency.']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    result=profile(args.run,args.limit)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['phase_summary'],indent=2))
