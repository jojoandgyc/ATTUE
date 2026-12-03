"""Link a retained sweep/plan blocker to source pixels and later depth coverage."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from attue.contact_trace import decode_codes
from attue.source_sweep import patch_evidence


def _classify(frame,patch,codes):
    retention=frame['retention']
    if retention['reference_at']!=patch['reference_at']:
        return 'different_reference'
    pose=retention['axle_pose']
    if pose is None:
        return 'unaligned'
    x,y=(np.array([v]) for v in patch['center_m'])
    half=patch['width_m']/2
    value=patch_evidence(codes,frame['origin'],frame['resolution_m'],(0.,0.,0.),pose,x,y,half,half)[0]
    return {-1:'unknown',0:'observed_clear',1:'observed_hit'}[int(value)]


def _decode_frame(frame):
    codes=decode_codes(frame['evidence_zlib_b64'],frame['shape'])
    # For this one diagnostic replay, mark geometric out-of-view as 1 so an
    # overlap with *any* out-of-view cell is conclusive. This is not occupancy.
    encoded=frame.get('low_witness_fov_zlib_b64')
    outside=1-decode_codes(encoded,frame['shape']) if encoded is not None else None
    return frame,codes,outside


def audit(run,source_cap=None,generation=None,*,timeline=False):
    events=defaultdict(list)
    with (run/'events.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            events[row['event']].append(row)
    start=(events['attue_start'][0]['emitted_at'] if events['attue_start'] else 0.)
    def relative(stamp):
        return stamp-start if stamp is not None else None

    blockers=[]
    for event in events['attue_sweep_veto']:
        witness=event.get('witness') or {}
        blockers.append((witness,event.get('t',event['emitted_at']),witness.get('view_cap'),event.get('stage')))
    for event in events['attue_plan']:
        witness=event.get('blocker_source') or {}
        if witness:
            witness=dict(witness,camera_generation=event.get('camera_generation'),cell=(event.get('blocker') or [None])[1:])
            blockers.append((witness,event.get('handoff_at',event['emitted_at']),event.get('cap'),'planner'))
    blockers.sort(key=lambda row:row[1])
    groups=defaultdict(list)
    for w,at,cap,stage in blockers:
        g,c,s=w.get('camera_generation'),w.get('source_cap'),w.get('source_exposure')
        if (w.get('layer')=='retained' and c is not None and s is not None
                and (source_cap is None or c==source_cap) and (generation is None or g in (None,generation))):
            groups[c,s].append((w,at,cap,stage))

    frames=sorted(events['attue_contact_trace_frame'],key=lambda f:f['depth_exposure'])
    result=[]
    for (cap,stamp),rows in groups.items():
        g=next((w['camera_generation'] for w,*_ in rows if w.get('camera_generation') is not None),generation)
        first_at,last_at=rows[0][1],rows[-1][1]
        if generation is not None and g!=generation:
            continue
        patches={}
        for w,at,view,stage in rows:
            p=w.get('retained_world_patch')
            if p is None:
                continue
            key=(p['reference_at'],*(round(x,8) for x in p['center_m']),p['width_m'])
            if key not in patches:
                patches[key]=dict(patch=p,stages=Counter(),first_view_cap=view,last_view_cap=view)
            patches[key]['stages'][stage]+=1
            patches[key]['last_view_cap']=view
        window=[f for f in frames if stamp<=f['depth_exposure'] and
                (g is None or f['camera_generation']==g)]
        source=next((f for f in window if f['cap']==cap and f['depth_exposure']==stamp),None)
        decoded=[_decode_frame(f) for f in window] if patches else []
        for item in patches.values():
            patch=item['patch']
            observed=[]
            for f,codes,outside in decoded:
                state=_classify(f,patch,codes)
                row=dict(cap=f['cap'],at_s=relative(f['depth_exposure']),state=state)
                if state=='unknown' and outside is not None:
                    row['low_witness_fov']={'observed_hit':'some_outside_image',
                        'observed_clear':'all_in_image','unknown':'outside_grid'}[_classify(f,patch,outside)]
                observed.append(row)
            item['coverage_after_source']=dict(Counter(r['state'] for r in observed if r['at_s']>relative(stamp)))
            item['coverage_after_last_block']=dict(Counter(r['state'] for r in observed if r['at_s']>relative(last_at)))
            item['unknown_low_witness_fov']=dict(Counter(r['low_witness_fov'] for r in observed if 'low_witness_fov' in r))
            item['first_clear']=next((r for r in observed if r['state']=='observed_clear'),None)
            item['last_hit']=next((r for r in reversed(observed) if r['state']=='observed_hit'),None)
            item['source_overlapping_hit_cells']=[]
            if source:
                # Match only the source cells that geometrically overlap this
                # particular retained patch; not every point in the old frame.
                cell_codes=np.full(source['shape'],-1,np.int8)
                for cell in source['hit_cells']:
                    r,c=cell['cell']
                    cell_codes[r,c]=1
                    if _classify(source,patch,cell_codes)=='observed_hit':
                        item['source_overlapping_hit_cells'].append(cell)
                    cell_codes[r,c]=-1
            if timeline:
                item['coverage_timeline']=observed
        near=[dict(at_s=relative(n['sampled_at']),delta_ms=(n['sampled_at']-stamp)*1000,
                   close_pixels=n['close_pixels']) for e in events['near_field'] if (n:=e.get('near_field'))
              and abs(n['sampled_at']-stamp)<=.08]
        result.append(dict(source_cap=cap,camera_generation=g,source_s=relative(stamp),
            first_block_s=relative(first_at),last_block_s=relative(last_at),
            stages=dict(Counter(stage for _,_,_,stage in rows)),
            reported_blocker_cells=[list(rc) for rc in sorted({tuple(w.get('cell') or ()) for w,*_ in rows})],
            nearby_full_image_counts=near,source_trace_available=source is not None,
            source_near_hit_cells=source['near_hit_cells'] if source else None,
            source_hit_cells_omitted=source['hit_cells_omitted'] if source else None,
            traced_depth_frames=len(window),patches=list(patches.values())))
    return dict(run=str(run.resolve()),retained_sources=result,
        trace_summary=events['attue_contact_trace_summary'][-1] if events['attue_contact_trace_summary'] else None,
        event_log_dropped=sum(r['dropped'] for r in events['log_summary']),
        interpretation='Original CAP is the earliest recorded hit of the representative world patch, not its last hit. '
        'Unknown and untraced frames do not prove clearance. Full-image near counts do not identify the blocking pixels.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--source-cap',type=int)
    parser.add_argument('--camera-generation',type=int)
    parser.add_argument('--timeline',action='store_true',help='include per-frame patch evidence')
    args=parser.parse_args()
    try:
        print(json.dumps(audit(args.run,args.source_cap,args.camera_generation,timeline=args.timeline),
                         ensure_ascii=False,indent=2,allow_nan=False))
    except (OSError,ValueError,KeyError) as exc:
        parser.exit(2,f'cannot audit contact trace: {exc}\n')


if __name__=='__main__':
    main()