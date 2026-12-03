#!/usr/bin/env python3
"""Read-only occupancy/exploration audit on seven original 11:18 field cases.

This is an offline geometric probe, not a replay of live identity authorization,
SLAM loop closures, wheel execution or physical route clearance. Real archived
current depth cells and canonical same-epoch poses build the map. Local probes
keep the real cells but conditionally assume a fresh loss heartbeat; where an
actual heartbeat is absent that assumption is explicitly reported.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from attue.exploration_runtime import ExplorationWaypoint
from attue.history_map import HistoryMap
from attue.live_mapping import ORIGIN
from attue.live_planner import LivePlanner
from attue.planner import Grid,Pose,body_box
from attue.swept_geometry import MEASURED_BODY,_corners,_convex_hull,_intersects


CAPS=(196,555,824,940,1219,1481,1556)
DEFAULT_RUN=Path('/home/topeet/Desktop/ATTUE/runs/run_20261123_111804_11b61d84')
DEFAULT_DIRECTOR=Path('/tmp/attue-director-exploration-esyl_x8f/exploration_route.py')


def code_counts(cells):
    return dict(unknown=int((cells==-1).sum()),free=int((cells==0).sum()),
                occupied=int((cells==1).sum()),total=int(cells.size))


def downsample_full_coverage(cells):
    """10-cm cells: any measured hit wins; free requires all four 5-cm cells."""
    if cells.shape[0]%2 or cells.shape[1]%2:
        raise ValueError('expected even archived 5-cm grid dimensions')
    blocks=cells.reshape(cells.shape[0]//2,2,cells.shape[1]//2,2)
    return np.where((blocks==1).any(axis=(1,3)),1,
                    np.where((blocks==0).all(axis=(1,3)),0,-1)).astype(np.int8)


def contacts(cells,origin,resolution,pose):
    grid=Grid.from_cells(cells,resolution)
    local=Pose(pose[0]-origin[0],pose[1]-origin[1],pose[2])
    by_kind=Counter()
    examples={}
    for kind,row,col in grid.box_contacts(*body_box(local,MEASURED_BODY)):
        by_kind[kind]+=1
        examples.setdefault(kind,[])
        if len(examples[kind])<8:
            examples[kind].append([int(row),int(col)])
    return dict(counts=dict(by_kind),examples=examples)


def body_mask(shape,origin,resolution):
    rr,cc=np.indices(shape)
    x0=origin[0]+cc*resolution;y0=origin[1]+rr*resolution
    hull=_convex_hull(_corners(Pose(0.,0.,0.),MEASURED_BODY))
    return _intersects(hull,0.,x0,x0+resolution,y0,y0+resolution,True)


def load_selector(path):
    spec=importlib.util.spec_from_file_location('attue_director_exploration_audit',path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module.select_route


def waypoint_toward(pose,target,length=.60):
    dx,dy=target[0]-pose[0],target[1]-pose[1]
    distance=math.hypot(dx,dy)
    if distance<1e-9:
        return pose[0]+length*math.cos(pose[2]),pose[1]+length*math.sin(pose[2])
    return pose[0]+dx/distance*min(length,distance),pose[1]+dy/distance*min(length,distance)


def audit(run,director_source):
    events=[json.loads(line) for line in (run/'events.jsonl').read_text().splitlines()]
    maps={r['cap']:r for r in events if r.get('event')=='attue_map'
          and r.get('quality')=='tracking' and r.get('pose') is not None}
    views={}
    for r in events:
        if r.get('event')=='attue_control_view':
            views.setdefault(r['cap'],r)
    plans=[r for r in events if r.get('event')=='attue_plan'
           and r.get('target_odom') and r.get('owner')]
    people=[r['target'] for r in events if r.get('event')=='target']
    by_stamp={r['captured_at']:r for r in people}
    select_route=load_selector(director_source)
    history=HistoryMap(.10,30.,12.,conservative_free=True)
    results=[]
    epoch_updates=0
    for cap,source in sorted(maps.items(),key=lambda item:item[1]['exposure']):
        archive=run/'scenes'/f'{source["epoch"][0]}-{cap}-cells.npz'
        if not archive.is_file():
            continue
        epoch=tuple(source['epoch']);stamp=float(source['exposure']);pose=tuple(source['pose'])
        if history.epoch!=epoch:
            epoch_updates=0
        with np.load(archive,allow_pickle=False) as pack:
            current=pack['current'].copy();static=pack['static'].copy();dynamic=pack['dynamic'].copy()
        # Match ExplorationWorker: people are excluded from persistent history,
        # but remain in the independent dynamic layer used by local planning.
        observed=np.where(dynamic,-1,current).astype(np.int8)
        coarse=downsample_full_coverage(observed)
        history.update(stamp,pose,coarse,ORIGIN,epoch)
        epoch_updates+=1
        if cap not in CAPS:
            continue
        view=views.get(cap)
        if view is not None and tuple(view.get('epoch',()))!=epoch:
            raise ValueError('source control-view epoch disagrees with canonical map')
        local_pose=pose if view is None else tuple(view['pose'])
        anchors=[p for p in plans if p['cap'] in maps and tuple(maps[p['cap']]['epoch'])==epoch
                 and p['target_exposure']<stamp]
        anchor=max(anchors,key=lambda p:p['target_exposure']) if anchors else None
        if anchor is None:
            target_xy=(pose[0]+2.*math.cos(pose[2]),pose[1]+2.*math.sin(pose[2]))
            target_source='synthetic forward direction FOR GEOMETRY ONLY; no same-epoch metric target exists'
            actual_negative=[p for p in people if not p.get('detected') and p['captured_at']<=stamp]
            neg=actual_negative[-1] if actual_negative else None
            if neg is None:
                raise ValueError('missing both original target and real negative event')
            identity=tuple(neg[k] for k in ('session_id','binding','track_id'))
            anchor_stamp=float(neg['last_seen_at']);anchor_cap=None
        else:
            target_xy=tuple(anchor['target_odom']);target_source='original attue_plan target_odom, same original epoch'
            identity=tuple(anchor['owner']);anchor_stamp=float(anchor['target_exposure'])
            original_person=by_stamp.get(anchor_stamp,{})
            anchor_cap=original_person.get('capture_id',anchor.get('person_cap'))
        side=history.side
        world_origin=(pose[0]-side*.10/2,pose[1]-side*.10/2)
        world=history.view(stamp,(0.,0.,0.),(side,side),world_origin)
        world.setflags(write=False)
        checksum=hashlib.sha256(world.tobytes()).hexdigest()
        options={}
        for known in (False,True):
            started=time.perf_counter()
            route=select_route(world,world_origin,.10,pose,target_xy,MEASURED_BODY,
                               known_current_body=known)
            options['known_body' if known else 'default']=dict(asdict(route),
                diagnostic_elapsed_ms=(time.perf_counter()-started)*1000.)
        if hashlib.sha256(world.tobytes()).hexdigest()!=checksum:
            raise AssertionError('selector modified source occupancy')
        # Conditional geometry probes: no actor is authorized by these records.
        point=waypoint_toward(local_pose,target_xy)
        negative=[p for p in people if p.get('detected') is False and p['captured_at']<=stamp
                  and tuple(p.get(k) for k in ('session_id','binding','track_id'))==identity
                  and p.get('last_seen_at')==anchor_stamp and 0<=stamp-p['captured_at']<.35]
        real_loss=negative[-1] if negative else None
        loss_stamp=float(real_loss['captured_at']) if real_loss else stamp
        heartbeat='original negative detector event' if real_loss else 'HYPOTHETICAL fresh negative detector event at depth exposure'
        nav=ExplorationWaypoint(identity,(anchor_cap,anchor_stamp),anchor_stamp,loss_stamp,
            anchor_stamp+30.,('geometry_audit',cap),point,'local_probe')
        local_results={}
        for clock_name,now in (('fresh_depth_probe',stamp+.001),
                               ('original_earliest_view_delivery',float(view['published']) if view else source['published'])):
            planner=LivePlanner()
            local=planner.plan(static,dynamic,origin=ORIGIN,resolution=.05,
                pose_odom=local_pose,cap=cap,epoch=epoch,map_stamp=stamp,
                target_odom=point,target_id=identity,target_stamp=anchor_stamp,
                now=now,target_epoch=epoch,current_grid=current,navigation=nav)
            blocker=local.blocker
            if blocker is not None:
                _,row,col=blocker
                blocker=dict(kind=blocker[0],row=int(row),col=int(col),
                    current=int(current[row,col]),static=int(static[row,col]),dynamic=bool(dynamic[row,col]))
            local_results[clock_name]=dict(action=local.action,reason=local.reason,
                distance_m=local.distance_m,angle_rad=local.angle_rad,
                source_age_ms=(now-stamp)*1000.,source_valid_until=local.valid_until,
                handoff_fresh=now<local.valid_until,blocker=blocker)
        mask=body_mask(current.shape,ORIGIN,.05)
        body_counts=code_counts(current[mask])
        body_counts['dynamic']=int((dynamic&mask).sum())
        results.append(dict(cap=cap,requested_cap=cap,substitution=False,epoch=list(epoch),
            source_stamp=stamp,archive=str(archive),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
            canonical_pose=list(pose),canonical_pose_source='original attue_map',
            same_epoch_history_updates=epoch_updates,current_counts=code_counts(current),
            current_full_body_counts=body_counts,current_full_body_contacts=contacts(current,ORIGIN,.05,(0.,0.,0.)),
            global_counts=code_counts(world),global_full_body_contacts=contacts(world,world_origin,.10,pose),
            history_resolution_m=.10,history_ttl_s=30.,global_snapshot_sha256=checksum,
            global_selector=options,target_xy=list(target_xy),target_source=target_source,
            target_anchor_stamp=anchor_stamp,target_anchor_cap=anchor_cap,
            target_metric_frame_verified=anchor is not None,loss_heartbeat_source=heartbeat,
            actual_loss_cap=None if real_loss is None else real_loss['capture_id'],
            local_waypoint=list(point),local_pose=list(local_pose),
            local_pose_source='original earliest attue_control_view' if view else 'original attue_map',
            local_probes=local_results,
            live_motion_authorized=False))
    if sorted(r['cap'] for r in results)!=sorted(CAPS):
        raise ValueError('missing one or more exact requested archived cases')
    return dict(schema_version=1,hardware_opened=False,run=str(run),cases=results,
        source_policy='original current only; dynamic people excluded from history; no unknown-to-free filling; separate original epochs',
        global_policy='conservative 2x2 full-area 5cm-to-10cm bins, then conservative HistoryMap; map correction identity in original odom epoch',
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       (director_source,ROOT/'attue/history_map.py',ROOT/'attue/live_planner.py')},
        limitations=['Offline retrospective geometry audit, not closed-loop wheel/path test.',
                     'No original global SLAM/map-frame loop correction was reconstructed; epochs are never joined.',
                     'Local fresh probes conditionally assume a loss heartbeat where none was recorded; they grant no motion authority.',
                     'CAP1219 has no same-epoch original target metric; its forward direction is an explicitly synthetic geometry probe.',
                     'A start_blocked result and measured overlap are retained as failures, never filled away.'],
        summary=dict(default_statuses=dict(Counter(r['global_selector']['default']['status'] for r in results)),
                     known_body_statuses=dict(Counter(r['global_selector']['known_body']['status'] for r in results)),
                     local_fresh_actions=dict(Counter(r['local_probes']['fresh_depth_probe']['action'] for r in results)),
                     local_original_delivery_reasons=dict(Counter(r['local_probes']['original_earliest_view_delivery']['reason'] for r in results))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--director-source',type=Path,default=DEFAULT_DIRECTOR)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.run,args.director_source)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result['summary'],ensure_ascii=False))
    for row in result['cases']:
        print(row['cap'],row['global_full_body_contacts']['counts'],
              row['local_probes']['fresh_depth_probe'])


if __name__=='__main__':
    main()
