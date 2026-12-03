"""Same original CAPs/ticks through Navigation.read, Executor and paired memory writes.

No hardware. Read original saved RGB-D, actual detector/range arrivals, actual
ready-grid timestamps, and sampled wheel feedback. Unsaved maps are omitted,
not replaced. Each tick is a conditional command opportunity at the original
physical pose; a candidate command does not create its later physical feedback.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS

import cv2
import numpy as np

from attue.live_control import Executor, Route
from attue.live_mapping import MappingInput, MappingResult, prepare_current
from attue.live_planner import LocalPlan
from attue.live_sensor import LiveSensorHub, Person
from attue.live_session import Navigation
from attue.perception import camera_geometry, person_boxes_for, target_observation
from scripts.field_metric_handoff import PairedMemoryMotor, read_jsonl
from scripts.replay_gesture_handoff import Log


class Ready:
    def __init__(self, packet, people):
        self.packet, self.people = packet, tuple(people)
    def peek_ready(self):
        return self.packet, self.people


def execute(run,rows,scenes,sequence,source_cap,mode,legacy):
    sys.path.insert(0,str(legacy))
    from continuous_follow.navigation_runtime import WheelModel,motion_since
    from continuous_follow.types import MotionIntent
    config=next(r for r in rows if r['event']=='attue_session_config')['config']
    controller=next(r['controller'] for r in rows if r['event']=='startup')
    field_tick=next(r for r in rows if r['event']=='attue_tick' and r['sequence']==sequence)
    now=field_tick['t']
    views={r['cap']:r for r in rows if r['event']=='attue_control_view' and r['cap'] in scenes}
    # Choose only the last complete, genuinely selected route from this epoch.
    # Later routes without stored pixels are unknown to this sparse replay.
    candidates=[r for r in rows if r['event']=='attue_plan' and r['action'] in ('straight','arc_left','arc_right','reverse')
                and r['cap'] in scenes and r['cap'] in views and r['plan_ready']<=now]
    if not candidates:
        return dict(sequence=sequence,source_cap=source_cap,mode=mode,unavailable='no earlier complete selected route')
    original=candidates[-1]
    base_scene=scenes[original['cap']]
    current_scene=scenes[source_cap]
    view=views[source_cap]
    if (view['grid_finished']>now or base_scene['epoch']!=current_scene['epoch']):
        return dict(sequence=sequence,source_cap=source_cap,mode=mode,unavailable='source not yet ready or foreign epoch')
    target=next(r for r in rows if r['event']=='target' and r['target']['capture_id']==source_cap)
    if target['emitted_at']>now:
        return dict(sequence=sequence,source_cap=source_cap,mode=mode,unavailable='target not yet published')
    source_t=target['target']['captured_at']
    pair=next(r for r in rows if r['event']=='camera_registered_pair' and r.get('status')=='published' and r['source_monotonic']==source_t)
    depth=cv2.imread(str(run/'scenes'/(current_scene['key']+'-depth-mm.png')),cv2.IMREAD_UNCHANGED)
    geom=camera_geometry(current_scene['binding'],depth.shape)
    range_row=next((r for r in rows if r['event']=='range' and r['range']['capture_id']==source_cap and r['emitted_at']<=now),None)
    alternatives=[]
    for ref in (None,range_row):
        if ref is None and alternatives:continue
        target_observation(depth,geom,config['mount'],target,ref['range'] if ref else None)
        cpu=time.process_time()
        result=target_observation(depth,geom,config['mount'],target,ref['range'] if ref else None)
        cpu=time.process_time()-cpu
        ready=max(target['emitted_at'],pair['registered_published_monotonic'],ref['emitted_at'] if ref else 0)+cpu
        if result['target_xy'] is not None and ready<=now:
            alternatives.append((ready,result,ref,cpu))
    if not alternatives:
        return dict(sequence=sequence,source_cap=source_cap,mode=mode,unavailable='metric source not ready/valid')
    ready,result,ref,cpu=min(alternatives,key=lambda a:a[0])
    identity=tuple(target['target'][k] for k in ('session_id','binding','track_id'))
    person=Person(source_cap,1,current_scene['depth_exposure_s'],ready,identity,tuple(result['target_xy']),
                  result['target_status'],tuple(tuple(b) for b in person_boxes_for(target)),
                  target['emitted_at'],ref['emitted_at'] if ref else None)
    mask_source=next((r for r in reversed(rows) if r['event']=='target' and r['emitted_at']<=view['grid_started']
                      and r['target']['captured_at']<=current_scene['color_exposure_s']
                      and current_scene['color_exposure_s']-r['target']['captured_at']<=.25),None)
    packet=MappingInput(source_cap,1,pair['color_device_us'],pair['depth_device_us'],current_scene['color_exposure_s'],
                        current_scene['depth_exposure_s'],None,depth,current_scene['binding'],
                        tuple(tuple(b) for b in person_boxes_for(mask_source)) if mask_source else None,
                        hub_ready_s=view['hub_ready'],grid_started_s=view['grid_started'],grid_finished_s=view['grid_finished'])
    layers=prepare_current(packet,config['mount'])
    if mode=='obstacle':
        g,st,dy,bg=layers
        g=g.copy();st=st.copy();col=math.floor((1.12-base_scene['origin'][0])/base_scene['resolution']);row=math.floor(-base_scene['origin'][1]/base_scene['resolution'])
        g[row-1:row+2,col-1:col+2]=1;st[row-1:row+2,col-1:col+2]=1
        layers=g,st,dy,bg
    from dataclasses import replace
    packet=replace(packet,prepared_layers=layers)
    with np.load(run/'scenes'/(base_scene['key']+'-cells.npz')) as pack:
        grid,static,dynamic=[pack[k] for k in ('current','static','dynamic')]
    obs=MappingResult(original['cap'],1,base_scene['epoch'],0,0,base_scene['color_exposure_s'],original['map_exposure'],
                      original['map_published'],tuple(original['pose']),tuple(original['pose']),'tracking','recorded',80,0.,None,
                      grid,static,dynamic,origin=tuple(base_scene['origin']),resolution=base_scene['resolution'])
    plan=LocalPlan(original['action'],original['distance_m'],original['angle_rad'],tuple(tuple(p) for p in original['path_odom']),
                   original['cap'],(1,base_scene['epoch']),original['map_exposure'],original['target_exposure'],tuple(original['owner']),
                   original['expires'],tuple(original['pose']),original['reason'],decision_stamp=original['plan_started'])
    cells=static.copy();cells[(grid==1)|dynamic]=1
    route=Route(plan,obs,cells)
    clock=[now];hub=LiveSensorHub(config['mount'],lambda:clock[0]);hub.operator(None)
    for row in rows:
        if row['event']=='target' and row['emitted_at']<=now:
            t=row['target'];clock[0]=row['emitted_at'];hub.image(t['capture_id'],t['captured_at'],1,None)
            hub.target(t,row['candidates'],row.get('correction'),row.get('reacquire'))
    clock[0]=now;hub.infrared(None,now)
    if mode=='pause':hub.operator('gesture_paused')
    if mode=='lost':
        t=dict(target['target'],capture_id=99999,captured_at=now,detected=False,status='searching',bbox=None,
               reason='no_real_detection',last_seen_at=target['target']['captured_at'])
        hub.image(t['capture_id'],t['captured_at'],1,None);hub.target(t,[])
    if mode=='IR':hub.infrared('front_ir',now)
    model=WheelModel(**config['wheel_model']);log=Log()
    nav=Navigation(hub,config['mount'],log,run,mapper=NS(latest=lambda:obs,error=None),graph=False,
                   clock=lambda:clock[0],wheel_model=model,motion_since=motion_since)
    nav.epoch=(1,base_scene['epoch']);nav._publish(route)
    nav.frontend=Ready(packet,[person])
    wheels=[(r['sampled_at'],r['left_rpm'],r['right_rpm'],True) for r in rows if r['event']=='attue_feedback'
            and r['emitted_at']<=now and now-r['sampled_at']<2.]
    nav.wheels.extend(wheels)
    if hasattr(nav,'control_wheels'):nav.control_wheels.extend(wheels)
    durations=[]
    for r in rows:
        if r['event']=='attue_write' and r['emitted_at']<now:
            receipt=r.get('receipt') or {};tx=receipt.get('transactions') or []
            if receipt.get('acknowledged') and tx:durations.append(receipt['completed_at']-tx[0]['started'])
    tx_s=float(np.median(durations[-20:]))
    motor=PairedMemoryMotor(clock,tx_s)
    ex=Executor(motor,model,NS(**controller),nav,log,threading.Event(),MotionIntent,motion_since,
                clock=lambda:clock[0],pilot_rpm=config['pilot_max_rpm'])
    ex.history.extend(wheels);motor.guard=ex.guard
    error=None
    try:ex.tick()
    except RuntimeError as e:error=str(e)
    tick=next(r for r in reversed(log.rows) if r['event']=='attue_tick')
    refreshed=nav.read(now)[0]
    return dict(sequence=sequence,actual_tick_reason=field_tick['reason'],mode=mode,source_cap=source_cap,
                complete_base_cap=original['cap'],map_ready=view['grid_finished'],metric_ready_proxy=ready,
                metric_cpu_ms=cpu*1000,metric_status=person.status,current_exposure=packet.depth_exposure_s,
                original_tick=now,selected_cap=refreshed.plan.cap if refreshed else None,
                selected_target_exposure=refreshed.plan.target_stamp if refreshed else None,
                selected_reason=refreshed.plan.reason if refreshed else None,transaction_ms=tx_s*1000,
                tick=tick,paired_writes=motor.commands,error=error)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--legacy',type=Path,default=Path('/home/topeet/Desktop/rk_car_runtime_module'))
    p.add_argument('--output',type=Path);args=p.parse_args()
    rows=read_jsonl(args.run/'events.jsonl');scenes={r['cap']:r for r in read_jsonl(args.run/'scenes/index.jsonl')}
    report=dict(physical_io=False,run=args.run.name,limits=[
        'Sparse saved route cache. Newer unsaved routes and intervening depth grids are omitted.',
        'Fresh metric readiness is actual arrivals plus measured local CPU proxy; frontend completion was unlogged.',
        'Recorded wheel feedback is external pose evidence and does not simulate future movement after candidate commands.',
        'IR clear on actual known-clear field ticks; obstacle/pause/loss/IR cases are labeled interventions.'],
        cases=[execute(args.run,rows,scenes,t,c,mode,args.legacy) for t,c in [(228,346),(379,589),(391,609)]
               for mode in ['actual_inputs','obstacle','pause','lost','IR']])
    text=json.dumps(report,indent=2,allow_nan=False)
    if args.output:args.output.write_text(text+'\n')
    print(text)
if __name__=='__main__':main()
