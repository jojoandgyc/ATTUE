"""Sparse actual-chronology control replay with paired writes and original wheel reference.

Use the identical script with PYTHONPATH selecting old or candidate application.
Recorded camera geometry is never repeated or copied to a different exposure.
Missing current images/route maps remain missing. Candidate commands are only
opportunities at the recorded reference trajectory, not a new physical rollout.
"""
import argparse
from collections import Counter
from dataclasses import replace
import heapq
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


def jsonl(path):
    return [json.loads(s) for s in path.open()]


def episodes(ticks):
    groups=[];active=[]
    for t in ticks:
        if t['left_rpm'] or t['right_rpm']:
            active.append(t)
        elif active:
            groups.append(active);active=[]
    if active:groups.append(active)
    return [dict(start=g[0]['t'],end=g[-1]['t'],span_ms=1000*(g[-1]['t']-g[0]['t']),
                 ticks=len(g),caps=list(dict.fromkeys(r['cap'] for r in g))) for g in groups]


class Log:
    def __init__(self):self.rows=[]
    def emit(self,event,**fields):self.rows.append(dict(event=event,**fields))


class Ready:
    def __init__(self):self.packet=None;self.people={}
    def peek_ready(self):return self.packet,tuple(self.people.values())


def inputs(run,rows,scenes,config):
    targets={r['target']['capture_id']:r for r in rows if r['event']=='target'}
    ranges={r['range']['capture_id']:r for r in rows if r['event']=='range'}
    views={r['cap']:r for r in rows if r['event']=='attue_control_view'}
    pairs={r['source_monotonic']:r for r in rows if r['event']=='camera_registered_pair' and r.get('status')=='published'}
    output=[];packets={};metrics=0
    for cap,s in scenes.items():
        view=views.get(cap)
        if not view:continue
        depth=cv2.imread(str(run/'scenes'/(s['key']+'-depth-mm.png')),cv2.IMREAD_UNCHANGED)
        pair=pairs.get(s['color_exposure_s'])
        if pair is None:
            pair=next((r for r in pairs.values() if abs(r['source_monotonic']-s['color_exposure_s'])<.004),None)
        if pair is None:continue
        mask=next((r for r in reversed(rows) if r['event']=='target' and r['emitted_at']<=view['grid_started']
                   and r['target']['captured_at']<=s['color_exposure_s'] and s['color_exposure_s']-r['target']['captured_at']<=.25),None)
        packet=MappingInput(cap,s['camera_generation'],pair['color_device_us'],pair['depth_device_us'],s['color_exposure_s'],
                            s['depth_exposure_s'],None,depth,s['binding'],
                            tuple(tuple(b) for b in person_boxes_for(mask)) if mask else None,
                            hub_ready_s=view['hub_ready'],grid_started_s=view['grid_started'],grid_finished_s=view['grid_finished'])
        packet=replace(packet,prepared_layers=prepare_current(packet,config['mount']))
        packets[cap]=packet
        output.append((view['grid_finished'],'ready_packet',packet))
        target=targets.get(cap)
        if target is None:continue
        geom=camera_geometry(s['binding'],depth.shape)
        for ref in (None,ranges.get(cap)):
            if ref is None and target['target'].get('detected') is not True:continue
            target_observation(depth,geom,config['mount'],target,ref['range'] if ref else None)
            started=time.process_time()
            result=target_observation(depth,geom,config['mount'],target,ref['range'] if ref else None)
            elapsed=time.process_time()-started
            arrival=max(target['emitted_at'],pair['registered_published_monotonic'],ref['emitted_at'] if ref else 0)+elapsed
            ident=tuple(target['target'][k] for k in ('session_id','binding','track_id'))
            person=Person(cap,s['camera_generation'],s['depth_exposure_s'],arrival,ident,
                          tuple(result['target_xy']) if result['target_xy'] is not None else None,result['target_status'],
                          tuple(tuple(b) for b in person_boxes_for(target)),target['emitted_at'],ref['emitted_at'] if ref else None)
            output.append((arrival,'ready_person',person));metrics+=1
    return output,packets,metrics


def make_route(run,record,scenes):
    cap=record['cap'];scene=scenes.get(cap)
    if scene is None:
        if record['action']!='hold':return None
        # A recorded hold reason has no executable geometry. Unknown buffers
        # allow representing the real invalidation without inventing a route.
        grid=np.full((160,150),-1,np.int8);static=grid.copy();dynamic=np.zeros_like(grid,bool)
        origin=(-2.,-4.);resolution=.05
        generation=1
        epoch=0
    else:
        with np.load(run/'scenes'/(scene['key']+'-cells.npz')) as pack:
            grid,static,dynamic=[pack[k] for k in ('current','static','dynamic')]
        generation,epoch=scene['camera_generation'],scene['epoch'];origin=tuple(scene['origin']);resolution=scene['resolution']
    pose=tuple(record['pose'])
    # The caller replaces the hold's epoch with the currently observed epoch.
    obs=MappingResult(cap,generation,epoch,0,0,record['map_exposure'],record['map_exposure'],record['map_published'],
        pose,pose,'tracking','recorded',80,0.,None,grid,static,dynamic,origin=origin,resolution=resolution)
    plan=LocalPlan(record['action'],record['distance_m'],record['angle_rad'],tuple(tuple(p) for p in record['path_odom']),
        cap,(generation,epoch),record['map_exposure'],record['target_exposure'],tuple(record['owner']),record['expires'],pose,
        record['reason'],decision_stamp=record.get('plan_started',record['plan_ready']),search_anchor=None)
    cells=static.copy();cells[(grid==1)|dynamic]=1
    return Route(plan,obs,cells)


def replay(run,legacy):
    sys.path.insert(0,str(legacy))
    from continuous_follow.navigation_runtime import WheelModel,motion_since
    from continuous_follow.types import MotionIntent
    rows=jsonl(run/'events.jsonl');scenes={r['cap']:r for r in jsonl(run/'scenes/index.jsonl')}
    config=next(r['config'] for r in rows if r['event']=='attue_session_config')
    controller=next(r['controller'] for r in rows if r['event']=='startup')
    ready_events,packets,metric_count=inputs(run,rows,scenes,config)
    on=next(r['emitted_at'] for r in rows if r['event']=='gesture_identity_confirmation' and r['accepted'])
    off=next(r['emitted_at'] for r in rows if r['event']=='gesture_command' and r['action']=='pause')
    clock=[0.];hub=LiveSensorHub(config['mount'],lambda:clock[0]);hub.operator('gesture_waiting')
    log=Log();model=WheelModel(**config['wheel_model'])
    nav=Navigation(hub,config['mount'],log,run,mapper=NS(latest=lambda:None,error=None),graph=False,
                   clock=lambda:clock[0],wheel_model=model,motion_since=motion_since)
    cache=Ready();nav.frontend=cache
    queue=[];seq=0
    def push(t,kind,data):
        nonlocal seq
        seq+=1;heapq.heappush(queue,(t,seq,kind,data))
    for t,k,d in ready_events:push(t,k,d)
    ticks=[]
    for r in rows:
        k=r['event']
        if k=='attue_tick':ticks.append(r)
        elif k in ('capture','target','range','attue_map','attue_plan','attue_feedback','gesture_command','gesture_identity_confirmation','attue_write'):
            push(r.get('plan_ready',r['emitted_at']),k,r)
    durations=[];cancelled=[];row_counts=Counter();current_epoch=None
    def advance(until):
        nonlocal current_epoch
        while queue and queue[0][0]<=until:
            stamp,_,kind,row=heapq.heappop(queue);clock[0]=stamp;row_counts[kind]+=1
            if kind=='capture':hub.image(row['capture_id'],row['captured_at'],int(row['camera_timing']['capture_generation']),None)
            elif kind=='target':hub.target(row['target'],row['candidates'],row.get('correction'),row.get('reacquire'))
            elif kind=='range':hub.range(row['range'])
            elif kind=='ready_packet':
                if cache.packet is None or (row.camera_generation,row.cap)>(cache.packet.camera_generation,cache.packet.cap):cache.packet=row
            elif kind=='ready_person':cache.people[(row.camera_generation,row.cap)]=row
            elif kind=='attue_map':
                epoch=tuple(row['epoch'])
                if epoch!=current_epoch or row['pose'] is None:
                    nav.epoch=epoch;nav._publish(None,'localization_restarting');current_epoch=epoch
                elif nav.reason=='localization_restarting':nav.reason=None
                nav.wheel_agrees=True
            elif kind=='attue_plan':
                route=make_route(run,row,scenes)
                if route is not None:
                    if row['cap'] not in scenes:
                        ep=current_epoch or (1,0)
                        route=Route(replace(route.plan,epoch=ep),replace(route.observation,camera_generation=ep[0],epoch=ep[1]),route.cells)
                    nav._publish(route)
                else:row_counts['unavailable_route_pixels']+=1
            elif kind=='attue_feedback':
                motor.row=dict(timestamp=row['sampled_at'],left_rpm=row['left_rpm'],right_rpm=row['right_rpm'])
                ex.feedback()
                nav.wheels.append((row['sampled_at'],row['left_rpm'],row['right_rpm'],True))
            elif kind=='gesture_command':hub.operator('gesture_identity_unconfirmed' if row['action']=='resume' else 'gesture_paused')
            elif kind=='gesture_identity_confirmation':hub.operator(None if row['accepted'] else 'gesture_identity_unconfirmed')
            elif kind=='attue_write':
                receipt=row.get('receipt') or {};tx=receipt.get('transactions') or []
                if receipt.get('acknowledged') and tx:durations.append(receipt['completed_at']-tx[0]['started'])
        clock[0]=until
    class Motor:
        def __init__(self):self.row=None;self.pair=(0,0);self.commands=[]
        def feedback(self):return self.row
        def write(self,intent):
            if not intent.stop:ex.guard(intent,pair_start=True)
            tx=float(np.median(durations[-20:])) if durations else .06
            advance(clock[0]+tx/2)
            if not intent.stop:ex.guard(intent)
            advance(clock[0]+tx/2)
            self.pair=(intent.left_rpm,intent.right_rpm)
            self.commands.append(dict(t=clock[0],source='paired_memory_only',pair=self.pair,stop=intent.stop))
            return dict(acknowledged=True,source='paired_memory_only',completed_at=clock[0])
    motor=Motor();ex=Executor(motor,model,NS(**controller),nav,log,threading.Event(),MotionIntent,motion_since,
                              clock=lambda:clock[0],pilot_rpm=config['pilot_max_rpm'])
    class Withdrawn(RuntimeError):pass
    ex.cancel_error=Withdrawn
    results=[]
    clear_reasons={'straight','arc_left','arc_right','reverse','pivot_left','pivot_right','route_expired','route_write_deadline','stale_or_future_observation','target_stale','waiting_for_metric_target','waiting_for_visual_anchor','localization_restarting','following_distance','continuing_checked_pair','wheel_history_gap','wheel_vision_disagreement','segment_complete','gesture_identity_unconfirmed'}
    for field in ticks:
        t=field['t']
        if t<clock[0]:
            results.append(dict(t=t,sequence=field['sequence'],cap=None,left_rpm=0,right_rpm=0,reason='paired_write_in_flight'))
            continue
        advance(t)
        if field['reason'] in clear_reasons:hub.infrared(None,t)
        elif str(field['reason']).startswith('ir_'):hub.infrared(field['reason'],t)
        if field['reason']=='wheel_vision_disagreement':nav.wheel_agrees=False
        before=len(log.rows)
        try:ex.tick()
        except Withdrawn as e:
            cancelled.append(dict(t=t,reason=str(e)));motor.pair=(0,0);ex.last_pair=(0,0);ex.last_write=clock[0]
            nav.invalidate_wheels(clock[0]);ex.history.clear();ex.not_before=clock[0]
        new=[r for r in log.rows[before:] if r['event']=='attue_tick']
        if new:results.append(dict(new[-1],sequence=field['sequence']))
    active=[r for r in results if on<=r['t']<off];groups=episodes(active)
    first=next((r for r in active if r['left_rpm'] or r['right_rpm']),None)
    original_ticks=[r for r in rows if r['event']=='attue_tick' and on<=r['t']<off]
    original_groups=episodes(original_ticks)
    return dict(physical_io=False,recording=run.name,
                original_active_nonzero_ticks=sum(bool(r['left_rpm'] or r['right_rpm']) for r in original_ticks),
                original_longest_nonzero_ms=max((g['span_ms'] for g in original_groups),default=0),
                method='Original chronological inputs, actual raw grid-ready clocks, independent cached metric CPU proxy, actual wheel sample/read arrivals and original irregular 20Hz ticks; paired writes consume preceding actual transaction medians.',
                limitations=['174/1473 RGB-D files saved; omitted route/depth sources are never recreated.',
                    'Metric frontend completion time is unlogged; use actual detector/range/depth arrivals plus measured projection CPU proxy.',
                    'A candidate command does not generate later camera or wheel feedback; recorded wheel reference is external.',
                    'Current packets keep their real exposure time and naturally expire. No missing frame is repeated under a new CAP.',
                    'No per-pin IR log. Actual known-clear ticks reconstruct clear input; unrecognized states stay unknown.',
                    'Reported command episodes are conditional opportunities, not simulated physical travel.'],
                inputs=dict(row_counts),metric_events=metric_count,complete_packets=len(packets),active_tick_count=len(active),
                active_nonzero_ticks=sum(bool(r['left_rpm'] or r['right_rpm']) for r in active),first_nonzero=first,
                longest_nonzero_ms=max((g['span_ms'] for g in groups),default=0),episodes=groups,
                active_tick_reasons=dict(Counter(r['reason'] for r in active)),cancelled=cancelled,
                proposed_pair_writes=motor.commands,ticks=results)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--legacy',type=Path,default=Path('/home/topeet/Desktop/rk_car_runtime_module'))
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    result=replay(args.run,args.legacy);args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('proposed_pair_writes','ticks','episodes')},indent=2))
if __name__=='__main__':main()
