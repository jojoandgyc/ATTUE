"""Read archived CAPs through the real planner, navigation and paired-write guard.

Use PYTHONPATH to compare code versions. No device is opened. The full frame stream
was not saved. Each case is an independent same-pose opportunity, not a trajectory.
A ready Person is published after its actual input arrivals plus measured local
projection CPU time. This is a proxy for the unlogged frontend completion time.
"""
import argparse
from collections import deque
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS

import cv2
import numpy as np

from attue.live_control import Executor
from attue.live_handoff import pose_at
from attue.live_mapping import MappingResult
from attue.live_sensor import LiveSensorHub, Person, SensorBatch
from attue.live_session import Navigation, at_exposure
from attue.perception import camera_geometry, person_boxes_for, target_observation
from scripts.replay_gesture_handoff import Log


def read_jsonl(path):
    return [json.loads(s) for s in path.open()]


class RecordedFrontend:
    def __init__(self, old, ready, clock):
        self.old, self.ready, self.clock = old, ready, clock

    def poll(self):
        old, self.old = self.old, ()
        return SensorBatch((), tuple(old), (), ())

    def take_people(self):
        available = tuple(p for p in self.ready if p.published_s <= self.clock())
        self.ready = tuple(p for p in self.ready if p.published_s > self.clock())
        return available


class PairedMemoryMotor:
    def __init__(self, clock, transaction_s):
        self.clock, self.transaction_s = clock, transaction_s
        self.pair = (0, 0)
        self.commands = []
        self.guard = None

    def write(self, intent):
        if not intent.stop:
            self.guard(intent, pair_start=True)
        self.clock[0] += self.transaction_s / 2
        if not intent.stop:
            self.guard(intent)
        self.clock[0] += self.transaction_s / 2
        self.pair = (intent.left_rpm, intent.right_rpm)
        self.commands.append((self.clock[0], self.pair, intent.stop))
        return dict(acknowledged=True, source="paired_memory_motor", completed_at=self.clock[0])


def case(run, rows, scenes, cap, mode, legacy, source_cap=None):
    sys.path.insert(0, str(legacy))
    from continuous_follow.navigation_runtime import WheelModel, motion_since
    from continuous_follow.types import MotionIntent
    cfg = next(r for r in rows if r['event'] == 'attue_session_config')['config']
    controller = next(r['controller'] for r in rows if r['event'] == 'startup')
    original = next(r for r in rows if r['event'] == 'attue_plan' and r['cap'] == cap)
    view = next(r for r in rows if r['event'] == 'attue_control_view' and r['cap'] == cap)
    source_cap = source_cap if source_cap is not None else cap
    scene = scenes[source_cap]
    geometry_proxy = cap not in scenes
    new_target = next(r for r in rows if r['event'] == 'target' and r['target']['capture_id'] == source_cap)
    target_at = new_target['target']['captured_at']
    pairs = [r for r in rows if r['event'] == 'camera_registered_pair' and r.get('status') == 'published'
             and r['source_monotonic'] == target_at]
    depth_ready = pairs[0]['registered_published_monotonic']
    range_rows = [r for r in rows if r['event'] == 'range' and r['range']['capture_id'] == source_cap]
    range_row = range_rows[0] if range_rows and range_rows[0]['emitted_at'] <= original['plan_started'] else None
    path = run / 'scenes' / (scene['key'] + '-depth-mm.png')
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    target_observation(depth, camera_geometry(scene['binding'], depth.shape), cfg['mount'],
                       new_target, range_row['range'] if range_row else None)
    start = time.process_time()
    projection = target_observation(depth, camera_geometry(scene['binding'], depth.shape), cfg['mount'],
                                    new_target, range_row['range'] if range_row else None)
    projection_s = time.process_time() - start
    ready_s = max(depth_ready, new_target['emitted_at'], range_row['emitted_at'] if range_row else 0) + projection_s
    metric = Person(source_cap, scene['camera_generation'], scene['depth_exposure_s'], ready_s,
                   tuple(new_target['target'][k] for k in ('session_id','binding','track_id')),
                   tuple(projection['target_xy']) if projection['target_xy'] else None,
                   projection['target_status'], tuple(tuple(b) for b in person_boxes_for(new_target)),
                   new_target['emitted_at'], range_row['emitted_at'] if range_row else None)
    old_t = original['target_exposure']
    pose = tuple(original['pose'])
    wheel_rows = [(r['sampled_at'],r['left_rpm'],r['right_rpm'],True) for r in rows
                  if r['event']=='attue_feedback' and r['emitted_at'] <= original['plan_started']]
    model = WheelModel(**cfg['wheel_model'])
    old_pose = pose_at(old_t, scene['depth_exposure_s'], pose, wheel_rows, model, motion_since)
    if old_pose is None:
        return dict(cap=cap, mode=mode, unavailable='old exposure pose missing')
    dx,dy = np.asarray(original['target_odom'])-old_pose[:2]
    co,si = math.cos(old_pose[2]),math.sin(old_pose[2])
    old_xy = (co*dx+si*dy, -si*dx+co*dy)
    old = Person(original['person_cap'],1,old_t,max(original['detector_received'],original['range_received'] or 0),
                 tuple(original['owner']),old_xy,'logged_metric',(),original['detector_received'],original['range_received'])
    with np.load(run / 'scenes' / (scene['key']+'-cells.npz')) as pack:
        grid, static, dynamic = [pack[k].copy() for k in ('current','static','dynamic')]
    if geometry_proxy:
        grid.fill(0)
        static.fill(0)
        dynamic.fill(False)
    if mode == 'obstacle':
        col = math.floor((1.12-scene['origin'][0])/scene['resolution'])
        row = math.floor((0-scene['origin'][1])/scene['resolution'])
        grid[row-1:row+2,col-1:col+2] = 1
        static[row-1:row+2,col-1:col+2] = 1
    obs = MappingResult(cap,1,scene['epoch'],0,0,view['exposure'],view['exposure'],
                        view['published'],pose,pose,'tracking','recorded_same_exposure',80,0.,None,
                        grid,static,dynamic,origin=scene['origin'],resolution=scene['resolution'])
    snapshot_s = max(old.published_s, min(view['grid_finished'],metric.published_s-.00001))
    clock = [snapshot_s]
    hub = LiveSensorHub(cfg['mount'],lambda:clock[0])
    hub.operator(None)
    # Genuine detections in their original order, no pixels or identity invented.
    for r in rows:
        if r['event']=='target' and r['emitted_at']<=original['plan_started']:
            t=r['target'];clock[0]=r['emitted_at']
            hub.image(t['capture_id'],t['captured_at'],1,None)
            hub.target(t,r['candidates'],r.get('correction'),r.get('reacquire'))
    clock[0] = snapshot_s
    hub.infrared(None,clock[0])
    class TimedMapper:
        error = None
        def latest(self):
            clock[0] = original['plan_started']
            hub.infrared(None,clock[0])
            return obs
    log = Log()
    nav = Navigation(hub,cfg['mount'],log,run,mapper=TimedMapper(),graph=False,clock=lambda:clock[0],
                     wheel_model=model,motion_since=motion_since)
    nav.visual=obs;nav.epoch=(1,scene['epoch']);nav.epoch_start=-math.inf
    nav.frontend=RecordedFrontend((old,),(metric,),lambda:clock[0])
    nav.wheels.extend(wheel_rows[-48:])
    for r in rows:
        if r['event']=='attue_map' and r['epoch']==[1,scene['epoch']] and r['pose'] and r['published']<=original['plan_started']:
            nav.poses.append((r['exposure'],tuple(r['pose'])))
    nav.planner.warmup(obs.origin,obs.resolution)
    nav.step()
    plan = nav.route.plan if nav.route else None
    ticks = [r for r in rows if r['event']=='attue_tick' and r['t']>=original['plan_ready']]
    first=ticks[0]
    clock[0]=first['t']
    hub.infrared(None,clock[0])
    if mode == 'pause':
        hub.operator('gesture_paused')
    elif mode == 'lost':
        t=dict(new_target['target'],capture_id=99999,captured_at=clock[0],detected=False,
               status='searching',bbox=None,reason='no_real_detection',last_seen_at=target_at)
        hub.image(t['capture_id'],t['captured_at'],1,None)
        hub.target(t,[])
    durations=[]
    for r in rows:
        if r['event']=='attue_write' and r['emitted_at']<first['t']:
            receipt=r.get('receipt') or {};tx=receipt.get('transactions') or []
            if receipt.get('acknowledged') and tx:
                durations.append(receipt['completed_at']-tx[0]['started'])
    transaction_s=float(np.median(durations[-20:])) if durations else .06
    motor=PairedMemoryMotor(clock,transaction_s)
    ex=Executor(motor,model,NS(**controller),nav,log,threading.Event(),MotionIntent,motion_since,
                clock=lambda:clock[0],pilot_rpm=cfg['pilot_max_rpm'])
    ex.history.extend((r['sampled_at'],r['left_rpm'],r['right_rpm'],True) for r in rows
                      if r['event']=='attue_feedback' and r['emitted_at']<=clock[0] and clock[0]-r['sampled_at']<2.)
    motor.guard=ex.guard
    error=None
    try:ex.tick()
    except RuntimeError as exc:error=str(exc)
    tick=next(r for r in reversed(log.rows) if r['event']=='attue_tick')
    return dict(cap=cap,mode=mode,source_cap=source_cap,
                geometry='synthetic_clear_current_grid_no_saved_CAP' if geometry_proxy else 'same_CAP_saved_layers',
                field_person_cap=original['person_cap'],field_reason=original['reason'],
                picked_person_cap=next((r['person_cap'] for r in reversed(log.rows) if r['event']=='attue_plan'),None),
                proxy_metric_ready=ready_s,projection_cpu_ms=projection_s*1000,
                actual_plan_started=original['plan_started'],actual_next_tick=first['t'],
                actual_grid_finished=view['grid_finished'],actual_map_published=view['published'],
                proxy_metric_status=metric.status,plan=(plan.action,plan.reason) if plan else nav.reason,
                remaining_at_next_tick_ms=(plan.valid_until-first['t'])*1000 if plan else None,
                transaction_ms=transaction_s*1000,tick=tick,paired_writes=motor.commands,error=error)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--caps',type=int,nargs='+',default=[256,609,620,683])
    p.add_argument('--all-caps',action='store_true')
    p.add_argument('--source-cap',type=int,help='Use this archived target for unsaved current CAP; missing map is explicitly synthetic clear grid')
    p.add_argument('--modes',nargs='+',default=['actual_inputs','obstacle','pause','lost'])
    p.add_argument('--legacy',type=Path,default=Path('/home/topeet/Desktop/rk_car_runtime_module'))
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    rows=read_jsonl(args.run/'events.jsonl')
    scenes={r['cap']:r for r in read_jsonl(args.run/'scenes/index.jsonl')}
    if args.all_caps:
        on=next(r['emitted_at'] for r in rows if r['event']=='gesture_identity_confirmation' and r['accepted'])
        off=next(r['emitted_at'] for r in rows if r['event']=='gesture_command' and r['action']=='pause')
        plans={r['cap'] for r in rows if r['event']=='attue_plan' and on<=r['plan_ready']<off}
        targets={r['target']['capture_id'] for r in rows if r['event']=='target'}
        views={r['cap'] for r in rows if r['event']=='attue_control_view'}
        args.caps=sorted(plans & targets & views & scenes.keys())
    report=dict(physical_io=False,recording=args.run.name,
                method='Independent archived CAPs with actual predecision delay, input order and measured wheel reference; same replay for old/new code.',
                limits=['Person frontend completion time was not logged; availability is actual depth/detector/range arrival plus local projection CPU proxy.',
                        'Only archived same-CAP static/dynamic map is loaded; unseen intermediate depth cannot be reconstructed.',
                        'Paired-register timing is the median of preceding actual completed transactions; feedback is recorded and does not simulate candidate motion.',
                        'Obstacle, pause and loss cases are explicit interventions after the same recorded map/target inputs.'],
                cases=[case(args.run,rows,scenes,c,mode,args.legacy,args.source_cap) for c in args.caps
                       for mode in args.modes])
    text=json.dumps(report,indent=2,allow_nan=False)
    if args.output:args.output.write_text(text+'\n')
    print(text)

if __name__=='__main__':main()
