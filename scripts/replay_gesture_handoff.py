"""Replay a stationary ATTUE field archive through Navigation and Executor with a memory-only motor.

Usage on the analysis host: python3 -B -m scripts.replay_gesture_handoff RUN --output /tmp/result.json
This is a counterfactual command-at-the-stationary-pose probe; it cannot simulate the later camera
or wheel feedback after driving. No sensor, NPU, HAL or serial port is opened.
"""
import argparse
import copy
from collections import Counter, deque
from dataclasses import dataclass, field
import heapq
import json
import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from attue.live_control import Executor
from attue.live_mapping import MappingResult, ORIGIN
from attue.live_sensor import LiveSensorHub
from attue.live_session import Navigation
from attue.perception import GRID_SHAPE, RESOLUTION


@dataclass(order=True)
class Arrival:
    t: float
    order: int
    kind: str = field(compare=False)
    data: dict = field(compare=False)


def json_lines(path):
    with path.open(encoding='utf-8') as source:
        for line in source:
            yield json.loads(line)


def archive_events(run, scene_caps, depth_delay_ms=None):
    """Original arrivals or the later, defensible evidence that depth was available to the consumer."""
    events = []
    by_source, registered, first_use = {}, {}, {}
    observed = Counter()
    cfg = {}
    for n, r in enumerate(json_lines(run/'events.jsonl')):
        k = r['event']
        if k == 'attue_session_config':
            cfg.update(r)
        elif k == 'startup':
            cfg['controller'] = r['controller']
        elif k == 'attue_write':
            observed['writes'] += 1
            observed['nonzero_writes'] += bool(r['left_rpm'] or r['right_rpm'])
            receipt=r.get('receipt') or {}
            tx=receipt.get('transactions') or []
            if receipt.get('acknowledged') and tx and receipt.get('completed_at'):
                duration=receipt['completed_at']-tx[0]['started']
                if duration>0:
                    events.append(Arrival(r['emitted_at'],n,'observed_pair_duration',dict(duration=duration)))
        elif k == 'capture':
            key = int(r['camera_timing']['capture_generation']), r['captured_at']
            by_source[key] = r['capture_id'],r['camera_timing'].get('timestamp_source')
            events.append(Arrival(r['emitted_at'], n, k, dict(cap=r['capture_id'], key=key)))
            observed['captures'] += 1
        elif k == 'camera_registered_pair' and r.get('status') == 'published':
            key = r['capture_generation'],r['source_monotonic']
            registered[key] = n,r
        elif k == 'near_field':
            # This consumer has actually examined this precise registered depth frame.
            stamp = r['near_field']['sampled_at']
            first_use.setdefault(stamp, r['emitted_at'])
        elif k in ('gesture_identity_confirmation','gesture_command','attue_feedback','attue_tick',
                   'attue_map','range','target','shutdown','attue_feedback_rejected'):
            stamp = r['t'] if k=='attue_tick' else r['emitted_at']
            if k=='attue_tick':
                observed['ticks'] += 1
            if k == 'target':
                r = {key:r.get(key) for key in ('target','candidates','correction','reacquire')}
            events.append(Arrival(stamp,n,k,r))
    for key, (n,r) in registered.items():
        cap,domains = by_source.get(key,(None,None))
        if (key[0],cap) not in scene_caps or (depth_delay_ms is None and key[1] not in first_use):
            continue
        published = r['registered_published_monotonic']
        if depth_delay_ms is None:
            t = max(published,first_use[key[1]])
        else:
            if not math.isfinite(depth_delay_ms) or depth_delay_ms<0:
                raise ValueError('depth_delay_ms must be finite and nonnegative')
            t = published+depth_delay_ms*.001
        events.append(Arrival(t,n,'registered',dict(pair=r,cap=cap,key=key,domains=domains)))
    return sorted(events), cfg, observed


class Clock:
    def __init__(self, measured):
        self.now, self.measured, self.start = 0.,measured,None

    def __call__(self):
        return self.now + (time.perf_counter()-self.start if self.start is not None and self.measured else 0.)


class ArchiveMapper:
    """Releases original slow observations; unsaved grids cannot add unseen mapping evidence."""
    error = None

    def __init__(self, run, scenes):
        self.root, self.scenes, self.observation = run/'scenes',scenes,None

    def submit(self, packet):
        return True

    def latest(self):
        return self.observation

    def release(self, r, now):
        gen,ep = r['epoch']
        old = self.observation
        s = self.scenes.get((gen,r['cap']))
        if s is None and r['pose'] is not None and old and (gen,ep)==(old.camera_generation,old.epoch):
            return
        if s is not None:
            with np.load(self.root/(s['key']+'-cells.npz'), allow_pickle=False) as archive:
                grid, static, dynamic = (archive[k] for k in ('current','static','dynamic'))
        else:
            grid = static = np.full(GRID_SHAPE,-1,np.int8)
            dynamic = np.zeros(GRID_SHAPE,bool)
        self.observation = MappingResult(cap=r['cap'],camera_generation=gen,epoch=ep,
            color_device_us=0,depth_device_us=0,color_exposure_s=(s or {}).get('color_exposure_s',r['exposure']),
            depth_exposure_s=r['exposure'],published_at=now,pose=tuple(r['pose']) if s and r['pose'] else None,
            color_pose=None,quality=r['quality'],reason=r['reason'],inliers=r['inliers'],reprojection_px=None,
            imu_residual_deg=None,grid=grid,static=static,dynamic=dynamic,origin=ORIGIN,resolution=RESOLUTION)


class Log:
    def __init__(self):
        self.rows = []

    def emit(self, event, **data):
        if event in ('attue_tick','attue_write','attue_plan','attue_control_view','attue_stationary_start_rebound',
                     'attue_execution_admitted','attue_execution_finished'):
            self.rows.append(dict(event=event,**data))


class ReleasedState:
    """A worker's result becomes visible to the 20 Hz executor only on completion."""
    def __init__(self, hub):
        self.hub, self.route, self.reason = hub,None,'waiting_for_localization'
        self.confirmed = None
        self.publication = None

    def release(self, publication):
        self.publication = publication
        self.route, self.reason = publication.route, publication.reason

    def execution_read(self, now):
        if self.publication is None:
            return self.read(now)
        # Use production admission/identity checks on the completed worker
        # snapshot. In-progress Navigation mutations remain invisible.
        route, reason = self.publication.execution_read(now)
        if reason:
            return route, reason
        if self.confirmed is None or (route is not None and route.plan.target_id != self.confirmed):
            return None, 'gesture_identity_unconfirmed'
        return route, reason

    def validate_execution(self, route, now, pair, wheels, *, deceleration_rpm_s):
        if self.publication is None:
            return None
        return self.publication.validate_execution(route, now, pair, wheels,
                                                  deceleration_rpm_s=deceleration_rpm_s)

    def read(self, now):
        if self.route is None:
            return None, self.hub.interlock(now) or self.reason
        reason = self.hub.route_interlock(now, self.route.observation.camera_generation, self.route.plan)
        if reason:
            return None, reason
        if self.confirmed is None or self.route.plan.target_id != self.confirmed:
            return None, 'gesture_identity_unconfirmed'
        return self.route, reason or self.reason

    def feedback(self, row):
        self.hub.wheel(row,accepted=True)


class MemoryMotor:
    def __init__(self):
        self.sources = {}

    def remember_source(self, intent):
        route = self.executor.pending
        action = getattr(self.executor, 'pending_execution', None)
        if route is not None:
            self.sources[intent.sequence] = dict(map_stamp=route.plan.map_stamp,
                target_stamp=route.plan.target_stamp,source_expires=route.plan.valid_until,
                execution_id=action.execution_id if action else None,
                execution_admitted_at=action.admitted_at if action else None,
                execution_expires_at=action.expires_at if action else None)

    def write(self, intent):
        if not intent.stop:
            self.guard(intent,pair_start=True)
            self.guard(intent)
            self.remember_source(intent)
        return {'acknowledged':True,'source':'memory_only'}

    def feedback(self):
        return self.row


class PendingWrite(Exception):
    """A modeled pair proposal whose completion has not occurred on the replay clock yet."""
    def __init__(self,intent,route,action):
        self.intent,self.route,self.action=intent,route,action


class TimedMemoryMotor(MemoryMotor):
    def write(self,intent):
        if not intent.stop:
            self.guard(intent,pair_start=True)
        raise PendingWrite(intent,self.executor.pending,getattr(self.executor,'pending_execution',None))


class TimedFrontend:
    """Expose outputs of the real independent frontend workers only at their simulated completion."""
    def __init__(self, hub, mount, log, clock, wheel_model=None):
        from attue.live_frontend import LiveFrontend
        self.real=LiveFrontend(hub,mount,log,clock,wheel_model=wheel_model)
        self.hub=hub
        self.busy={'grid':False,'people':False}
        self.ready_frames=deque(maxlen=12)
        self.ready_people={}
        self.costs={'grid':[],'people':[],'people_metric':[]}

    def flags(self):
        return [('grid',self.hub.frame_ready.is_set()),('people',self.hub.people_ready.is_set())]

    def compute(self,kind):
        if kind=='grid':
            self.real._grid()
            produced=tuple(self.real.frames)
            self.real.frames.clear()
        else:
            self.real._people()
            produced=tuple(self.real.people.values())
            self.real.people.clear()
        return produced

    def finish(self,kind,outputs):
        if kind=='grid':
            self.ready_frames.extend(outputs)
        else:
            self.ready_people.update(((p.camera_generation,p.cap),p) for p in outputs)
        self.busy[kind]=False

    def take_people(self):
        people=tuple(self.ready_people.values())
        self.ready_people.clear()
        return people

    def poll(self):
        from attue.live_sensor import SensorBatch
        f,p=tuple(self.ready_frames),tuple(self.ready_people.values())
        self.ready_frames.clear()
        self.ready_people.clear()
        return SensorBatch(f,p,*self.hub.take_motion())


# These original executor reasons occur only after the IR gate passed on that exact tick.
# No per-pin IR stream was saved. Unrecognized reasons cannot certify IR.
IR_PASSED = {'waiting_for_metric_target','stale_or_future_observation','localization_restarting',
             'target_stale','identity_unconfirmed','no_observed_sweep','no_viable_sweep',
             'no_current_depth_evidence','distance_band',
             'waiting_for_bound_target','waiting_for_localization','route_expired','following_distance',
             'route_write_deadline','waiting_for_visual_anchor','wheel_history_gap','straight','arc_left',
             'arc_right','reverse','pivot_left','pivot_right','continuing_checked_pair',
             'new_observation_requires_route',
             'search_left','search_right','search_angle_complete','search_sweep_blocked'}


def replay(run, legacy_root, *, measured=True, depth_delay_ms=None,split=False,extra_ms=0.,timed_writes=False,reference_wheels=False,stationary_prefix=False):
    sys.path.insert(0,str(legacy_root))
    from continuous_follow.navigation_runtime import WheelModel,motion_since
    from continuous_follow.types import MotionIntent
    scenes = {(s['camera_generation'],s['cap']):s for s in json_lines(run/'scenes/index.jsonl')}
    rows,cfg,observed = archive_events(run,scenes,depth_delay_ms)
    if stationary_prefix:
        stop_at=next((a.t for a in rows if a.kind=='attue_feedback' and (a.data['left_rpm'] or a.data['right_rpm'])),math.inf)
        rows=[a for a in rows if a.t<stop_at]
    if not reference_wheels and (observed['nonzero_writes'] or any(a.data['left_rpm'] or a.data['right_rpm'] for a in rows if a.kind=='attue_feedback')):
        raise ValueError('This fixed-pose counterfactual requires stationary recorded commands and feedback.')
    c = cfg['config']
    clock = Clock(measured)
    mount,model = c['mount'],WheelModel(**c['wheel_model'])
    hub = LiveSensorHub(mount,clock)
    mapper = ArchiveMapper(run,scenes)
    if not math.isfinite(extra_ms) or extra_ms<0:
        raise ValueError('invalid additional dispatch time')
    log,state,motor = Log(),ReleasedState(hub),TimedMemoryMotor() if timed_writes else MemoryMotor()
    nav = Navigation(hub,mount,log,run,mapper=mapper,graph=False,clock=clock,
                     start_clear_m=cfg['operator_checked_start_clear_m'],wheel_model=model,motion_since=motion_since)
    nav.planner.warmup(ORIGIN,RESOLUTION)
    frontend=TimedFrontend(hub,mount,log,clock,model) if split else None
    nav.frontend=frontend
    executor = Executor(motor,model,SimpleNamespace(**cfg['controller']),state,log,threading.Event(),
                        MotionIntent,motion_since,clock=clock,pilot_rpm=c['pilot_max_rpm'],
                        motion_attempted=nav.motion_attempted)
    class ReferencePairCancelled(RuntimeError):
        pass
    if reference_wheels:
        executor.cancel_error = ReferencePairCancelled
    motor.guard = executor.guard
    motor.executor = executor
    hub.operator('gesture_waiting')
    frames,active_worker_ms = {},[]
    written_plan = {}
    durations=deque(maxlen=20)
    pending=None
    completed=Counter()
    confirmed_at = math.inf
    input_counts = Counter()
    queue = list(rows)
    heapq.heapify(queue)
    last_tick = max(a.t for a in rows if a.kind=='attue_tick')
    serial = max(a.order for a in rows)+1

    def push(t,k,data):
        nonlocal serial
        serial += 1
        heapq.heappush(queue,Arrival(t,serial,k,data))

    push(rows[0].t,'run_worker',{})
    while queue:
        a = heapq.heappop(queue)
        if a.t > last_tick:
            break
        clock.now = a.t
        r,k = a.data,a.kind
        if k=='front_start':
            kind=r['kind']
            clock.start=time.perf_counter()
            outputs=frontend.compute(kind)
            finish=clock()
            elapsed=time.perf_counter()-clock.start
            clock.start=None
            if outputs:
                frontend.costs[kind].append(1000*elapsed)
                if kind=='people' and any(p.xy is not None for p in outputs):
                    frontend.costs['people_metric'].append(1000*elapsed)
            push(finish,'front_done',dict(kind=kind,outputs=outputs))
        elif k=='front_done':
            frontend.finish(r['kind'],r['outputs'])
        elif k == 'run_worker':
            before = len(log.rows)
            clock.start = time.perf_counter()
            nav.step()
            finish = clock()
            if len(log.rows)>before:
                active_worker_ms.append((time.perf_counter()-clock.start)*1000)
            clock.start = None
            publication = copy.copy(nav)
            publication.lock = threading.Lock()
            push(finish,'release_worker',dict(publication=publication))
        elif k == 'release_worker':
            state.release(r['publication'])
            push(a.t+.005,'run_worker',{})
        elif k == 'capture':
            gen,stamp = r['key']
            cap = r['cap']
            scene = scenes.get((gen,cap))
            # Non-archived frames keep their real identity/authority history, but have no pixels to plan with.
            image = None
            if scene:
                image = cv2.imread(str(mapper.root/(scene['key']+'-gray.png')),cv2.IMREAD_GRAYSCALE)
                if image is None: raise ValueError('archived gray unavailable for '+scene['key'])
                hub.calibration(scene['binding'])
            hub.image(cap,stamp,gen,image)
        elif k == 'registered':
            gen,stamp = r['key']
            cap,pair = r['cap'],r['pair']
            scene = scenes[(gen,cap)]
            image = cv2.imread(str(mapper.root/(scene['key']+'-depth-mm.png')),cv2.IMREAD_UNCHANGED)
            if image is None or image.dtype!=np.uint16:
                raise ValueError('no uint16 registered depth for '+scene['key'])
            # The snapshot index stores the exact paired exposure clocks accepted by the real sensor hub.
            timing = dict(pair,color_capture_monotonic=scene['color_exposure_s'],
                          depth_capture_monotonic=scene['depth_exposure_s'],
                          timestamp_source=r['domains'])
            note = hub.depth(stamp,gen,image,timing)
            if note:
                input_counts[note['decision']] += 1
            frames[cap] = a.t
            input_counts['archived_registered_pairs'] += 1
        elif k == 'attue_map':
            mapper.release(r,a.t)
        elif k == 'target':
            hub.target(r['target'],r['candidates'],r['correction'],r['reacquire'])
        elif k == 'range':
            hub.range(r['range'])
        elif k == 'attue_feedback':
            motor.row = dict(timestamp=r['sampled_at'],left_rpm=r['left_rpm'],right_rpm=r['right_rpm'])
            executor.feedback()
            input_counts['feedback'] += 1
        elif k == 'attue_feedback_rejected':
            raise ValueError('capture has feedback barrier; add explicit rejection replay before interpreting it')
        elif k == 'gesture_command':
            state.confirmed = None
            hub.operator('gesture_identity_unconfirmed' if r['action']=='resume' else 'gesture_paused')
        elif k == 'gesture_identity_confirmation':
            state.confirmed = tuple(r['owner']) if r['accepted'] else None
            if state.confirmed:
                confirmed_at = min(confirmed_at,a.t)
            hub.operator(None if state.confirmed else 'gesture_identity_unconfirmed')
        elif k=='observed_pair_duration':
            durations.append(r['duration'])
        elif k=='write_done':
            intent,route,action=pending
            pending=None
            executor.pending=route
            executor.pending_execution=action
            try:
                if not intent.stop:
                    executor.guard(intent)
            except RuntimeError:
                completed['revoked_before_assumed_pair_completion']+=1
                executor.last_pair=None
            else:
                executor.last_pair,executor.last_write=(intent.left_rpm,intent.right_rpm),a.t
                if not intent.stop:
                    motor.remember_source(intent)
                completed['assumed_stop' if intent.stop else 'assumed_nonzero']+=1
                log.emit('attue_write',sequence=intent.sequence,left_rpm=intent.left_rpm,right_rpm=intent.right_rpm,
                         receipt=dict(acknowledged=False,source='elapsed_FIELD_STOP_timing_assumption',time=a.t))
            finally:
                executor.pending=executor.pending_execution=None
        elif k == 'attue_tick':
            if r['reason'] in IR_PASSED:
                hub.infrared(None,a.t)
            elif str(r['reason']).startswith('ir_'):
                hub.infrared(r['reason'],a.t)
            if pending is not None:
                executor.sequence+=1
                log.emit('attue_tick',sequence=executor.sequence,t=a.t,cap=None,left_rpm=0,right_rpm=0,
                         reason='simulated_pair_in_flight')
            else:
                try:
                    executor.tick()
                except ReferencePairCancelled as exc:
                    if not reference_wheels:
                        raise
                    executor.history.clear()
                    executor.last_pair=(0,0)
                    executor.last_write=a.t
                    executor.not_before=a.t
                    nav.invalidate_wheels(a.t)
                    log.emit('attue_write',sequence=executor.sequence,left_rpm=0,right_rpm=0,
                             receipt=dict(acknowledged=False,source='cancel_stop_memory_model',reason=str(exc)))
                except PendingWrite as proposal:
                    # Use only preceding real completions; bootstrap the first STOP conservatively.
                    cost=float(np.median(durations)) if durations else .060
                    pending=proposal.intent,proposal.route,proposal.action
                    push(a.t+cost,'write_done',{})
            if log.rows[-1].get('event') in ('attue_write','attue_tick') and (
                    log.rows[-1].get('left_rpm') or log.rows[-1].get('right_rpm')):
                source=motor.sources.get(executor.sequence)
                action=getattr(executor,'execution',None)
                if source is None and action is not None:
                    source=dict(map_stamp=action.route.plan.map_stamp,target_stamp=action.route.plan.target_stamp)
                if source is not None:
                    written_plan[executor.sequence]=(source['map_stamp'],source['target_stamp'])
        elif k == 'shutdown':
            hub.stop('shutdown')
        if frontend:
            for job,available in frontend.flags():
                if available and not frontend.busy[job]:
                    frontend.busy[job]=True
                    push(a.t+extra_ms*.001,'front_start',dict(kind=job))

    ticks = [r for r in log.rows if r['event']=='attue_tick']
    writes = [r for r in log.rows if r['event']=='attue_write']
    plans = [r for r in log.rows if r['event']=='attue_plan']
    range_archive = {a.data['range']['capture_id']:(a.t,a.data['range'].get('distance_m'))
                     for a in rows if a.kind=='range' and a.data['range'].get('longitudinal_qualified')}
    by_seq = {r['sequence']:r for r in ticks}
    nonzero = [dict(t=by_seq[r['sequence']]['t'],cap=by_seq[r['sequence']]['cap'],
                    map_stamp=motor.sources[r['sequence']]['map_stamp'],target_stamp=motor.sources[r['sequence']]['target_stamp'],
                    sequence=r['sequence'],rpm=[r['left_rpm'],r['right_rpm']],
                    **{k:v for k,v in motor.sources[r['sequence']].items()
                       if k not in ('map_stamp','target_stamp')})
               for r in writes if r['left_rpm'] or r['right_rpm']]
    def details(r):
        pose = r['pose']
        ca,sa = math.cos(pose[2]),math.sin(pose[2])
        cam = (pose[0]+ca*mount['camera_x_m']-sa*mount['camera_y_m'],
               pose[1]+sa*mount['camera_x_m']+ca*mount['camera_y_m'])
        reference=range_archive.get(r['person_cap'])
        target_distance=math.dist(cam,r['target_odom']) if r['target_odom'] is not None else None
        return dict(r,camera_target_m=target_distance,depth_seen=frames.get(r['cap']),
                    person_depth_seen=frames.get(r['person_cap']), archived_scalar_reference=reference)
    plans = [details(r) for r in plans]
    return dict(run=run.name, timing='analysis_host_measured' if measured else 'ideal_zero_worker_cost',
        split_frontend=split,extra_frontend_dispatch_ms=extra_ms,
        frontend_work_ms=({k:[float(v) for v in np.percentile(s,[50,95])] for k,s in frontend.costs.items() if s}
                          if frontend else None),
        write_model=('previous_field_completed_transaction_median' if timed_writes else 'instant_memory_ack'),
        recorded_wheel_reference=reference_wheels,stationary_prefix=stationary_prefix,
        reference_limit='Recorded feedback and poses are external fixed evidence. Candidate commands do not generate subsequent camera or physical motion.',
        assumed_pair_completions=dict(completed) if timed_writes else None,
        depth_handoff='observed_downstream_near_field' if depth_delay_ms is None else 'modelled_after_registered_publication',
        modelled_depth_delay_ms=depth_delay_ms,
        limits=['Only archived RGB-D CAPs; original per-pin IR was not saved. IR gates reconstructed on original control ticks.',
                'Late slow observations available at original event emission; unseen grids cannot contribute space.',
                'No hardware. The memory sink models either immediate or delayed completion. No real nonzero ACK is available.',
                'After the first simulated nonzero write, later commands describe independent stationary opportunities, not a driving trajectory.',
                'Measured worker times include only replay code on this host; omitted sensor, serial and board contention prohibit a live latency claim.'],
        original=dict(observed), inputs=dict(input_counts), confirmed_at=None if math.isinf(confirmed_at) else confirmed_at,
        nonidle_worker_calls=len(active_worker_ms),
        control_view_or_plan_worker_ms_p50_p95=[float(v) for v in np.percentile(active_worker_ms,[50,95])] if active_worker_ms else None,
        tick_count=len(ticks), simulated_writes=len(writes), preconfirmation_nonzero=sum(r['t']<confirmed_at for r in nonzero),
        control_ticks=[dict(sequence=t['sequence'],t=t['t'],cap=t['cap'],left_rpm=t['left_rpm'],right_rpm=t['right_rpm'],
                            reason=t['reason'],plan_stamps=written_plan.get(t['sequence'])) for t in ticks],
        nonzero_writes=nonzero, tick_reasons=dict(Counter(r['reason'] for r in ticks)), plans=plans,
        execution_admissions=[r for r in log.rows if r['event']=='attue_execution_admitted'],
        execution_finishes=[r for r in log.rows if r['event']=='attue_execution_finished'],
        stationary_start_rebounds=[r for r in log.rows if r['event']=='attue_stationary_start_rebound'],
        cap193_ticks=[r for r in ticks if r['cap']==193],
        original_cap193=[r.data for r in rows if r.kind=='attue_tick' and r.data.get('cap')==193])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    ap.add_argument('--legacy-root',type=Path,default=Path.home()/'Desktop/rk_car_runtime_module')
    ap.add_argument('--timing',choices=['measured','ideal'],default='measured')
    ap.add_argument('--split-frontend',action='store_true')
    ap.add_argument('--reference-wheels',action='store_true',help='Compare command opportunities against recorded external wheel history, not a simulated new trajectory')
    ap.add_argument('--stationary-prefix',action='store_true',help='Truncate strictly before the first measured nonzero wheel sample')
    ap.add_argument('--timed-writes',action='store_true',help='Consume preceding field STOP write durations; no instant assumed ACK')
    ap.add_argument('--extra-ms',type=float,default=0.,help='Modeled worker dispatch delay on each split-perception lane')
    ap.add_argument('--depth-delay-ms',type=float,default=None,
                    help='Sensitivity mode: hypothetical hub arrival delay after actual registered publication. Default uses logged first downstream depth use.')
    ap.add_argument('--output',type=Path,required=True)
    args = ap.parse_args()
    result = replay(args.run,args.legacy_root,measured=args.timing=='measured',depth_delay_ms=args.depth_delay_ms,
                    split=args.split_frontend,extra_ms=args.extra_ms,timed_writes=args.timed_writes,
                    reference_wheels=args.reference_wheels,stationary_prefix=args.stationary_prefix)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('nonzero_writes','plans','cap193_ticks','original_cap193','control_ticks')},
                     ensure_ascii=False))
    print('Simulated nonzero writes:', len(result['nonzero_writes']), 'first:',result['nonzero_writes'][:1])


if __name__=='__main__':
    main()
