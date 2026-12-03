"""Hardware-free, real-time replay of recorded planning outputs through production execution.

This is NOT a perception/VIO replay and NOT a rendered closed-loop simulation.
Only original saved cell layers supply collision evidence. All actual capture
metadata (opaque image=None tokens), target/range and gesture callbacks preserve
recorded IDs, source clocks and arrivals. Recorded LocalPlans are published at
original plan_ready (+ one common clock offset), never at a fabricated exposure.
A ramp motor supplies nonzero simulated feedback. The recorded environment and
plans are not rerendered for that new simulated trajectory.
"""
import argparse
import bisect
import collections
import contextlib
from dataclasses import asdict, fields
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
from replay_action_lifecycle import RampMotor, _segments, _shift_clocks, load_recording


def load_plans(run, first=138, last=1148):
    base = load_recording(run, first, last, 'sparse')
    grouped = collections.defaultdict(list)
    for line in (run / 'events.jsonl').open():
        row = json.loads(line)
        grouped[row['event']].append(row)
    start, end = base['start'], base['end']
    maps = sorted(grouped['attue_map'], key=lambda q: q['emitted_at'])
    map_times = [q['emitted_at'] for q in maps]
    scene_caps = base['scenes']
    plans = []
    for row in grouped['attue_plan']:
        if not start <= row['plan_ready'] < end or row['cap'] not in scene_caps:
            continue
        scene = scene_caps[row['cap']]
        if not (run / 'scenes' / (scene['key'] + '-cells.npz')).is_file():
            continue
        index = bisect.bisect_right(map_times, row['plan_ready']) - 1
        epoch = tuple(maps[index]['epoch']) if index >= 0 else (scene['camera_generation'], scene['epoch'])
        plans.append(dict(row=row, epoch=epoch, index=len(plans)))
    raw_times = {}
    for row in grouped['attue_map']:
        if row['cap'] in scene_caps:
            raw_times[row['cap']] = min(raw_times.get(row['cap'], float('inf')), row['published'])
    for item in plans:
        row = item['row']
        raw_times[row['cap']] = min(raw_times.get(row['cap'], float('inf')), row['map_published'])
    queue = []
    for row in grouped['capture']:
        queue.append((row['emitted_at'], 'capture', row))
    for kind in ('target', 'range', 'gesture_command', 'gesture_identity_confirmation', 'attue_map'):
        for row in grouped[kind]:
            queue.append((row['emitted_at'], kind, row))
    for cap, stamp in raw_times.items():
        if first <= cap <= last:
            queue.append((stamp, 'saved_cells', dict(cap=cap)))
    for item in plans:
        queue.append((item['row']['plan_ready'], 'plan', item))
    duration = end - start
    for i in range(int(duration / .05) + 1):
        queue.append((start + i * .05, 'ir', {}))
    queue = sorted((q for q in queue if start <= q[0] < end), key=lambda q: q[0])
    pairs = {q['source_monotonic']: q for q in grouped['camera_registered_pair'] if q['status'] == 'published'}
    before = [q for q in maps if q['emitted_at'] < start]
    fresh = [q for q in plans if max(q['row']['map_exposure'], q['row']['target_exposure']) <= q['row']['plan_ready'] < q['row']['expires']]
    summary = dict(plan_count=len(plans), nonhold_count=sum(q['row']['action'] != 'hold' for q in plans),
        fresh_at_recorded_plan_ready=len(fresh), fresh_nonhold_at_recorded_plan_ready=sum(q['row']['action'] != 'hold' for q in fresh),
        plan_publication_policy='recorded plan_ready, no source-time refresh',
        plan_emit_delay_ms=dict(minimum=min((q['row']['emitted_at']-q['row']['plan_ready'])*1000 for q in plans),
            maximum=max((q['row']['emitted_at']-q['row']['plan_ready'])*1000 for q in plans)),
        queued_inputs=dict(collections.Counter(k for _, k, _ in queue)),
        cap_window_saved_sources=base['coverage'])
    return base, grouped, plans, pairs, queue, before[-1] if before else None, summary


def run_clear_ir(hub, stop, start, duration, *, clock=time.monotonic, emit=lambda *a, **k: None):
    """Independent simulated 20 Hz sensor, publishing actual sampling instants.

    Overdue samples are not replayed with invented timestamps. After a delay,
    emit one real sample and resume at the next original phase boundary.
    """
    period = .05
    due, end = start, start+duration
    while not stop.is_set() and clock() < end:
        if stop.wait(max(0., due-clock())):
            return
        now = clock()
        if stop.is_set() or now >= end:
            return
        hub.infrared(None, now)
        emit('replay_simulated_ir', sampled_at=now, scheduled_at=due, lateness_ms=(now-due)*1000)
        due += period
        if due <= now:
            due += period * (int((now-due)/period)+1)


def run(args):
    import numpy as np
    import attue.live_board as board
    from attue.live_control import Executor, Route
    from attue.live_frontend import LiveFrontend
    from attue.live_mapping import MappingInput, MappingResult
    from attue.live_planner import LocalPlan
    from attue.live_sensor import LiveSensorHub
    from attue.live_session import Navigation
    try:
        from attue.latest_raw import PreparedGrid
    except ImportError:
        PreparedGrid = None
    sys.path.insert(0, str(args.legacy))
    from continuous_follow.navigation_runtime import WheelModel, motion_since
    from continuous_follow.types import MotionIntent

    base, grouped, plans, pairs, queue, preceding_map, coverage = load_plans(args.run, args.first, args.last)
    duration, origin_time = base['end']-base['start'], base['start']
    if duration > 35.:
        raise ValueError('real-time source window exceeds 35 seconds')
    if args.describe_only:
        return dict(hardware_opened=False, duration_s=duration, coverage=coverage)
    layers = {}
    for cap in {q['row']['cap'] for q in plans} | {q['cap'] for _, k, q in queue if k == 'saved_cells'}:
        scene = base['scenes'][cap]
        with np.load(args.run / 'scenes' / (scene['key']+'-cells.npz'), allow_pickle=False) as archive:
            layer = tuple(archive[k].copy() for k in ('current', 'static', 'dynamic'))
        if layer[0].dtype != np.int8 or layer[1].dtype != np.int8 or layer[2].dtype != np.bool_ or len({q.shape for q in layer}) != 1:
            raise ValueError('invalid recorded cell layers')
        for q in layer:
            q.setflags(write=False)
        layers[cap] = layer
    events = []
    class Log:
        def emit(self, kind, **data):
            events.append(dict(observed_at=time.monotonic(), event=kind, **data))
    log, stop = Log(), threading.Event()
    settings = base['session']['config']
    model, mount = WheelModel(**settings['wheel_model']), settings['mount']
    hub = LiveSensorHub(mount)
    hub.calibration(base['scenes'][min(base['scenes'])]['binding'])
    hub.operator('gesture_waiting')
    model_kwargs = dict(wheel_model=model) if 'wheel_model' in inspect.signature(LiveFrontend).parameters else {}
    frontend = LiveFrontend(hub, mount, log, **model_kwargs)  # cache only; no sensor/worker threads
    plan_meta = {}
    errors, delivered, lateness = [], collections.Counter(), collections.defaultdict(list)
    modules = Path(board.__file__).parent
    before_hash = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in modules.glob('*.py')}
    def source(route):
        if route is None:
            return None
        p = route.plan
        info = plan_meta.get(id(p), {})
        return dict(original_plan_index=info.get('index'), cap=p.cap,
            original_plan_ready=info.get('plan_ready'), map_stamp=p.map_stamp,
            target_stamp=p.target_stamp, source_expires=p.valid_until,
            accepted_at=getattr(route, 'accepted_at', None), action=p.action,
            distance_m=p.distance_m, angle_rad=p.angle_rad, epoch=p.epoch)
    def action_source(executor):
        action = getattr(executor, 'pending_execution', None) or getattr(executor, 'execution', None)
        return None if action is None else dict(execution_id=action.execution_id,
            admitted_at=action.admitted_at, expires_at=action.expires_at,
            consumed_distance=action.consumed_distance, consumed_angle=action.consumed_angle)
    class TracedMotor(RampMotor):
        def write(self, intent):
            issued = dict(sequence=intent.sequence, cap=intent.capture_id, issued_at=intent.issued_at,
                expires_at=intent.expires_at, left_rpm=intent.left_rpm, right_rpm=intent.right_rpm,
                stop=intent.stop, reason=intent.reason)
            log.emit('replay_wire_begin', intent=issued, source=source(self.executor.pending), execution=action_source(self.executor))
            try:
                receipt = super().write(intent)
            except Exception as exc:
                log.emit('replay_wire_cancelled', intent=issued, error=repr(exc), execution=action_source(self.executor))
                raise
            log.emit('replay_wire_ack', intent=issued, receipt=receipt, source=source(self.executor.pending),
                execution=action_source(self.executor), actual_rpm=list(self.actual))
            return receipt
    motor = TracedMotor(args.pair_ms/1000, args.actuator_accel_rpm_s, args.actuator_decel_rpm_s)
    class Cancelled(Exception):
        pass
    class FeedbackError(Exception):
        pass
    scope = getattr(board, 'observation_thread_scheduling', contextlib.nullcontext)
    with tempfile.TemporaryDirectory(prefix='attue-recorded-plan-execution-') as scratch, scope():
        nav = Navigation(hub, mount, log, scratch, mapper=None, graph=False,
            start_clear_m=base['session']['operator_checked_start_clear_m'], wheel_model=model, motion_since=motion_since)
        nav.frontend = frontend
        if preceding_map is not None:
            nav.epoch = tuple(preceding_map['epoch'])
        executor = Executor(motor, model, SimpleNamespace(**base['controller']), nav, log, stop,
            MotionIntent, motion_since, motion_attempted=nav.motion_attempted)
        executor.cancel_error = Cancelled
        motor.executor = executor
        def guard(intent, **kw):
            stage = 'pair_start' if kw.get('pair_start') else 'second_wheel'
            log.emit('replay_guard_enter', stage=stage, sequence=intent.sequence,
                source=source(executor.pending), execution=action_source(executor))
            try:
                answer = executor.guard(intent, **kw)
            except Exception as exc:
                log.emit('replay_guard_rejected', stage=stage, sequence=intent.sequence, error=repr(exc))
                raise
            log.emit('replay_guard_passed', stage=stage, sequence=intent.sequence,
                source=source(executor.pending), execution=action_source(executor))
            return answer
        motor.guard = guard
        for method in ('read', 'execution_read'):
            original = getattr(nav, method, None)
            if original is None:
                continue
            def traced(now, _method=method, _original=original):
                route, reason = _original(now)
                log.emit('replay_nav_consumed', method=_method, consumed_at=time.monotonic(),
                    source=source(route), reason=reason)
                return route, reason
            setattr(nav, method, traced)
        # All saved-cell preparation happens before the replay clock starts.
        # These are post-map archive layers, not new raw depth: feeding their
        # static history through ContactRetention again would duplicate evidence
        # and block the independent recorded callback schedule.
        t0 = time.monotonic()+1.
        offset = t0-origin_time
        prepared_snapshots = {}
        for stamp, kind, row in queue:
            if kind != 'saved_cells':
                continue
            cap = row['cap']
            scene = base['scenes'][cap]
            capture = base['caps'][cap]
            pair = pairs[capture['captured_at']]
            grid, static, dynamic = layers[cap]
            packet = MappingInput(cap,scene['camera_generation'],pair['color_device_us'],pair['depth_device_us'],
                scene['color_exposure_s']+offset,scene['depth_exposure_s']+offset,None,None,scene['binding'],
                prepared_layers=(grid,static,dynamic,np.empty((0,3))),
                hub_ready_s=stamp+offset,grid_started_s=stamp+offset,grid_finished_s=stamp+offset)
            control = PreparedGrid(packet) if PreparedGrid is not None else None
            prepared_snapshots[cap] = packet,control,int(((grid==1)|(static==1)|dynamic).sum())
        if time.monotonic() >= t0-.1:
            raise RuntimeError('saved-cell preloading exceeded the explicit replay setup window')
        def writer_main():
            try:
                if not stop.wait(max(0., t0-time.monotonic())):
                    board.clocked_loop(executor, SimpleNamespace(hub=hub, done=threading.Event()), stop,
                        SimpleNamespace(cancel=Cancelled, feedback=FeedbackError), log, duration=duration)
            except Exception as exc:
                errors.append(repr(exc))
                stop.set()
        writer = threading.Thread(target=writer_main, name='attue-recorded-plan-production-writer')
        def ir_main():
            def emit_ir(kind, **data):
                delivered['ir'] += 1
                lateness['ir'].append(data['lateness_ms'])
                log.emit(kind, **data)
            try:
                run_clear_ir(hub, stop, t0, duration, emit=emit_ir)
            except Exception as exc:
                errors.append('IR simulator: '+repr(exc))
                stop.set()
        ir_thread = threading.Thread(target=ir_main, name='attue-replay-independent-clear-ir')
        ir_thread.start()
        writer.start()
        try:
            for stamp, kind, row in queue:
                if kind == 'ir':
                    continue  # phase/coverage metadata only; the independent sensor owns actual samples
                if stop.wait(max(0., stamp+offset-time.monotonic())):
                    break
                now = time.monotonic()
                delivered[kind] += 1
                lateness[kind].append((now-stamp-offset)*1000)
                if kind == 'capture':
                    gen = int(row['camera_timing']['capture_generation'])
                    hub.image(row['capture_id'], row['captured_at']+offset, gen, None)
                elif kind == 'target':
                    hub.target(_shift_clocks(row['target'], offset), _shift_clocks(row['candidates'], offset),
                        _shift_clocks(row.get('correction'), offset), _shift_clocks(row.get('reacquire'), offset))
                elif kind == 'range':
                    value = _shift_clocks(row['range'], offset)
                    value['roi_timestamp'] += offset
                    hub.range(value)
                elif kind == 'gesture_command':
                    hub.operator('gesture_paused' if row['action']=='pause' else 'gesture_identity_unconfirmed')
                    log.emit('replay_original_gesture', action=row['action'], recorded_at=stamp, delivered_at=now)
                elif kind == 'gesture_identity_confirmation':
                    hub.operator(None if row['accepted'] else 'gesture_identity_unconfirmed')
                    log.emit('replay_original_identity_confirmation', accepted=row['accepted'], owner=row['owner'],
                        recorded_at=stamp, delivered_at=now)
                elif kind == 'attue_map':
                    epoch = tuple(row['epoch'])
                    if nav.epoch != epoch or row['pose'] is None:
                        nav._publish(None, 'localization_restarting')
                        nav.epoch = epoch
                        log.emit('replay_original_epoch', epoch=epoch, cap=row['cap'], recorded_at=stamp, delivered_at=now,
                            quality=row['quality'], pose_available=row['pose'] is not None)
                elif kind == 'saved_cells':
                    cap = row['cap']
                    packet,control,contacts = prepared_snapshots[cap]
                    with frontend.lock:
                        frontend.current_frame, frontend.current_control = packet, control
                    log.emit('replay_saved_cells_published', cap=cap, published_at=time.monotonic(), recorded_available_at=stamp,
                        source_color=packet.color_exposure_s, source_depth=packet.depth_exposure_s,
                        contacts=contacts,prepared_raw_checks=control is not None,
                        preparation='saved post-map snapshot, preloaded; no raw retention recomputation')
                elif kind == 'plan':
                    original, epoch = row['row'], row['epoch']
                    cap = original['cap']
                    scene = base['scenes'][cap]
                    pair = pairs[base['caps'][cap]['captured_at']]
                    grid, static, dynamic = layers[cap]
                    obs = MappingResult(cap, scene['camera_generation'], epoch[1], pair['color_device_us'], pair['depth_device_us'],
                        scene['color_exposure_s']+offset, original['map_exposure']+offset,
                        original['map_published']+offset, tuple(original['pose']), None,
                        scene['quality'], 'recorded_plan_source', 0, None, None,
                        grid, static, dynamic, tuple(scene['origin']), scene['resolution'], source=original['map_source'])
                    kwargs = dict(action=original['action'], distance_m=original['distance_m'], angle_rad=original['angle_rad'],
                        path_odom=tuple(tuple(p) for p in original['path_odom']), cap=cap, epoch=epoch,
                        map_stamp=original['map_exposure']+offset, target_stamp=original['target_exposure']+offset,
                        target_id=tuple(original['owner']), valid_until=original['expires']+offset,
                        pose_odom=tuple(original['pose']), reason=original['reason'], blocker=original['blocker'],
                        decision_stamp=original['plan_started']+offset)
                    if original.get('search_loss_cap') is not None:
                        kwargs['search_anchor'] = (original['person_cap'], original['target_exposure']+offset)
                    plan = LocalPlan(**kwargs)
                    plan_meta[id(plan)] = dict(index=row['index'], plan_ready=original['plan_ready'])
                    cells = static.copy()
                    cells[(grid==1)|dynamic] = 1
                    cells.setflags(write=False)
                    route = Route(plan, obs, cells)
                    nav.observation = obs
                    publish_started=time.monotonic()
                    nav._publish(route)
                    publish_finished=time.monotonic()
                    log.emit('replay_original_plan_published', original_plan_index=row['index'], cap=cap,
                        original_plan_ready=original['plan_ready'], original_emitted_at=original['emitted_at'],
                        publish_started=publish_started,published_at=publish_finished,source=source(nav.route),
                        fresh_on_publish_completion=max(plan.map_stamp,plan.target_stamp)<=publish_finished<plan.valid_until)
            stop.wait(max(0., t0+duration-time.monotonic()))
        finally:
            stop.set()
            writer.join(3.)
            ir_thread.join(3.)
    commands = [(s, r['action']) for s,k,r in queue if k=='gesture_command']
    resume = next((s for s,a in commands if a=='resume'), origin_time)
    pause = next((s for s,a in commands if a=='pause' and s>resume), base['end'])
    writes = motor.writes
    moving, zero, spans = _segments(writes, resume+offset, pause+offset)
    nonzero_acks = [r for r in events if r['event']=='replay_wire_ack' and not r['intent']['stop']]
    post_ttl = [r for r in nonzero_acks if r['source'] and r['receipt']['completed_at']>=r['source']['source_expires']]
    admissions = [r for r in events if r['event']=='attue_execution_admitted']
    active_ticks = [r for r in events if r['event']=='attue_tick' and resume+offset<=r['observed_at']<pause+offset]
    result = dict(hardware_opened=False, mode='recorded_planning_to_production_execution', run=args.run.name,
        duration_s=duration, active_s=pause-resume, input_hash=base['input_hash'], coverage=coverage,
        inputs_delivered=dict(delivered), active_ack_moving=moving, active_ack_zero=zero,
        start_stop_transitions=sum(a!=b for (a,_,_),(b,_,_) in zip(spans,spans[1:])),
        nonzero_ack_writes=len(nonzero_acks), post_source_expiry_nonzero_ack_writes=len(post_ttl),
        execution_admissions=len(admissions), nonzero_feedback_samples=sum(bool(r['left_rpm'] or r['right_rpm']) for r in motor.feedbacks),
        peak_feedback_rpm=max((max(abs(r['left_rpm']),abs(r['right_rpm'])) for r in motor.feedbacks),default=0.),
        feedback_ramp_transitions=dict(collections.Counter('accelerating' if abs(b[k])>abs(a[k])+1e-6 else
            'decelerating' if abs(b[k])<abs(a[k])-1e-6 else 'unchanged'
            for a,b in zip(motor.feedbacks,motor.feedbacks[1:]) for k in ('left_rpm','right_rpm'))),
        guard_trace_counts=dict(collections.Counter(r['stage']+':'+r['event'] for r in events if r['event'].startswith('replay_guard_'))),
        first_side_applied_but_second_cancelled=motor.first_side_applied_but_second_cancelled,
        post_pause_nonzero_ack_after_50ms=sum(not r['intent']['stop'] and r['receipt']['completed_at']>=pause+offset+.05 for r in events if r['event']=='replay_wire_ack'),
        tick_reasons=dict(collections.Counter(r['reason'] for r in active_ticks)),
        representative_post_ttl_acks=post_ttl[:4], representative_nonzero_acks=nonzero_acks[:4],
        errors=errors, writer_alive=writer.is_alive(), ir_thread_alive=ir_thread.is_alive(),source_hashes_before=before_hash,
        source_hashes_after={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in modules.glob('*.py')},
        producer_lateness_ms={k:dict(p50=sorted(v)[len(v)//2],maximum=max(v)) for k,v in lateness.items()},
        simulation=dict(actuator_acceleration_rpm_s=motor.acceleration,actuator_deceleration_rpm_s=motor.deceleration,
            pair_ms=args.pair_ms, write_order='right_then_left',
            cancellation='cooperative control model; does not emulate RTU partial=True fault latch or board exit',
            ir='assumed clear, independent20Hz thread, actual monotonic sample timestamps', image_metadata='opaque None token, no pixels, no inference'),
        limitations=['Only planning-to-handoff-to-execution is tested; missing pixels/VIO are not synthesized.',
            'Saved map/current/static/dynamic grids and recorded plans stay in their original source geometry.',
            'Simulated nonzero wheel feedback does not rerender the recorded scene or future plans; no closed-loop tracking claim.',
            'Source clocks/leases/path geometry are unchanged apart from one global monotonic offset.',
            'Original source-free startup painting is not reconstructed; observed-contact union uses saved static/current/dynamic layers.',
            'Saved post-map snapshots are precomputed before timing and never fed through raw contact retention again.',
            'No RTU byte ACK/partial fault latch is simulated. Model fallback STOP after cancellation is not evidence of real automatic recovery.',
            'No new metric-person coordinates are inferred from opaque image tokens. Actual target identity callbacks still revoke ownership.'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.with_suffix('.events.jsonl').write_text(''.join(json.dumps(dict(r,elapsed_s=r['observed_at']-t0))+'\n' for r in events))
    import csv
    with args.output.with_suffix('.csv').open('w',newline='') as f:
        writer_csv=csv.writer(f)
        writer_csv.writerow(['elapsed_s','event','cap','left_rpm','right_rpm','reason'])
        rows=[(t,'ack',cap,l,r,reason) for t,l,r,cap,reason in writes]
        rows += [(r['timestamp'],'feedback','',r['left_rpm'],r['right_rpm'],'') for r in motor.feedbacks]
        rows += [(r['observed_at'],'tick',r.get('cap'),r['left_rpm'],r['right_rpm'],r['reason']) for r in events if r['event']=='attue_tick']
        for t,*rest in sorted(rows):
            writer_csv.writerow([t-t0,*rest])
    result['replay_completed']=not errors and not writer.is_alive() and not ir_thread.is_alive()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--legacy',type=Path,default=Path('/home/topeet/Desktop/rk_car_runtime_module'))
    p.add_argument('--first',type=int,default=138);p.add_argument('--last',type=int,default=1148)
    p.add_argument('--pair-ms',type=float,default=28.)
    p.add_argument('--actuator-accel-rpm-s',type=float,default=900.)
    p.add_argument('--actuator-decel-rpm-s',type=float,default=900.)
    p.add_argument('--describe-only',action='store_true')
    args=p.parse_args()
    if not 0<=args.pair_ms<100 or min(args.actuator_accel_rpm_s,args.actuator_decel_rpm_s)<=0:
        p.error('invalid motor simulation parameters')
    result=run(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return 0 if result.get('replay_completed',True) else 1


if __name__=='__main__':
    raise SystemExit(main())
