#!/usr/bin/env python3
"""Short synthetic CPU comparison of real Navigation, mapper and optional graph.

No hardware, camera, inference, serial or motion APIs are opened. A stationary
textured RGB-D plane supplies real LK/PnP and a light real ORB/keyframe graph.
This is a short host measurement, not a field replay or global-SLAM load test.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path('/home/topeet/.local/state/attue-vio-qualified-candidate-5gxea6tr')
MOUNT = dict(camera_x_m=.58, camera_y_m=0., camera_height_m=.70,
             pitch_down_deg=0., roll_indicator_deg=0.)


def stats(values):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return {'n': 0}
    def percentile(p):
        index = (len(ordered)-1)*p/100
        lo, hi = math.floor(index), math.ceil(index)
        return ordered[lo]+(ordered[hi]-ordered[lo])*(index-lo)
    return dict(n=len(ordered), p50=percentile(50), p95=percentile(95),
                min=ordered[0], max=ordered[-1])


def proc(pid):
    try:
        content = Path(f'/proc/{pid}/stat').read_text()
        fields = content[content.rindex(')')+2:].split()
        clock_ticks = os.sysconf('SC_CLK_TCK')
        status = dict(line.split(':', 1) for line in Path(f'/proc/{pid}/status').read_text().splitlines() if ':' in line)
        return dict(cpu_s=(int(fields[11])+int(fields[12]))/clock_ticks,
            voluntary_context_switches=int(status['voluntary_ctxt_switches']),
            nonvoluntary_context_switches=int(status['nonvoluntary_ctxt_switches']),
            threads=int(fields[17]))
    except (FileNotFoundError, ProcessLookupError, KeyError):
        return None


def subtract(after, before):
    if after is None or before is None:
        return None
    return {k: after[k]-before[k] for k in before if k != 'threads'}


class StationaryWheels:
    def motion(self, left, right):
        if left or right:
            raise ValueError('fixture has zero measured wheel motion')
        return 0., 0.


def stationary_since(wheels, start, end, model, **_):
    rows = [row for row in wheels if start-.15 <= row[0] <= end]
    if not rows or rows[0][0] > start or end-rows[-1][0] > .15:
        raise ValueError('unobserved synthetic wheel interval')
    if any(not row[3] or row[1] or row[2] for row in rows):
        raise ValueError('synthetic wheels changed')
    return (0., 0., 0.), (0., 0.)


def child(args):
    sys.path.insert(0, str(args.source_root))
    source_names = ('attue/live_session.py', 'attue/live_mapping.py', 'attue/live_frontend.py', 'attue/live_graph.py')
    source_before = {name: hashlib.sha256((args.source_root/name).read_bytes()).hexdigest() for name in source_names}
    import cv2
    import numpy as np
    from attue.live_mapping import MappingWorker
    from attue.live_sensor import LiveSensorHub
    from attue.live_session import Navigation

    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    h, w = 480, 640
    intr = dict(width=w, height=h, fx=440., fy=440., cx=320., cy=240.)
    distortion = dict.fromkeys(('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6'), 0.)
    distortion['model'] = 'OBCameraDistortionModel.BROWN_CONRADY_K6'
    domain = 'gemini335_registered_rgb'
    binding = dict(model='gemini335', device={'serial': 'synthetic-graphless-benchmark'},
        pixel_domain=domain, registration='sdk_depth_to_color', alignment='software',
        orientation=dict(coordinate_space=domain, rotation_deg=0, color_mirrored=False, depth_mirrored=False),
        intrinsics=intr, rgb_profile=dict(width=w, height=h),
        depth_profile=dict(width=w, height=h, depth_unit='mm'), distortion=distortion)
    texture = cv2.GaussianBlur(np.random.default_rng(23).integers(0, 256, (h, w), np.uint8), (3, 3), .7)
    depth = np.full((h, w), 2000, np.uint16)
    input_hash = hashlib.sha256(texture.tobytes()+depth.tobytes()).hexdigest()
    graph_start = {}
    graph_calls = Counter()
    graph_ready = threading.Event()
    events = []
    publications = []
    lock = threading.Lock()
    original_process_start = mp.process.BaseProcess.start

    def observe_process_start(process, *a, **kw):
        began = time.monotonic()
        value = original_process_start(process, *a, **kw)
        if process.name == 'attue-global-map':
            graph_start.update(pid=process.pid, requested_s=began, returned_s=time.monotonic(),
                               initial_proc=proc(process.pid))
            graph_calls['process_start'] += 1
        return value

    class Log:
        def emit(self, name, **fields):
            with lock:
                events.append((name, fields))
            if name == 'attue_slam' and fields.get('status', {}).get('status') == 'started':
                graph_start['ready_observed_s'] = time.monotonic()
                graph_start['ready_proc'] = proc(graph_start['pid'])
                graph_ready.set()

    mp.process.BaseProcess.start = observe_process_start
    result = {}
    with tempfile.TemporaryDirectory(prefix='graphless-cpu-') as folder:
        hub = LiveSensorHub(MOUNT)
        hub.calibration(binding)
        hub.operator(None)
        worker = MappingWorker(MOUNT, visual_only=True)
        nav = Navigation(hub, MOUNT, Log(), folder, mapper=worker,
            wheel_model=StationaryWheels(), motion_since=stationary_since)
        start_wall, start_cpu = time.monotonic(), time.process_time()
        try:
            nav.start()
            graph = getattr(nav, 'graph', None)
            if graph:
                for name in ('submit', 'poll', 'close'):
                    actual = getattr(graph, name)
                    def counted(*a, _name=name, _actual=actual, **kw):
                        graph_calls[_name] += 1
                        return _actual(*a, **kw)
                    setattr(graph, name, counted)
                if not graph_ready.wait(4.):
                    raise RuntimeError('real graph did not report startup within4s')
            time.sleep(.05)
            startup_wall = time.monotonic()-start_wall
            startup_parent_cpu = time.process_time()-start_cpu

            def published():
                observation = worker.latest()
                if observation is not None:
                    with lock:
                        publications.append(observation)
                if nav.frontend:
                    nav.frontend.updated.set()
            worker.set_on_ready(published)
            own_before = proc(os.getpid())
            graph_before = proc(graph_start['pid']) if graph_start else None
            phase_started = time.monotonic()
            first_source = None
            emitted = []
            for cap in range(1, args.frames+1):
                due = phase_started+(cap-1)*args.period
                time.sleep(max(0., due-time.monotonic()))
                stamp = time.monotonic()
                if first_source is None:
                    first_source = stamp
                image = texture.copy()
                packet_depth = depth.copy()
                image.flags.writeable = packet_depth.flags.writeable = False
                hub.wheel(dict(timestamp=stamp, left_rpm=0, right_rpm=0), accepted=True)
                hub.infrared(None, stamp)
                hub.image(cap, stamp, 1, image)
                target = dict(capture_id=cap, captured_at=stamp, session_id=0, binding=1,
                    track_id=None, detected=False, bbox=None, status='waiting', reason='no_real_detection')
                hub.target(target, [])
                us = round(stamp*1e6)
                hub.depth(stamp, 1, packet_depth, dict(capture_generation=1,
                    source_monotonic=stamp, color_capture_monotonic=stamp,
                    depth_capture_monotonic=stamp+.0002, color_device_us=us, depth_device_us=us+200,
                    timestamp_source='color:global,depth:global'))
                emitted.append(dict(cap=cap, source_s=stamp, relative_source_s=stamp-first_source))
            deadline = time.monotonic()+1.
            while time.monotonic() < deadline:
                value = worker.latest()
                if value is not None and value.cap == args.frames:
                    break
                time.sleep(.005)
            time.sleep(.08)
            phase_wall = time.monotonic()-phase_started
            own_after = proc(os.getpid())
            graph_after = proc(graph_start['pid']) if graph_start else None
            worker_stats = vars(worker.statistics())
            result.update(startup_wall_s=startup_wall, startup_parent_process_cpu_s=startup_parent_cpu,
                measured_phase_wall_s=phase_wall, parent_process_delta=subtract(own_after, own_before),
                graph_process_delta=subtract(graph_after, graph_before), graph_proc_before_close=graph_after,
                worker_statistics=worker_stats, emitted=emitted)
        finally:
            nav.close()
            mp.process.BaseProcess.start = original_process_start
        graph_root = Path(folder)/'slam'
        graph_files = [str(p.relative_to(folder)) for p in graph_root.rglob('*') if p.is_file()] if graph_root.exists() else []
        updates = []
        for path in graph_root.rglob('updates.jsonl') if graph_root.exists() else []:
            updates += [json.loads(line) for line in path.open()]
        saved_graphs = [json.loads(path.read_text()) for path in graph_root.rglob('graph.json')] if graph_root.exists() else []
        with lock:
            recorded = list(publications)
            failures = [(name, fields) for name, fields in events if 'failure' in name or 'unavailable' in name]
        result.update(label=args.label, source_root=str(args.source_root),
            source_sha256={name: hashlib.sha256((args.source_root/name).read_bytes()).hexdigest()
                for name in source_names}, source_before_sha256=source_before,
            input_pixel_depth_sha256=input_hash, frame_count=args.frames, requested_period_s=args.period,
            graph_calls=dict(graph_calls), graph_start=graph_start,
            graph_module_loaded='attue.live_graph' in sys.modules,
            graph_process_alive_after_close=bool(graph and graph._process and graph._process.is_alive()),
            graph_exitcode=graph._process.exitcode if graph and graph._process else None,
            global_graph_files=graph_files, real_graph_keyframes=len(updates),
            saved_global_keyframes=[len(g.get('caps', [])) for g in saved_graphs],
            saved_visual_edges=sum(len(g.get('visual_constraints', [])) for g in saved_graphs),
            local_scene_saves=nav.recorder.saved if nav.recorder else 0,
            navigation_error=str(nav.error) if nav.error else None, worker_error=worker.error,
            logged_failures=failures,
            mapper_results=[dict(cap=m.cap, epoch=m.epoch, quality=m.quality, reason=m.reason,
                inliers=m.inliers, depth_source_s=m.depth_exposure_s, published_s=m.published_at,
                source_to_publish_ms=(m.published_at-m.depth_exposure_s)*1000,
                queue_ms=(m.mapping_started_at-m.mapping_submitted_at)*1000,
                processing_wall_ms=(m.published_at-m.mapping_started_at)*1000,
                phases=m.processing_timings) for m in recorded])
    result['mapper_age_ms'] = stats([m['source_to_publish_ms'] for m in result['mapper_results']])
    result['mapper_wall_ms'] = stats([m['processing_wall_ms'] for m in result['mapper_results']])
    result['quality_counts'] = dict(Counter(m['quality'] for m in result['mapper_results']))
    result['actual_source_intervals_ms'] = stats([(b['source_s']-a['source_s'])*1000 for a, b in zip(result['emitted'], result['emitted'][1:])])
    ready = graph_start.get('ready_observed_s')
    result['graph_spawn_to_ready_wall_s'] = ready-graph_start['requested_s'] if ready is not None else None
    result['source_unchanged_during_trial'] = source_before == result['source_sha256']
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    result['joined_children_cpu_s'] = usage.ru_utime+usage.ru_stime
    print('RESULT_JSON='+json.dumps(result, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child', action='store_true')
    parser.add_argument('--source-root', type=Path, default=ROOT)
    parser.add_argument('--baseline-root', type=Path, default=BASELINE)
    parser.add_argument('--label', default='local')
    parser.add_argument('--frames', type=int, default=40)
    parser.add_argument('--period', type=float, default=.08)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.child:
        child(args)
        return 0
    if args.output is None:
        parser.error('--output is required')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    runs = []
    for label, source in (('baseline1', args.baseline_root), ('local1', args.source_root),
                          ('local2', args.source_root), ('baseline2', args.baseline_root)):
        command = [sys.executable, str(Path(__file__).resolve()), '--child', '--source-root', str(source),
            '--label', label, '--frames', str(args.frames), '--period', str(args.period)]
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True)
        try:
            stdout, stderr = process.communicate(timeout=20.)
        except subprocess.TimeoutExpired:
            # This is an owned new process group, including its spawned graph.
            # Do not leave a benchmark graph behind if a short trial fails.
            os.killpg(process.pid, signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=3.)
            runs.append(dict(label=label, error='short trial exceeded20s bound; no latency comparison asserted'))
            break
        output = next((line[len('RESULT_JSON='):] for line in reversed(stdout.splitlines())
            if line.startswith('RESULT_JSON=')), None)
        if process.returncode or output is None:
            runs.append(dict(label=label, error=stderr, stdout=stdout, exitcode=process.returncode))
            break
        runs.append(json.loads(output))
    valid = [r for r in runs if 'error' not in r]
    checks = dict(four_short_trials=len(valid) == 4,
        identical_stationary_rgbd=bool(valid) and len({r['input_pixel_depth_sha256'] for r in valid}) == 1,
        source_unchanged_during_trials=all(r['source_unchanged_during_trial'] for r in valid),
        identical_mapper_and_frontend=bool(valid) and all(len({r['source_sha256'][name] for r in valid}) == 1
            for name in ('attue/live_mapping.py', 'attue/live_frontend.py')),
        real_pnp_tracking=all(r['quality_counts'].get('tracking', 0) >= args.frames-3 for r in valid),
        real_graph_started_and_saved=all(r['graph_calls'].get('process_start') == 1 and
            r['real_graph_keyframes'] >= 2 and r['global_graph_files'] for r in valid if r['label'].startswith('baseline')),
        local_no_graph_runtime=all(not r['graph_calls'] and not r['global_graph_files'] and
            r['graph_spawn_to_ready_wall_s'] is None for r in valid if r['label'].startswith('local')),
        no_runtime_error=all(r['navigation_error'] is None and r['worker_error'] is None and
            not r['logged_failures'] and not r['graph_process_alive_after_close'] for r in valid))
    report = dict(method='Four short sequential synthetic CPU trials, baseline/local/local/baseline; real Navigation, LK/PnP and optional spawned LiveGraph.',
        checks=checks, passed=all(checks.values()), runs=runs,
        environment=dict(cpu_affinity=sorted(os.sched_getaffinity(0)), opencv_threads=1,
            blas_threads=1, proc_clock_ticks=os.sysconf('SC_CLK_TCK')),
        limitations=[
            'Synthetic stationary640x480 RGB-D plane, no physical camera, NPU, serial or motor execution. Pixel/depth hashes match; absolute clocks and emission jitter naturally differ.',
            'This3.12s source sequence exercises graph spawn/import/ORB/keyframe/snapshot/save, with only a few real stationary keyframes. It does not exercise a long trajectory, loop retrieval, optimisation or a realistic field load.',
            'Two trials per mode are exploratory and share one host with other activity; age/context differences are descriptive, not a statistically reliable causal latency improvement.',
            'Graph process CPU is measured from/proc at10ms accounting resolution; startup totals include interpreter/import/setup. Parent process CPU includes its production threads. Proc leader context switches are not summed over all worker threads.',
            'All scene/global graph files are temporary benchmark outputs and are deleted after counting; only this requested JSON is retained.',
            'Graphless structure is checked by actual process starts, graph method counts when a graph exists, and saved global files; offline graph source remains available.'])
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(passed=report['passed'], checks=checks, runs=[{k: r.get(k) for k in
        ('label', 'error', 'graph_spawn_to_ready_wall_s', 'graph_process_delta', 'mapper_age_ms',
         'real_graph_keyframes', 'graph_calls')} for r in runs]), indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
