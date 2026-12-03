"""Wall-clock, hardware-free ATTUE action replay; sparse recorded sources are the default.

No cameras, serial ports, model inference, or device owners are opened. Each A/B
version runs in its own Python process via PYTHONPATH. Sparse mode publishes only
archived RGB-D sources, with original CAP, exposure, and recorded delivery delay.
Causal-hold mode is a separate controlled simulation: old geometry is explicitly
reused at newer simulated exposures; it is not a real-source replay.

The ramp motor is an actuator simulation, not a closed-loop scene renderer. Its
nonzero wheel feedback is not the recorded vehicle's odometry. Images, target
positions, IMU and obstacles remain the recorded ones, so geometry/odometry
inconsistency can legitimately reject motion. Results quantify this test only.
"""
import argparse
import bisect
import collections
import contextlib
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace


def _shift_clocks(value, offset):
    """Translate recorded monotonic instants, preserving IDs, zero sentinels and gaps."""
    if isinstance(value, list):
        return [_shift_clocks(x, offset) for x in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            absolute = key.endswith(('_at', '_until')) or key in ('sample_deadline', 'depth_sampled_at')
            if absolute and isinstance(item, (float, int)) and not isinstance(item, bool) and item > 0:
                result[key] = item + offset
            else:
                result[key] = _shift_clocks(item, offset)
        return result
    return value


def _depth_deliveries(grouped, pairs):
    """Same recorded hub-tap bracket as the existing 21:24 controlled benchmark.

    The tap instant was not logged. Preserve the midpoint estimate of its two
    logged bounds; do not pretend this substage was directly observed.
    """
    near, ready = [], {}
    for row in sorted(grouped['near_field'] + grouped['clearance'], key=lambda x: x['emitted_at']):
        if row['event'] == 'near_field':
            near.append(row)
            continue
        batch = row['depth_batch']
        if len(near) != batch['frames']:
            raise ValueError('near-field batch accounting does not match archive')
        hi = row['emitted_at'] - (batch['near_batch_wall_ms'] + batch['native_snapshot_ms']) / 1000
        lo = near[-1]['emitted_at'] - (batch['near_batch_wall_ms'] + batch['native_snapshot_ms'] + batch['copy_depth_ms']) / 1000
        for item in near:
            stamp = item['near_field']['sampled_at']
            if stamp in pairs:
                ready[stamp] = max(pairs[stamp]['registered_published_monotonic'], (lo + hi) / 2)
        near.clear()
    return ready


def load_recording(run, first=138, last=1148, mode='sparse'):
    """Load metadata only; never fabricate a missing source in sparse mode."""
    grouped = collections.defaultdict(list)
    for line in (run / 'events.jsonl').open():
        row = json.loads(line)
        grouped[row['event']].append(row)
    caps = {q['capture_id']: q for q in grouped['capture']}
    pairs = {q['source_monotonic']: q for q in grouped['camera_registered_pair'] if q['status'] == 'published'}
    targets = {q['target']['capture_id']: q for q in grouped['target']}
    ranges = {q['range']['capture_id']: q for q in grouped['range']}
    ready = _depth_deliveries(grouped, pairs)
    all_scenes = {q['cap']: q for line in (run / 'scenes/index.jsonl').open() if (q := json.loads(line))}
    for q in all_scenes.values():
        for suffix in ('-gray.png', '-depth-mm.png'):
            if not (run / 'scenes' / (q['key'] + suffix)).is_file():
                raise ValueError(f"missing archived array for CAP{q['cap']}")
    start, end = caps[first]['captured_at'], caps[last]['captured_at'] + .04
    usable = sorted(c for c in all_scenes if first <= c <= last and c in caps)
    qualified = sorted(c for c in all_scenes if first - 50 <= c <= last and c in targets and c in ranges
        and targets[c]['target']['detected'] and targets[c]['target']['binding']
        and ranges[c]['range']['longitudinal_qualified'])
    aliases = {}
    if mode == 'sparse':
        aliases = {c: c for c in usable}
    elif mode == 'causal-hold':
        if not qualified or qualified[0] > first:
            raise ValueError('controlled hold requires a synchronized source at or before first CAP')
        aliases = {c: qualified[bisect.bisect_right(qualified, c) - 1] for c in caps if first <= c <= last}
    else:
        raise ValueError('unknown input mode')
    queue, skipped = [], collections.Counter()
    for cap in sorted(c for c in caps if first <= c <= last):
        if cap not in aliases:
            skipped['image_missing_archive'] += 1
            skipped['target_missing_image'] += cap in targets
            skipped['range_missing_image'] += cap in ranges
            continue
        stamp = caps[cap]['captured_at']
        alias = aliases[cap]
        queue.append((caps[cap]['emitted_at'], 'image', cap, None))
        if stamp in ready:
            queue.append((ready[stamp], 'depth', cap, pairs[stamp]))
        if cap in targets and (mode == 'sparse' or (targets[cap]['target']['detected']
                and targets[alias]['emitted_at'] <= targets[cap]['emitted_at'])):
            queue.append((targets[cap]['emitted_at'], 'target', cap, None))
        if cap in ranges and (mode == 'sparse' or ranges[alias]['emitted_at'] <= ranges[cap]['emitted_at']):
            queue.append((ranges[cap]['emitted_at'], 'range', cap, None))
    for row in grouped['gesture_command']:
        queue.append((row['emitted_at'], 'gesture', row.get('capture_id', 0), row['action']))
    with (run / 'vio_recording/imu.csv').open() as source:
        for row in csv.DictReader(source):
            ar = float(row['arrival_monotonic_s'])
            if start <= ar < end:
                queue.append((ar, 'imu', 0, (row['kind'], int(row['provider_generation']), int(row['device_us']),
                    float(row['capture_monotonic_s']), row['clock_source'], tuple(float(row[k]) for k in ('x', 'y', 'z')))))
    # Explicit simulator input: a healthy IR heartbeat, independent of the visual rate.
    for i in range(math.ceil((end - start) / .05)):
        queue.append((start + i * .05, 'ir', 0, None))
    queue = sorted((q for q in queue if start <= q[0] < end), key=lambda q: q[0])
    return dict(run=run, first=first, last=last, start=start, end=end, mode=mode, caps=caps,
        scenes=all_scenes, aliases=aliases, queue=queue, targets=targets, ranges=ranges,
        session=grouped['attue_session_config'][0], controller=grouped['startup'][0]['controller'],
        imu=grouped['camera_imu_calibration'][0]['calibration'],
        input_hash=hashlib.sha256((run / 'events.jsonl').read_bytes()).hexdigest(),
        coverage=dict(all_archived=len(all_scenes), archived_in_window=len(usable),
            qualified_bundles_in_window=sum(first <= c <= last for c in qualified),
            scheduled_images=sum(kind == 'image' for _, kind, _, _ in queue), skipped=dict(skipped)),
        limitations=['Sparse missing-image CAPs are omitted, never negative detections or new exposures.',
            'Depth tap uses the midpoint of recorded bounds, not a directly logged delivery instant.',
            'IR clear heartbeat is simulated at 20 Hz, not recovered from the recording.',
            'Motor feedback follows simulated ACKed wheel targets; recorded pixels and IMU are not rerendered.'])


class RampMotor:
    """Two staged wheel targets; bounded acceleration/deceleration and both write guards.

    Right precedes left, matching the real speed-pair driver. A failed second
    guard retains the first wheel's modeled response. This cooperative control
    model does not simulate RTU byte ACKs, partial=True fault latching or the real
    board's exit on a partial pair; modeled fallback STOP is not hardware recovery.
    """
    communication_fault = False
    feedback_recovery_active = False

    def __init__(self, pair_seconds=.028, acceleration=900., deceleration=900., *, clock=time.monotonic, sleep=time.sleep):
        self.delay, self.acceleration, self.deceleration = pair_seconds, acceleration, deceleration
        self.clock, self.sleep = clock, sleep
        self.stamp = clock()
        self.actual, self.target, self.travel_rpm_s = [0., 0.], [0., 0.], [0., 0.]
        self.writes, self.feedbacks, self.trace = [], [], []
        self.first_side_applied_but_second_cancelled = 0
        self.guard = None
        self.paused = False

    @staticmethod
    def _advance_one(actual, target, dt, acceleration, deceleration):
        total = 0.
        if actual * target < 0:
            span = min(dt, abs(actual) / deceleration)
            after = actual - math.copysign(deceleration * span, actual)
            total += (actual + after) * span / 2
            actual, dt = after, dt - span
        rate = acceleration if abs(target) > abs(actual) else deceleration
        if dt > 0:
            ramp = min(dt, abs(target - actual) / rate)
            after = actual + math.copysign(rate * ramp, target - actual) if target != actual else actual
            total += (actual + after) * ramp / 2 + after * (dt - ramp)
            actual = after
        return actual, total

    def _advance(self):
        now = self.clock()
        dt = max(0., now - self.stamp)
        for wheel in range(2):
            self.actual[wheel], travel = self._advance_one(self.actual[wheel], self.target[wheel], dt,
                self.acceleration, self.deceleration)
            self.travel_rpm_s[wheel] += travel
        self.stamp = now
        return now

    def set_gesture_paused(self, paused):
        self.paused = paused

    def feedback(self):
        now = self._advance()
        row = dict(timestamp=now, left_rpm=self.actual[0], right_rpm=self.actual[1])
        self.feedbacks.append(row)
        return row

    def write(self, intent):
        moving = bool(intent.left_rpm or intent.right_rpm)
        first_applied = second_applied = False
        try:
            if moving:
                self.trace.append((self.clock(), 'guard_pair_start', intent.capture_id))
                self.guard(intent, pair_start=True)
            self._advance()
            self.target[1] = float(intent.right_rpm)
            first_applied = True
            self.trace.append((self.clock(), 'right_accepted', intent.capture_id))
            self.sleep(self.delay / 2)
            if moving:
                self.trace.append((self.clock(), 'guard_second_wheel', intent.capture_id))
                self.guard(intent)
            self._advance()
            self.target[0] = float(intent.left_rpm)
            second_applied = True
            self.trace.append((self.clock(), 'left_accepted', intent.capture_id))
            self.sleep(self.delay / 2)
            now = self._advance()
        except Exception as exc:
            if first_applied and not second_applied:
                self.first_side_applied_but_second_cancelled += 1
                self.trace.append((self.clock(), 'first_right_applied_second_left_cancelled', intent.capture_id))
            self.trace.append((self.clock(), 'withdrawn:' + str(exc), intent.capture_id))
            raise
        self.writes.append((now, intent.left_rpm, intent.right_rpm, intent.capture_id, intent.reason))
        return dict(kind='speed' if moving else 'stop', dispatched=True, acknowledged=True, completed_at=now)


class Events:
    def __init__(self):
        self.rows = []

    def emit(self, kind, **fields):
        if kind.startswith('attue_'):
            self.rows.append((time.monotonic(), kind, fields))


def _segments(writes, start, end):
    moving, at, segments = False, start, []
    for t, left, right, *_ in writes:
        state = bool(left or right)
        if t < start:
            moving = state
        elif t < end and state != moving:
            if t > at:
                segments.append((moving, at, t))
            moving, at = state, t
    if end > at:
        segments.append((moving, at, end))
    def stats(wanted):
        spans = [b - a for state, a, b in segments if state == wanted]
        return dict(total_s=sum(spans), longest_s=max(spans, default=0.), pieces=len(spans))
    return stats(True), stats(False), segments


def replay(args):
    import cv2
    import attue.live_board as board
    from attue.live_sensor import LiveSensorHub
    from attue.live_session import Navigation
    from attue.live_control import Executor
    sys.path.insert(0, str(args.legacy))
    from continuous_follow.navigation_runtime import WheelModel, motion_since
    from continuous_follow.types import MotionIntent

    recording = load_recording(args.run, args.first, args.last, args.input_mode)
    cv2.setNumThreads(1)
    start, end = recording['start'], recording['end']
    duration = end - start
    if duration > 35.:
        raise ValueError('select a real-time replay window of at most 35 seconds')
    if args.describe_only:
        return dict(hardware_opened=False, duration_s=duration, input_mode=args.input_mode,
            coverage=recording['coverage'], inputs=dict(collections.Counter(k for _, k, _, _ in recording['queue'])),
            limitations=recording['limitations'], input_hash=recording['input_hash'])
    arrays = {}
    for alias in set(recording['aliases'].values()):
        scene = recording['scenes'][alias]
        prefix = str(args.run / 'scenes' / scene['key'])
        image, depth = cv2.imread(prefix + '-gray.png', 0), cv2.imread(prefix + '-depth-mm.png', -1)
        if image is None or depth is None or image.shape != depth.shape:
            raise ValueError(f'incomplete RGB-D archive at CAP{alias}')
        arrays[alias] = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), depth
    settings = recording['session']['config']
    model, mount = WheelModel(**settings['wheel_model']), settings['mount']
    events, stop = Events(), threading.Event()
    hub = LiveSensorHub(mount)
    hub.calibration(recording['scenes'][min(recording['aliases'].values())]['binding'])
    hub.imu_calibration = recording['imu']
    hub.operator('gesture_waiting')
    motor = RampMotor(args.pair_ms / 1000, args.actuator_accel_rpm_s, args.actuator_decel_rpm_s)
    class Cancelled(Exception):
        pass
    class FeedbackError(Exception):
        pass
    errors, delivered, delays = [], collections.Counter(), collections.defaultdict(list)
    schedule_scope = getattr(board, 'observation_thread_scheduling', contextlib.nullcontext)
    modules = Path(board.__file__).parent
    hashes_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in modules.glob('*.py')}
    with tempfile.TemporaryDirectory(prefix='attue-real-source-replay-') as scratch, schedule_scope():
        nav = Navigation(hub, mount, events, scratch,
            start_clear_m=recording['session']['operator_checked_start_clear_m'],
            wheel_model=model, motion_since=motion_since).start()
        executor = Executor(motor, model, SimpleNamespace(**recording['controller']), nav, events, stop,
            MotionIntent, motion_since, motion_attempted=nav.motion_attempted)
        executor.cancel_error = Cancelled
        motor.guard = executor.guard
        t0 = time.monotonic() + .25
        offset = t0 - start
        def run_writer():
            try:
                if not stop.wait(max(0., t0 - time.monotonic())):
                    board.clocked_loop(executor, SimpleNamespace(hub=hub, done=threading.Event()), stop,
                        SimpleNamespace(cancel=Cancelled, feedback=FeedbackError), events, duration=duration)
            except Exception as exc:
                errors.append(repr(exc))
                stop.set()
        writer = threading.Thread(target=run_writer, name='attue-replay-production-writer')
        writer.start()
        try:
            for ts, kind, cap, data in recording['queue']:
                if stop.wait(max(0., offset + ts - time.monotonic())):
                    break
                now = time.monotonic()
                delivered[kind] += 1
                delays[kind].append((now - offset - ts) * 1000)
                if kind == 'ir':
                    active = args.ir_probe_at is not None and args.ir_probe_at <= ts - start < args.ir_probe_at + args.ir_probe_duration
                    hub.infrared('infrared_obstacle' if active else None, now)
                    continue
                if kind == 'imu':
                    k, gen, device, observed, domain, xyz = data
                    hub.imu(1, k, gen, device, observed + offset, domain, now, xyz)
                    continue
                if kind == 'gesture':
                    hub.operator('gesture_paused' if data == 'pause' else None)
                    continue
                alias = recording['aliases'][cap]
                stamp = recording['caps'][cap]['captured_at'] + offset
                image, depth = arrays[alias]
                if kind == 'image':
                    hub.image(cap, stamp, 1, image.copy())
                elif kind == 'depth':
                    if args.input_mode == 'sparse':
                        scene = recording['scenes'][cap]
                        color = scene['color_exposure_s'] + offset
                        depth_exposure = scene['depth_exposure_s'] + offset
                    else:
                        skew = (data['depth_device_us'] - data['color_device_us']) * 1e-6
                        color = stamp - min(0., skew)
                        depth_exposure = color + skew
                    hub.depth(stamp, 1, depth.copy(), dict(timestamp_source='color:global,depth:global',
                        source_monotonic=stamp, capture_generation=1, arrival_monotonic=data['arrival_monotonic'] + offset,
                        color_device_us=data['color_device_us'], depth_device_us=data['depth_device_us'],
                        color_capture_monotonic=color, depth_capture_monotonic=depth_exposure))
                elif kind == 'target':
                    source_cap = cap if args.input_mode == 'sparse' else alias
                    person = recording['targets'][source_cap]
                    target = _shift_clocks(person['target'], offset)
                    if args.input_mode == 'causal-hold':
                        target.update(capture_id=cap, captured_at=stamp, last_seen_at=stamp)
                    hub.target(target, _shift_clocks(person['candidates'], offset),
                        _shift_clocks(person.get('correction'), offset), _shift_clocks(person.get('reacquire'), offset))
                elif kind == 'range':
                    source_cap = cap if args.input_mode == 'sparse' else alias
                    sample = _shift_clocks(recording['ranges'][source_cap]['range'], offset)
                    if args.input_mode == 'causal-hold':
                        sample.update(capture_id=cap, sampled_at=stamp, roi_timestamp=stamp)
                    else:
                        # roi_timestamp and sampled_at are source instants, not freshness grants.
                        sample['roi_timestamp'] += offset
                    hub.range(sample)
            stop.wait(max(0., t0 + duration - time.monotonic()))
        finally:
            stop.set()
            writer.join(3.)
            nav.close()
    commands = [(ts, action) for ts, kind, _, action in recording['queue'] if kind == 'gesture']
    resume = next((ts for ts, action in commands if action == 'resume'), start)
    pause = next((ts for ts, action in commands if action == 'pause' and ts > resume), end)
    moving, zero, spans = _segments(motor.writes, offset + resume, offset + pause)
    active_ticks = [(t, row) for t, kind, row in events.rows if kind == 'attue_tick' and offset + resume <= t < offset + pause]
    feedbacks = motor.feedbacks
    result = dict(hardware_opened=False, run=args.run.name, input_mode=args.input_mode,
        input_hash=recording['input_hash'], source_caps=[args.first, args.last], duration_s=duration,
        active_s=pause-resume, resume_s=resume-start, pause_s=pause-start, coverage=recording['coverage'],
        image_policy='exact archived CAP and exposure only' if args.input_mode == 'sparse' else 'controlled geometry hold at new simulated exposures',
        inputs_delivered=dict(delivered), active_ack_moving=moving, active_ack_zero=zero,
        start_stop_transitions=sum(a != b for (a, _, _), (b, _, _) in zip(spans, spans[1:])),
        tick_reasons=dict(collections.Counter(r['reason'] for _, r in active_ticks)),
        nonzero_feedback_samples=sum(bool(r['left_rpm'] or r['right_rpm']) for r in feedbacks),
        peak_feedback_rpm=max((max(abs(r['left_rpm']), abs(r['right_rpm'])) for r in feedbacks), default=0.),
        feedback_model=dict(kind='independent staged wheel targets with linear acceleration/deceleration',
            acceleration_rpm_s=motor.acceleration, deceleration_rpm_s=motor.deceleration,
            source='explicit simulator parameters, not a measured motor response; software controller ramps stay separate',
            travel_rpm_s=motor.travel_rpm_s),
        feedback_ramp_transitions=dict(collections.Counter(
            'accelerating' if abs(b[k]) > abs(a[k]) + 1e-6 else
            'decelerating' if abs(b[k]) < abs(a[k]) - 1e-6 else 'unchanged'
            for a, b in zip(feedbacks, feedbacks[1:]) for k in ('left_rpm', 'right_rpm'))),
        guard_trace_counts=dict(collections.Counter(kind for _, kind, _ in motor.trace)),
        first_side_applied_but_second_cancelled=motor.first_side_applied_but_second_cancelled,
        post_pause_nonzero_ack_after_50ms=sum(bool(l or r) for t, l, r, *_ in motor.writes if t >= offset + pause + .05),
        representative_caps=[dict(cap=r.get('cap'), reason=r['reason'], left_rpm=r['left_rpm'], right_rpm=r['right_rpm'], t=t-t0)
            for t, r in active_ticks[::max(1, len(active_ticks)//15)]],
        delivery_lateness_ms={k: dict(p50=sorted(v)[len(v)//2], maximum=max(v)) for k, v in delays.items()},
        graph_errors=[r for _, kind, r in events.rows if kind == 'attue_graph_unavailable'],
        errors=errors, navigation_error=str(nav.error) if nav.error else None, writer_alive=writer.is_alive(),
        source_hashes_before=hashes_before,
        source_hashes_after={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in modules.glob('*.py')},
        limitations=recording['limitations'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix('.csv').open('w', newline='') as out:
        csvw = csv.writer(out)
        csvw.writerow(['elapsed_s', 'event', 'cap', 'left_rpm', 'right_rpm', 'reason'])
        rows = [(t, 'ack', cap, l, r, reason) for t, l, r, cap, reason in motor.writes]
        rows += [(t, 'tick', r.get('cap'), r['left_rpm'], r['right_rpm'], r['reason']) for t, kind, r in events.rows if kind == 'attue_tick']
        rows += [(r['timestamp'], 'feedback', '', r['left_rpm'], r['right_rpm'], '') for r in feedbacks]
        rows += [(t, 'wire:' + kind, cap, '', '', '') for t, kind, cap in motor.trace]
        for t, *row in sorted(rows):
            csvw.writerow([t-t0, *row])
    if errors or nav.error or writer.is_alive():
        result['replay_completed'] = False
    else:
        result['replay_completed'] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--legacy', type=Path, default=Path('/home/topeet/Desktop/rk_car_runtime_module'))
    parser.add_argument('--first', type=int, default=138)
    parser.add_argument('--last', type=int, default=1148)
    parser.add_argument('--input-mode', choices=['sparse', 'causal-hold'], default='sparse')
    parser.add_argument('--pair-ms', type=float, default=28.)
    parser.add_argument('--actuator-accel-rpm-s', type=float, default=900.,
        help='simulated actuator ramp, separate from the recorded software controller ramp')
    parser.add_argument('--actuator-decel-rpm-s', type=float, default=900.)
    parser.add_argument('--ir-probe-at', type=float, help='optional separate synthetic IR-obstacle probe in elapsed seconds')
    parser.add_argument('--ir-probe-duration', type=float, default=.3)
    parser.add_argument('--describe-only', action='store_true')
    args = parser.parse_args()
    if (not 0 <= args.pair_ms < 100 or args.ir_probe_duration <= 0
            or min(args.actuator_accel_rpm_s, args.actuator_decel_rpm_s) <= 0):
        parser.error('require 0 <= pair-ms < 100, positive IR duration and positive actuator ramps')
    result = replay(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    return 0 if result.get('replay_completed', True) else 1


if __name__ == '__main__':
    raise SystemExit(main())
