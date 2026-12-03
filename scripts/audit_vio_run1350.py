#!/usr/bin/env python3
"""Read recorded run1350 evidence; no runtime import, replay, NPU or devices."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


DEFAULT_RUN = Path('/home/topeet/Desktop/ATTUE/runs/run_20261123_135027_df4ee8e7')


def summary(values):
    a = np.asarray(values, dtype=float)
    if not a.size:
        return {'n': 0}
    return dict(n=len(a), **dict(zip(('min', 'p50', 'p95', 'max'),
        map(float, np.percentile(a, (0, 50, 95, 100))))))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def valid_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4 and
        all(isinstance(v, (int, float)) and np.isfinite(v) for v in box) and
        0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)


def audit(run):
    events = [json.loads(line) for line in (run/'events.jsonl').open()]
    by_event = defaultdict(list)
    for event in events:
        by_event[event['event']].append(event)
    captures = {e['capture_id']: e for e in by_event['capture']}
    capture_keys = {(int(e['camera_timing']['capture_generation']),
        int(e['camera_timing']['color_device_us'])): e for e in captures.values()}
    pairs = [e for e in by_event['camera_registered_pair'] if e.get('status') == 'published']
    pair_keys = {(e['capture_generation'], e['color_device_us']): e for e in pairs}
    phase_events = {e['cap']: e for e in by_event['attue_mapping_phases']}
    targets = by_event['target']

    def matching_pair(event):
        capture = captures[event['cap']]
        timing = capture['camera_timing']
        return pair_keys[(int(timing['capture_generation']), int(timing['color_device_us']))]

    def causal_mask(pair):
        capture = capture_keys.get((pair['capture_generation'], pair['color_device_us']))
        if capture is None:
            return None
        eligible = [e for e in targets if e['emitted_at'] <= pair['registered_published_monotonic']
            and e['target']['capture_id'] <= capture['capture_id']
            and captures[e['target']['capture_id']]['camera_timing']['capture_generation'] == pair['capture_generation']
            and 0 <= pair['source_monotonic']-e['target']['captured_at'] <= .25]
        if not eligible:
            return None
        chosen = eligible[-1]
        return dict(source_cap=chosen['target']['capture_id'],
            source_exposure_s=chosen['target']['captured_at'],
            event_emitted_s=chosen['emitted_at'],
            boxes=sum(valid_box(p.get('bbox')) for p in chosen.get('candidates', [])))

    metrics = defaultdict(list)
    phase_cpu, phase_wall = defaultdict(list), defaultdict(list)
    mapped = []
    for event in by_event['attue_map']:
        pair = matching_pair(event)
        capture = captures[event['cap']]
        color_s = capture['camera_timing']['color_capture_monotonic']
        values = dict(color_source_to_submit_ms=(event['submitted']-color_s)*1000,
            depth_source_to_submit_ms=(event['submitted']-event['exposure'])*1000,
            registered_ready_to_submit_ms=(event['submitted']-pair['registered_published_monotonic'])*1000,
            worker_queue_ms=(event['started']-event['submitted'])*1000,
            worker_processing_wall_ms=(event['published']-event['started'])*1000,
            depth_source_to_publish_ms=(event['published']-event['exposure'])*1000,
            published_to_main_log_ms=(event['emitted_at']-event['published'])*1000)
        for name, value in values.items():
            metrics[name].append(value)
        phases = phase_events[event['cap']]['phases']
        for name, cpu_ms, wall_ms in phases:
            phase_cpu[name].append(cpu_ms)
            phase_wall[name].append(wall_ms)
        mapped.append(dict(cap=event['cap'], epoch=event['epoch'], quality=event['quality'],
            reason=event['reason'], inliers=event['inliers'],
            color_device_us=pair['color_device_us'], depth_device_us=pair['depth_device_us'],
            color_exposure_s=color_s, depth_exposure_s=event['exposure'],
            registered_published_s=pair['registered_published_monotonic'],
            submitted_s=event['submitted'], started_s=event['started'], published_s=event['published'],
            emitted_s=event['emitted_at'], durations_ms=values, phases=phases,
            queue_snapshot=phase_events[event['cap']]['queue']))

    gaps = []
    for before, after in zip(mapped, mapped[1:]):
        host_gap = after['color_exposure_s']-before['color_exposure_s']
        device_gap = (after['color_device_us']-before['color_device_us'])*1e-6
        if before['epoch'] == after['epoch'] and max(host_gap, device_gap) <= .35:
            continue
        interval = [p for p in pairs if p['capture_generation'] == after['epoch'][0]
            and before['color_device_us'] < p['color_device_us'] <= after['color_device_us']]
        evidence = []
        for pair in interval:
            cap = capture_keys.get((pair['capture_generation'], pair['color_device_us']))
            evidence.append(dict(cap=cap['capture_id'] if cap else None,
                color_device_us=pair['color_device_us'], depth_device_us=pair['depth_device_us'],
                source_exposure_s=pair['source_monotonic'],
                registration_skew_us=pair['depth_device_us']-pair['color_device_us'],
                published_s=pair['registered_published_monotonic'],
                within_4ms=abs(pair['depth_device_us']-pair['color_device_us']) <= 4000,
                published_before_after_submit=pair['registered_published_monotonic'] <= after['submitted_s'],
                conservative_mask_at_registration=causal_mask(pair)))
        completed_delta = after['queue_snapshot']['completed']-before['queue_snapshot']['completed']
        eligible = [p for p in evidence if p['within_4ms'] and p['published_before_after_submit']]
        gaps.append(dict(before_cap=before['cap'], after_cap=after['cap'],
            before_epoch=before['epoch'], after_epoch=after['epoch'],
            after_reason=after['reason'],
            observed_color_host_gap_ms=host_gap*1000, observed_color_device_gap_ms=device_gap*1000,
            observed_depth_host_gap_ms=(after['depth_exposure_s']-before['depth_exposure_s'])*1000,
            completed_delta_at_log=completed_delta,
            interpretation=('one completion between logged worker snapshots' if completed_delta == 1 else
                'unlogged completion exists; observed map gap is not exact consecutive worker input gap'),
            registered_pairs_including_after=len(evidence),
            intermediate_registered_pairs=sum(p['cap'] != after['cap'] for p in evidence),
            within_4ms_pairs=sum(p['within_4ms'] for p in evidence),
            within_4ms_published_before_after_submit=len(eligible),
            conservative_mask_ready_pairs=sum(p['conservative_mask_at_registration'] is not None for p in eligible),
            conservative_nonempty_mask_pairs=sum((p['conservative_mask_at_registration'] or {}).get('boxes', 0) > 0 for p in eligible),
            registered_pair_evidence=evidence))

    grid_rows = {}
    for event in by_event['attue_control_view']:
        grid_rows[(tuple(event['epoch']), event['cap'], event['grid_started'], event['grid_finished'])] = event
    grid_metrics, grid_cpu, grid_wall = defaultdict(list), defaultdict(list), defaultdict(list)
    for event in grid_rows.values():
        for name, end, start in (('source_to_hub_ms', 'hub_ready', 'exposure'),
                ('grid_queue_ms', 'grid_started', 'hub_ready'),
                ('grid_processing_wall_ms', 'grid_finished', 'grid_started')):
            grid_metrics[name].append((event[end]-event[start])*1000)
        for name, cpu_ms, wall_ms in event['grid_timings']:
            grid_cpu[name].append(cpu_ms)
            grid_wall[name].append(wall_ms)

    scenes = [json.loads(line) for line in (run/'scenes/index.jsonl').open()]
    gray = rows(run/'vio_recording/gray_index.csv')
    imu = rows(run/'vio_recording/imu.csv')
    manifest = json.loads((run/'vio_recording/manifest.json').read_text())
    scene_caps, gray_caps = {e['cap'] for e in scenes}, {int(e['capture_frame_id']) for e in gray}
    map_caps = {e['cap'] for e in mapped}
    arrays, errors = Counter(), []
    for scene in scenes:
        for kind in ('gray', 'depth-mm'):
            path = run/'scenes'/(scene['key']+'-'+kind+'.png')
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                errors.append(str(path))
            else:
                arrays[(kind, str(image.dtype), tuple(image.shape))] += 1
        path = run/'scenes'/(scene['key']+'-cells.npz')
        if not path.exists():
            errors.append(str(path))
    gray_bytes = (run/'vio_recording/gray8.bin').stat().st_size
    gray_ranges_valid = all(int(r['offset']) >= 0 and int(r['offset'])+int(r['bytes']) <= gray_bytes
        and int(r['bytes']) == int(r['height'])*int(r['width']) for r in gray)
    gray_contiguous = (int(gray[0]['offset']) == 0 and
        all(int(a['offset'])+int(a['bytes']) == int(b['offset']) for a, b in zip(gray, gray[1:]))
        and int(gray[-1]['offset'])+int(gray[-1]['bytes']) == gray_bytes)
    gray_by_cap = {int(r['capture_frame_id']): r for r in gray}
    shared_gray_max_difference = shared_gray_changed = shared_gray_pixels = 0
    with (run/'vio_recording/gray8.bin').open('rb') as stream:
        for scene in scenes:
            if scene['cap'] not in gray_by_cap:
                continue
            record = gray_by_cap[scene['cap']]
            stream.seek(int(record['offset']))
            sidecar = np.frombuffer(stream.read(int(record['bytes'])), np.uint8).reshape(
                int(record['height']), int(record['width']))
            full_gray = cv2.imread(str(run/'scenes'/(scene['key']+'-gray.png')), cv2.IMREAD_UNCHANGED)
            difference = np.abs(sidecar.astype(np.int16)-full_gray[::2, ::2].astype(np.int16))
            shared_gray_max_difference = max(shared_gray_max_difference, int(difference.max()))
            shared_gray_changed += int((difference != 0).sum())
            shared_gray_pixels += difference.size
    terminal = json.loads((run/'terminal.json').read_text())
    feedback = by_event['attue_feedback']+by_event['attue_stop_feedback']
    writes = by_event['attue_write']
    legacy_writes = [e['intent'] for e in by_event['write']]
    decisions = by_event['gesture_decision']
    shutdown = by_event['shutdown'][-1]
    phase_last = by_event['attue_mapping_phases'][-1]['queue']
    pairing = manifest['pairing']
    return dict(schema='attue.recorded_vio_run1350_audit.v1', run=str(run),
        method='Read original recorded events and array inventory; no estimator rerun and no candidate vehicle test.',
        input_sha256={name: digest(run/name) for name in ('events.jsonl', 'scenes/index.jsonl',
            'vio_recording/manifest.json', 'vio_recording/gray_index.csv', 'vio_recording/imu.csv', 'terminal.json')},
        event_counts=dict(Counter(e['event'] for e in events)),
        capture=dict(count=len(captures), exposure_span_s=max(e['captured_at'] for e in captures.values())-
            min(e['captured_at'] for e in captures.values()),
            intervals_ms=summary(np.diff([e['captured_at'] for e in by_event['capture']])*1000)),
        registration=dict(published=len(pairs), capture_key_matches=sum(k in capture_keys for k in pair_keys),
            absolute_pair_skew_us=summary([abs(p['depth_device_us']-p['color_device_us']) for p in pairs]),
            within_4ms=sum(abs(p['depth_device_us']-p['color_device_us']) <= 4000 for p in pairs)),
        mapping=dict(logged_results=len(mapped), epoch_count=len({tuple(r['epoch']) for r in mapped}),
            reason_counts=dict(Counter(r['reason'] for r in mapped)), final_worker_snapshot=phase_last,
            completed_minus_logged=phase_last['completed']-len(mapped),
            wall_latency_ms={k: summary(v) for k, v in metrics.items()},
            phase_thread_cpu_ms={k: summary(v) for k, v in phase_cpu.items()},
            phase_wall_ms={k: summary(v) for k, v in phase_wall.items()},
            gap_summary=dict(count=len(gaps),
                observed_color_device_gap_ms=summary([g['observed_color_device_gap_ms'] for g in gaps]),
                logged_snapshot_completed_deltas=dict(Counter(g['completed_delta_at_log'] for g in gaps)),
                registered_pairs_including_after=sum(g['registered_pairs_including_after'] for g in gaps),
                intermediate_registered_pairs=sum(g['intermediate_registered_pairs'] for g in gaps),
                within_4ms_pairs=sum(g['within_4ms_pairs'] for g in gaps),
                conservative_mask_ready_pairs=sum(g['conservative_mask_ready_pairs'] for g in gaps)),
            rows=mapped, epoch_or_source_gaps=gaps),
        current_grid=dict(logged_views=len(by_event['attue_control_view']), unique_grid_observations=len(grid_rows),
            wall_latency_ms={k: summary(v) for k, v in grid_metrics.items()},
            phase_thread_cpu_ms={k: summary(v) for k, v in grid_cpu.items()},
            phase_wall_ms={k: summary(v) for k, v in grid_wall.items()}),
        motion_and_exit=dict(feedback_rows=len(feedback),
            nonzero_feedback=sum(e['left_rpm'] != 0 or e['right_rpm'] != 0 for e in feedback),
            attue_write_rows=len(writes), nonzero_attue_writes=sum(e['left_rpm'] != 0 or e['right_rpm'] != 0 for e in writes),
            legacy_simulated_write_rows=len(legacy_writes),
            nonzero_legacy_writes=sum(e['left_rpm'] != 0 or e['right_rpm'] != 0 for e in legacy_writes),
            gesture_samples=len(by_event['gesture_sample']),
            gesture_labels=dict(Counter(str(e['label']) for e in by_event['gesture_sample'])),
            gesture_decision_states=dict(Counter(e['state'] for e in decisions)),
            gesture_decision_reasons=dict(Counter(e['reason'] for e in decisions)),
            gesture_faults=by_event['gesture_fault'], gesture_recovery_attempts=by_event['gesture_recovery_attempt'],
            terminal=terminal, shutdown=shutdown, end=by_event['attue_end'][-1],
            normal_recorded_exit=not terminal['faults'] and not shutdown['cleanup_errors']
                and not shutdown['unfinished_workers'] and shutdown['failure'] is None),
        replay_inventory=dict(scene_rows=len(scenes), scene_quality=dict(Counter(e['quality'] for e in scenes)),
            decoded_scene_arrays=[dict(kind=k[0], dtype=k[1], shape=list(k[2]), count=n) for k, n in arrays.items()],
            missing_or_undecodable_scene_files=errors, gray_index_rows=len(gray),
            gray_binary_bytes=gray_bytes, gray_index_ranges_valid=gray_ranges_valid,
            gray_index_contiguous_and_covers_binary=gray_contiguous,
            gray_shapes=dict(Counter(str((int(r['height']), int(r['width']))) for r in gray)),
            imu_rows=len(imu), imu_kinds=dict(Counter(r['kind'] for r in imu)),
            imu_provider_generations=dict(Counter(r['provider_generation'] for r in imu)),
            manifest_state=manifest['state'], manifest_write_status=manifest['write_status'],
            manifest_error=manifest['error'], manifest_pairing_status=pairing['status'],
            manifest_pairing_reasons=pairing['reasons'], manifest_pairing_counts=pairing['counts'],
            manifest_paired_interval_count=len(pairing['intervals']),
            scene_and_sidecar_gray_caps=len(scene_caps & gray_caps),
            scene_and_logged_map_caps=len(scene_caps & map_caps),
            scene_sidecar_and_logged_map_caps=len(scene_caps & gray_caps & map_caps),
            same_cap_gray_comparison=dict(compared_pixels=shared_gray_pixels,
                unequal_pixels=shared_gray_changed, max_absolute_difference=shared_gray_max_difference,
                interpretation='Scene full-gray PNG uses cvtColor; sidecar uses integer approximate luma. Same CAP and exposure do not imply byte-identical grayscale.'),
            camera_raw_index_present=(run/'camera_raw.frames.csv').exists(),
            available_replay=f'{len(scenes)} saved full-resolution gray+registered-depth pairs can be CPU-replayed on their own sparse timeline; {len(scene_caps & gray_caps)} share CAPs with sidecar gray. Only {len(scene_caps & map_caps)} saved scene CAPs match logged VIO results. Full raw input stream and original worker packet masks are not archived.',
            imu_replay=f'{len(gray)} decimated sidecar gray frames and {len(imu)} raw IMU rows; manifest marks {pairing["status"]} pairing ({pairing["counts"]["paired_images"]} paired images in {len(pairing["intervals"])} intervals). Original registered depth is not available for every sidecar gray frame.'),
        limitations=[
            'Original run observations only; no candidate estimator, NPU, camera, serial or motion execution was run.',
            'Map results are main-loop observations of latest worker output: 184 logged versus 186 completed. Gaps with completed delta >1 include an unlogged completion.',
            'Mask-ready counts are conservative evidence from already-emitted same-generation raw candidate boxes within 250ms at original pair publication. Original MappingInput.person_boxes and take_frame times were not logged.',
            'Phase CPU uses thread CPU time; phase wall uses monotonic wall time. Wall minus thread CPU does not identify a particular lock or wait, and other-thread computation may be excluded from thread CPU.',
            'Zero commands and feedback describe this recording; no global map accuracy or physical trajectory validation follows.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(run=result['run'], mapping_results=result['mapping']['logged_results'],
        epochs=result['mapping']['epoch_count'], wall_ms=result['mapping']['wall_latency_ms'],
        phase_cpu_ms=result['mapping']['phase_thread_cpu_ms'],
        epoch_gap_count=len(result['mapping']['epoch_or_source_gaps'])), indent=2))


if __name__ == '__main__':
    main()
