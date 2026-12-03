#!/usr/bin/env python3
"""Event eligibility model only: original arrivals, bounded late detector join.

No pixel arrays, estimator, hardware, NPU, worker runtime or timing benchmark
are executed. A model dispatch means a mailbox offer, never a processed pose.
"""
import argparse
from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


DEFAULT_RUN = Path('/home/topeet/Desktop/ATTUE/runs/run_20261123_135027_df4ee8e7')
WAIT_S = .100
MAX_PENDING = 4
MAX_MASK_AGE_S = .250
MAX_SOURCE_GAP_US = 350000


@dataclass(frozen=True)
class Packet:
    ordinal: int
    generation: int
    cap: object
    source_s: float
    color_device_us: int
    depth_device_us: int
    arrival_s: float

    @property
    def key(self):
        return (self.generation, self.cap)

    @property
    def source_order(self):
        return (self.generation, self.color_device_us, self.cap)


@dataclass(frozen=True)
class Detector:
    ordinal: int
    generation: int
    cap: int
    source_s: float
    arrival_s: float
    box_count: int


def percentiles(values):
    if not values:
        return {'n': 0}
    return dict(n=len(values), **dict(zip(('min', 'p50', 'p95', 'max'),
        map(float, np.percentile(values, (0, 50, 95, 100))))))


def qualifying(packet, detector):
    return (packet.cap is not None and detector.generation == packet.generation
        and detector.cap <= packet.cap and detector.source_s <= packet.source_s
        and packet.source_s-detector.source_s <= MAX_MASK_AGE_S)


def read_events(run):
    path = run/'events.jsonl'
    events = [json.loads(line) for line in path.open()]
    captures = {e['capture_id']: e for e in events if e['event'] == 'capture'}
    capture_keys = {(int(e['camera_timing']['capture_generation']),
        int(e['camera_timing']['color_device_us'])): e for e in captures.values()}
    packets, detectors = [], []
    original_pairs = [e for e in events if e['event'] == 'camera_registered_pair'
        and e.get('status') == 'published']
    # The first recorded registered publication is immutable. A later read,
    # callback or retry must not extend its original deadline.
    first_ready = {}
    for e in original_pairs:
        key = (int(e['capture_generation']), int(e['color_device_us']), int(e['depth_device_us']))
        first_ready[key] = min(first_ready.get(key, float('inf')), e['registered_published_monotonic'])
    for ordinal, event in enumerate(original_pairs):
        generation = int(event['capture_generation'])
        capture = capture_keys.get((generation, int(event['color_device_us'])))
        cap = capture['capture_id'] if capture else None
        source = capture['captured_at'] if capture else event['source_monotonic']
        if capture is not None:
            assert source == event['source_monotonic'], 'original source key mismatch'
        ready_key = (generation, int(event['color_device_us']), int(event['depth_device_us']))
        packets.append(Packet(ordinal, generation, cap, source,
            int(event['color_device_us']), int(event['depth_device_us']), first_ready[ready_key]))
    for ordinal, event in enumerate(e for e in events if e['event'] == 'target'):
        target = event['target']
        capture = captures.get(target['capture_id'])
        if capture is None:
            raise ValueError('cannot infer detector generation without original capture')
        detectors.append(Detector(ordinal, int(capture['camera_timing']['capture_generation']),
            int(target['capture_id']), target['captured_at'], event['emitted_at'],
            len(event.get('candidates', []))))
    return packets, detectors, hashlib.sha256(path.read_bytes()).hexdigest()


def source_gap_report(deliveries, packets):
    gaps, hosts, breaks = [], [], []
    for before, after in zip(deliveries, deliveries[1:]):
        a, b = packets[before['packet_ordinal']], packets[after['packet_ordinal']]
        if a.generation != b.generation:
            continue
        gap_us = b.color_device_us-a.color_device_us
        assert gap_us > 0 and b.cap > a.cap and b.source_s > a.source_s
        gaps.append(gap_us*.001)
        hosts.append((b.source_s-a.source_s)*1000)
        if gap_us > MAX_SOURCE_GAP_US or b.source_s-a.source_s > .350:
            breaks.append(dict(before_cap=a.cap, after_cap=b.cap,
                original_device_source_gap_ms=gap_us*.001,
                original_host_source_gap_ms=(b.source_s-a.source_s)*1000))
    return dict(original_device_source_gap_ms=percentiles(gaps),
        original_host_source_gap_ms=percentiles(hosts),
        count_over_350ms=len(breaks), gaps_over_350ms=breaks)


def model(packets, detectors, *, wait_s, max_pending, late_policy):
    pending = OrderedDict()
    arrived = []
    outcomes = {p.ordinal: dict(packet_ordinal=p.ordinal, cap=p.cap, generation=p.generation,
        ever_waiting=False) for p in packets}
    deliveries = []
    head = None
    max_seen_generation = -1
    peak_pending = 0
    peak_before_bound = 0
    # At exact ties, arrived detector evidence is admitted before raw packet
    # selection, and before expiration, so the 100ms endpoint is inclusive.
    timeline = [(d.arrival_s, 0, d.ordinal, d) for d in detectors]
    timeline += [(p.arrival_s, 1, p.ordinal, p) for p in packets]
    if wait_s:
        timeline += [(p.arrival_s+wait_s, 2, p.ordinal, p) for p in packets]
    timeline.sort(key=lambda row: row[:3])

    def finish(packet, status, now, **extra):
        row = outcomes[packet.ordinal]
        assert 'status' not in row, ('source finalized twice', packet.ordinal, status)
        row.update(status=status, finished_s=now, **extra)
        pending.pop(packet.ordinal, None)

    def can_advance(packet):
        return (head is None or packet.generation > head.generation or
            (packet.generation == head.generation and packet.cap > head.cap
             and packet.color_device_us > head.color_device_us and packet.source_s > head.source_s))

    def latest_mask(packet):
        return next((d for d in reversed(arrived) if qualifying(packet, d)), None)

    def dispatch(packet, detector, now, category):
        nonlocal head
        assert can_advance(packet)
        assert qualifying(packet, detector) and detector.arrival_s <= now
        assert now <= packet.arrival_s+wait_s if category == 'late' else now == packet.arrival_s
        finish(packet, category, now, detector_ordinal=detector.ordinal)
        deliveries.append(dict(packet_ordinal=packet.ordinal, generation=packet.generation,
            cap=packet.cap, offered_s=now, category=category,
            original_source_s=packet.source_s, original_color_device_us=packet.color_device_us,
            original_depth_device_us=packet.depth_device_us, original_registered_arrival_s=packet.arrival_s,
            wait_after_original_registered_ms=(now-packet.arrival_s)*1000,
            detector_ordinal=detector.ordinal, detector_cap=detector.cap,
            detector_source_s=detector.source_s, detector_arrival_s=detector.arrival_s,
            source_to_mask_source_age_ms=(packet.source_s-detector.source_s)*1000))
        head = packet
        # A newer eligible source always advances the head immediately. Older
        # unmatched packets cannot subsequently move the head backwards.
        for old in list(pending.values()):
            if not can_advance(old):
                finish(old, 'head_skipped', now, passed_by_cap=packet.cap)

    for now, kind, _, value in timeline:
        if kind == 0:
            arrived.append(value)
            candidates = [(p, latest_mask(p)) for p in pending.values()]
            candidates = [(p, d) for p, d in candidates if d is not None and
                now <= p.arrival_s+wait_s and can_advance(p)]
            candidates.sort(key=lambda pair: pair[0].source_order)
            if late_policy == 'newest_only':
                candidates = candidates[-1:]
            for packet, detector in candidates:
                if packet.ordinal in pending and can_advance(packet):
                    dispatch(packet, detector, now, 'late')
        elif kind == 1:
            packet = value
            if packet.cap is None:
                finish(packet, 'capture_unmatched', now)
                continue
            if abs(packet.depth_device_us-packet.color_device_us) > 4000:
                finish(packet, 'pair_skew_rejected', now)
                continue
            if packet.generation < max_seen_generation:
                finish(packet, 'generation_skipped', now)
                continue
            if packet.generation > max_seen_generation:
                for old in list(pending.values()):
                    finish(old, 'generation_skipped', now)
                max_seen_generation = packet.generation
            if not can_advance(packet):
                finish(packet, 'head_skipped', now, passed_by_cap=head.cap)
                continue
            detector = latest_mask(packet)
            if detector is not None:
                dispatch(packet, detector, now, 'immediate')
            elif not wait_s:
                finish(packet, 'unqualified_at_arrival', now)
            else:
                outcomes[packet.ordinal]['ever_waiting'] = True
                outcomes[packet.ordinal]['waiting_since_s'] = now
                outcomes[packet.ordinal]['deadline_s'] = packet.arrival_s+wait_s
                pending[packet.ordinal] = packet
                peak_before_bound = max(peak_before_bound, len(pending))
                while len(pending) > max_pending:
                    oldest = next(iter(pending.values()))
                    finish(oldest, 'overwritten', now, replaced_by_cap=packet.cap)
                peak_pending = max(peak_pending, len(pending))
        elif value.ordinal in pending:
            finish(value, 'expired', now)
        assert len(pending) <= max_pending
    assert not pending
    assert all('status' in row for row in outcomes.values())
    counts = Counter(row['status'] for row in outcomes.values())
    status_counts = {name: counts[name] for name in ('immediate', 'late', 'expired',
        'overwritten', 'head_skipped', 'unqualified_at_arrival', 'capture_unmatched',
        'pair_skew_rejected', 'generation_skipped')}
    return dict(wait_ms=wait_s*1000, max_pending=max_pending, late_policy=late_policy,
        qualified_mailbox_offers=len(deliveries), outcome_counts=status_counts,
        additional_qualified_late=counts['late'], peak_pending=peak_pending,
        peak_pending_before_bound=peak_before_bound,
        ever_waiting_count=sum(row['ever_waiting'] for row in outcomes.values()),
        ever_waiting_caps=[row['cap'] for row in outcomes.values() if row['ever_waiting']],
        expired_caps=[row['cap'] for row in outcomes.values() if row['status'] == 'expired'],
        overwritten_caps=[row['cap'] for row in outcomes.values() if row['status'] == 'overwritten'],
        head_skipped_caps=[row['cap'] for row in outcomes.values() if row['status'] == 'head_skipped'],
        source_gaps=source_gap_report(deliveries, packets),
        pending_wait_ms=percentiles([d['wait_after_original_registered_ms'] for d in deliveries if d['category'] == 'late']),
        deliveries=deliveries, packet_outcomes=list(outcomes.values()))


def independent_deadline_eligibility(packets, detectors):
    """One deadline per packet, without capacity or monotonic-head competition."""
    selected = []
    for packet in sorted(packets, key=lambda p: p.source_order if p.cap is not None else (p.generation, p.color_device_us, -1)):
        if packet.cap is None or abs(packet.depth_device_us-packet.color_device_us) > 4000:
            continue
        masks = [d for d in detectors if d.arrival_s <= packet.arrival_s+WAIT_S and qualifying(packet, d)]
        if masks:
            selected.append(dict(packet_ordinal=packet.ordinal))
    return dict(qualified_packets=len(selected), source_gaps=source_gap_report(selected, packets),
        meaning='Independent eligibility upper comparison for these exact clocks; ignores bounded retention and head skips.')


def audit(run):
    packets, detectors, events_sha = read_events(run)
    immediate = model(packets, detectors, wait_s=0., max_pending=MAX_PENDING, late_policy='source_order')
    bounded = model(packets, detectors, wait_s=WAIT_S, max_pending=MAX_PENDING, late_policy='source_order')
    newest = model(packets, detectors, wait_s=WAIT_S, max_pending=MAX_PENDING, late_policy='newest_only')
    independent = independent_deadline_eligibility(packets, detectors)
    checks = dict(original_pairs_959=len(packets) == 959, detector_events_188=len(detectors) == 188,
        immediate_count_341=immediate['qualified_mailbox_offers'] == 341,
        every_pair_accounted=all(sum(m['outcome_counts'].values()) == len(packets) for m in (immediate, bounded, newest)),
        bounded_pending=bounded['peak_pending'] <= MAX_PENDING,
        no_deadline_extension=all(d['wait_after_original_registered_ms'] <= 100.00000001 for d in bounded['deliveries']),
        no_head_backwards=all(b['original_color_device_us'] > a['original_color_device_us'] and b['cap'] > a['cap']
            for a, b in zip(bounded['deliveries'], bounded['deliveries'][1:])),
        original_source_preserved=all(packets[d['packet_ordinal']].source_s == d['original_source_s']
            and packets[d['packet_ordinal']].color_device_us == d['original_color_device_us']
            and packets[d['packet_ordinal']].depth_device_us == d['original_depth_device_us']
            and packets[d['packet_ordinal']].arrival_s == d['original_registered_arrival_s']
            for d in bounded['deliveries']),
        eligibility_below_independent_count=bounded['qualified_mailbox_offers'] <= independent['qualified_packets'])
    return dict(schema='attue.recorded_event_eligibility1350.v1', run=str(run), events_sha256=events_sha,
        method='Pure chronological event qualification; no CPU/PnP/hardware/model performance measurement.',
        assumptions=[
            'All 959 original published registrations are accounted for; one has no recorded original capture CAP and is skipped rather than inventing a CAP.',
            'Packet source is original capture captured_at; it equals registered source_monotonic for all 958 joined pairs. Generation and color/depth device clocks remain original.',
            'Packet arrival/deadline anchor is the earliest original registered_published_monotonic for its unchanged physical pair. Image callback, late read and target receipt cannot refresh it.',
            'Detector arrival is original target.emitted_at, a conservative after-hub-event timestamp. target_published_at is earlier and is not substituted for arrival to the ATTUE event tap.',
            'A known detector observation, including an empty candidate list, qualifies only within the same generation, detector CAP <= packet CAP, detector source <= packet source and source age <=250ms.',
            'Eligible new packets are offered immediately. Unmatched packets wait at most100ms from original arrival; at most4 are retained. Overflow drops the oldest pending packet.',
            'On detector arrival the primary model offers all now-qualified pending packets in source order (at most4 mailbox offers), without executing any pixel, grid or VIO work.',
            'Each offer advances a strictly monotonic CAP/device/source head; pending packets already passed by that head are skipped. No original depth is synthesized and no source clock is rewritten.',
            'Exact event ties admit detector before raw packet before expiration; a detector at the100ms endpoint is allowed.',
            'The alternate model offers only the newest eligible pending source per detector arrival, then skips passed older sources.',
        ],
        inputs=dict(original_registered_pairs=len(packets), original_detector_events=len(detectors),
            joined_original_capture_packets=sum(p.cap is not None for p in packets),
            pair_skew_within_4ms=sum(abs(p.depth_device_us-p.color_device_us) <= 4000 for p in packets),
            source_generations=sorted({p.generation for p in packets}),
            packet_inventory=[dict(packet_ordinal=p.ordinal, generation=p.generation, cap=p.cap,
                source_s=p.source_s, color_device_us=p.color_device_us, depth_device_us=p.depth_device_us,
                original_registered_arrival_s=p.arrival_s) for p in packets],
            detector_inventory=[dict(detector_ordinal=d.ordinal, generation=d.generation, cap=d.cap,
                source_s=d.source_s, original_detector_arrival_s=d.arrival_s,
                raw_candidate_box_count=d.box_count) for d in detectors]),
        immediate=immediate, bounded_source_order=bounded, bounded_newest_only=newest,
        independent_100ms_eligibility=independent,
        director_reported_comparison=dict(provided_reference='745 eligible /301ms source gap; exact statistic/clock recipe not supplied to this audit.',
            reproduced=False, primary_model_qualified=bounded['qualified_mailbox_offers'],
            newest_model_qualified=newest['qualified_mailbox_offers'],
            interpretation='These explicit original-arrival models do not establish the supplied745 figure; no count is forced to match it.'),
        checks=checks, passed=all(checks.values()),
        limitations=[
            'These are ideal event qualification/mailbox offers, not worker processing, PnP success, control readiness or measured vehicle output.',
            'The primary model has zero scheduling delay on actual detector arrival. A real10ms retry phase, thread scheduling, mailbox overwrite, shutdown or stale result rejection can reduce outputs.',
            'The run has no pixels/depth for the complete raw stream. No complete original-pixel replay or candidate real-vehicle performance is claimed.',
            'Registered publication and detector event emission are recorded timestamps; exact ATTUE hub ingress timestamps are absent for most packets, so the clock convention is explicit rather than presented as exact callback execution timing.',
            'The primary source-order model happens not to overflow four packets or head-skip on this recording; zero counts are observations of this model, not general guarantees.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.run)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    names = ('immediate', 'bounded_source_order', 'bounded_newest_only')
    print(json.dumps(dict(passed=report['passed'], models={name: {k: report[name][k] for k in
        ('qualified_mailbox_offers', 'outcome_counts', 'peak_pending', 'ever_waiting_count', 'source_gaps')}
        for name in names}), indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
