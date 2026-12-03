"""Offline, evidence-based frame changes between archived point-cloud segments."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from . import perception, pointcloud_reset
from .action_execution import motion_between_exposures
from .spatial_frames import compose_planar, inverse_planar


def prepare_alignment(run, segments, wheel_model=None):
    """Gather exact-exposure masks and trustworthy measured bridges in a single event-log pass."""
    if len(segments) < 2:
        return
    wanted = {}
    for seg in segments:
        for row, _ in seg["scenes"]:
            if row.get("person_boxes") is None:
                wanted.setdefault((row["cap"], row.get("color_exposure_s")), []).append(row)
    events = Path(run) / "events.jsonl"
    if not events.is_file():
        return
    feedback = []
    pending = []
    recovery = recovery_at = None
    unobserved = []
    quarantine = clock_rejected = None
    with events.open(encoding="utf-8") as stream:
        for line in stream:
            # Most rows describe motors/planning. Do not deserialize their bulky payloads.
            if not any(tag in line for tag in ('"target"', '"attue_feedback"', '"attue_guarded_partial_',
                                               '"attue_recovery"', '"attue_failure"', '"attue_motor_fault_snapshot"',
                                               '"attue_feedback_rejected"', '"attue_feedback_clock_recovered"')):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            name = event.get("event")
            if name == "attue_recovery":
                if event.get("phase") in ("begin", "quarantined") and quarantine is None:
                    quarantine = event.get("event_at", event.get("emitted_at", -math.inf))
                elif event.get("phase") == "standstill_verified" and quarantine is not None:
                    unobserved.append((quarantine, event.get("emitted_at", math.inf)))
                    quarantine = None
                continue
            if name == "attue_feedback_rejected":
                if clock_rejected is None:
                    clock_rejected = event.get("started_at", event.get("emitted_at", -math.inf))
                continue
            if name == "attue_feedback_clock_recovered" and clock_rejected is not None:
                unobserved.append((clock_rejected, event.get("emitted_at", math.inf)))
                clock_rejected = None
                continue
            if name in ("attue_failure", "attue_motor_fault_snapshot"):
                stamp = event.get("emitted_at", -math.inf)
                unobserved.append((stamp, math.inf))
                continue
            if name == "attue_feedback":
                feedback.append((event.get("sampled_at"), event.get("left_rpm"), event.get("right_rpm"),
                                 event.get("published_to_navigation") is True))
                continue
            if name == "attue_guarded_partial_stop_feedback" and recovery is not None:
                pending.append(event)
                continue
            if name == "attue_guarded_partial_recovery":
                phase = event.get("phase")
                if phase == "rollback_acknowledged":
                    if recovery_at is not None:
                        unobserved.append((recovery_at, event.get("emitted_at", math.inf)))
                    recovery, pending = event.get("sequence"), []
                    recovery_at = event.get("stopped_at", event.get("emitted_at", -math.inf))
                elif phase == "standstill_verified":
                    if (recovery is not None and event.get("sequence") == recovery and len(pending) >= 2
                            and event.get("zero_status_sequences") == [e.get("wire_sequence") for e in pending[-2:]]
                            and event.get("retained_coast_samples") == len(pending)-2
                            and all(e.get("left_rpm") == e.get("right_rpm") == 0 for e in pending[-2:])):
                        feedback.extend((e.get("sampled_at"), e.get("left_rpm"), e.get("right_rpm"), True)
                                        for e in pending)
                    elif recovery_at is not None:
                        unobserved.append((recovery_at, event.get("emitted_at", math.inf)))
                    recovery, recovery_at, pending = None, None, []
                continue
            target = event.get("target")
            if event.get("event") != "target" or not isinstance(target, dict):
                continue
            matches = wanted.get((target.get("capture_id"), target.get("captured_at")), ())
            if (not matches or not isinstance(event.get("candidates"), list)
                    or len({r["camera_generation"] for r in matches}) != 1):
                continue
            people = list(event["candidates"])
            for name in ("person_filter_rejections", "person_hypotheses"):
                extra = event.get(name)
                if isinstance(extra, list):
                    people.extend(item for item in extra if isinstance(item, dict) and "bbox" in item)
            if target.get("detected"):
                people.append(target)
            boxes = [person.get("bbox") if isinstance(person, dict) else None for person in people]
            if all(perception._valid_box(box) for box in boxes):
                for row in matches:
                    row["person_boxes"] = boxes

    unobserved.extend((t, math.inf) for t in (quarantine, clock_rejected, recovery_at) if t is not None)
    if wheel_model is not None:
        rows = sorted((r for r in feedback if isinstance(r[0], (int,float)) and math.isfinite(r[0])),
                      key=lambda r: r[0])
        times = [r[0] for r in rows]
        for before, after in zip(segments, segments[1:]):
            start, end = before["meta"]["last_exposure"], after["meta"]["first_exposure"]
            if any(lo <= end and start <= hi for lo, hi in unobserved):
                continue
            delta = _wheel_link(before["meta"], after["meta"], rows, times, wheel_model)
            if delta is not None:
                after["wheel_link_from_previous"] = delta
                after["_wheel_predecessor"] = (before["meta"]["file"], before["meta"]["last_exposure"])


def _wheel_link(prev, cur, rows, stamps, model):
    start, end = prev["last_exposure"], cur["first_exposure"]
    if prev["last_epoch"][0] != cur["first_epoch"][0] or not 0. < end-start <= 14.:
        return None
    first, last = bisect_right(stamps, start)-1, bisect_left(stamps, end)
    if first < 0 or last == len(rows):
        return None
    history = rows[first:last+1]
    if (any(not r[3] or not all(isinstance(v, (float,int)) and math.isfinite(v)
                                and abs(v) <= model.max_rpm for v in r[1:3]) for r in history)
            or any(not 0. < b[0]-a[0] <= .30+1e-9 for a,b in zip(history,history[1:]))):
        return None
    # Both endpoints are bracketed. Split on real encoder samples because the
    # live exposure integrator intentionally caps individual integrations at 600 ms.
    pose = prev["last_axle_pose"]
    for cut in [r[0] for r in history if start < r[0] < end] + [end]:
        try:
            step, _ = motion_between_exposures(history, start, cut, model)
        except ValueError:
            return None
        pose = compose_planar(pose, step)
        start = cut
    return pose


@dataclass
class _Features:
    cap: int
    stamp: float
    pose: tuple
    geom: object
    pixels: np.ndarray
    xyz: np.ndarray
    descriptors: np.ndarray


def _eligible(segment, epoch, boundary, *, latest):
    candidates = []
    for row, pose in segment["scenes"]:
        boxes = row.get("person_boxes")
        stamp = row["depth_exposure_s"]
        if ((row["camera_generation"], row["epoch"]) == epoch and
                isinstance(boxes, (tuple, list)) and all(perception._valid_box(b) for b in boxes)
                and abs(row.get("color_exposure_s", math.inf) - stamp) <= .04
                and abs(stamp-boundary) <= 14. and len(pose) == 3 and all(map(math.isfinite, pose))):
            candidates.append((row, pose))
    candidates.sort(key=lambda pair: pair[0]["depth_exposure_s"], reverse=latest)
    unique = {}
    for row, pose in candidates:
        unique.setdefault(row["cap"], (row, pose))
        if len(unique) >= 3:
            break
    return list(unique.values())


def _extract(run, row, pose, detector, mount):
    # Construct the filenames from the numeric archive keys, never from a stored path.
    cap, generation = int(row["cap"]), int(row["camera_generation"])
    prefix = Path(run) / "scenes" / f"{generation}-{cap}"
    files = [prefix.with_name(prefix.name + suffix) for suffix in ("-gray.png", "-depth-mm.png")]
    if not all(p.is_file() for p in files):
        return None
    gray, depth = (cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in files)
    if (gray is None or depth is None or gray.dtype != np.uint8 or depth.dtype != np.uint16
            or gray.ndim != 2 or depth.ndim != 2):
        return None
    geom = perception.camera_geometry(row["binding"], depth.shape)
    packet = SimpleNamespace(image=gray, depth_mm=depth, person_boxes=row["person_boxes"])
    pixels, descriptors = pointcloud_reset._features(packet, geom, detector)
    if descriptors is None or len(pixels) < 12:
        return None
    xyz, valid = pointcloud_reset._axle_points(pixels, packet, geom, mount)
    if valid.sum() < 12:
        return None
    return _Features(cap, row["depth_exposure_s"], pose, geom, pixels[valid], xyz[valid],
                     descriptors[valid])


def _vote(ref, query):
    seconds = query.stamp - ref.stamp
    if ref.geom != query.geom or not 0. < seconds <= 20.:
        return None
    pairs = pointcloud_reset._correspondences(ref.descriptors, query.descriptors)
    if len(pairs) < 12:
        return None
    i, j = pairs.T
    delta = pointcloud_reset._fit_motion(query.xyz[j], ref.xyz[i], query.pixels[j],
                                         (query.geom.height, query.geom.width), seconds)
    if delta is None:
        return None
    return compose_planar(compose_planar(ref.pose, delta), inverse_planar(query.pose))


def _agree(a, b):
    return (math.dist(a[:2], b[:2]) <= .12
            and abs(math.remainder(a[2] - b[2], 2*math.pi)) <= math.radians(4))


def _consensus(votes):
    # Only disjoint CAP pairs can corroborate a transform. Two plausible, distinct
    # alignments commonly occur in repetitive corridors; retain the frame break.
    supported = []
    for i, (ref, query, transform) in enumerate(votes):
        for other_ref, other_query, other in votes[i+1:]:
            if ref != other_ref and query != other_query and _agree(transform, other):
                supported.extend((transform, other))
    if not supported or any(not _agree(a, b) for i, a in enumerate(supported) for b in supported[i+1:]):
        return None
    return (sum(p[0] for p in supported)/len(supported), sum(p[1] for p in supported)/len(supported),
            math.atan2(sum(math.sin(p[2]) for p in supported), sum(math.cos(p[2]) for p in supported)))


def link_segments(run, previous, current, mount):
    """Return previous-segment-from-current-segment SE(2), or None for a disconnected frame."""
    prev, cur = previous["meta"], current["meta"]
    if current.get("_wheel_predecessor") == (prev["file"], prev["last_exposure"]):
        return current["wheel_link_from_previous"]
    a, b = tuple(prev["last_epoch"]), tuple(cur["first_epoch"])
    if not mount or a[0] != b[0] or not 0. < cur["first_exposure"]-prev["last_exposure"] <= 14.:
        return None
    refs = _eligible(previous, a, prev["last_exposure"], latest=True)
    queries = _eligible(current, b, cur["first_exposure"], latest=False)
    if min(len(refs), len(queries)) < 2:
        return None
    detector = cv2.SIFT_create(nfeatures=800, contrastThreshold=.015)

    def read(batch):
        frames = []
        for row, pose in batch:
            try:
                frame = _extract(run, row, pose, detector, mount)
            except (cv2.error, KeyError, ValueError, TypeError, OverflowError, IndexError):
                continue
            if frame is not None:
                frames.append(frame)
        return frames

    old, new = read(refs), read(queries)
    votes = []
    for ref in old:
        for query in new:
            transform = _vote(ref, query)
            if transform is not None:
                votes.append((ref.cap, query.cap, transform))
    return _consensus(votes)
