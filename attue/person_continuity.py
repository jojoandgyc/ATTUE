"""Feed size-only observations to a continuous, already selected MOT owner."""

from dataclasses import dataclass, replace
import math

from .perception import _valid_box


@dataclass(frozen=True)
class _TrialLink:
    owner: tuple
    capture_id: int
    captured_at: float
    bbox: tuple
    deadline: float

    def matches(self, target, stamp):
        return (self.owner == (target.session_id, target.binding, target.track_id)
                and (self.capture_id, self.captured_at, self.bbox)
                    == (target.capture_id, target.captured_at, target.bbox)
                and stamp <= self.deadline)


class DelayedPersonContinuation:
    def __init__(self, ordinary, owner_is_current, *, max_gap_s, trial_window_s=1.2):
        self.ordinary = ordinary
        self.owner_is_current = owner_is_current
        self.max_gap_s = max_gap_s
        self.trial_window_s = trial_window_s
        self._trial_link = None

    def select(self, qualified, observation_only, rejected, *, target, candidates,
               capture_id, captured_at, min_height, yaw_deg=None, yaw_epoch=None,
               reviewed_owner=False):
        selected = self.ordinary.select(qualified, observation_only, rejected, target=target, candidates=candidates,
            capture_id=capture_id, captured_at=captured_at, min_height=min_height, yaw_deg=yaw_deg,
            yaw_epoch=yaw_epoch, reviewed_owner=reviewed_owner)
        link, self._trial_link = self._trial_link, None
        if (selected[-1]['accepted'] or target is None or not target.detected
                or target.status != 'following' or target.track_id is None
                or target.appearance_status != 'supported' or target.lateral_source
                or target.resume_search_origin or target.withdrawal_kind or target.last_seen_at != target.captured_at
                or not target.capture_id < capture_id or len(candidates) != 1 or not _valid_box(target.bbox)):
            return selected
        gap = captured_at-target.captured_at
        # A qualified box after a scheduling gap may start an identity trial on
        # the same track. Ground the trial once in this normal detector result.
        ordinary_single = len(qualified) == 1 and not observation_only and not rejected
        seed = (ordinary_single and not target.provisional and self.max_gap_s < gap <= self.trial_window_s)
        trial = (target.provisional and target.reason == 'track_continuity' and link is not None
                 and link.matches(target, captured_at) and 0 < gap <= .60)
        delayed = not target.provisional and .60 < gap <= self.max_gap_s
        if not (seed or trial or delayed):
            return selected
        size_only = (not qualified and len(observation_only) == len(rejected) == 1
                     and rejected[0]['reason'] == 'min_height')
        if not (size_only or ordinary_single and (seed or trial)):
            return selected
        owner = candidates[0]
        detection = qualified[0] if ordinary_single else observation_only[0]
        if (not owner.observed or owner.ambiguous or owner.hits < 3 or owner.track_id != target.track_id
                or owner.capture_id != target.capture_id or owner.captured_at != target.captured_at
                or owner.bbox != target.bbox or not _valid_box(detection.bbox) or not .8 <= detection.confidence <= 1.):
            return selected
        previous, box = target.bbox, detection.bbox
        height = box[3]-box[1]
        if (not .015 < min(previous[0], box[0]) or max(previous[2], box[2]) >= .985
                or height < .8*min_height or not .8 <= height/(previous[3]-previous[1]) <= 1.25):
            return selected
        shift = 0.
        if yaw_deg is not None and owner.camera_yaw_deg is not None:
            if yaw_epoch is None or owner.camera_yaw_epoch != yaw_epoch:
                return selected
            shift = -(yaw_deg-owner.camera_yaw_deg)/self.ordinary.camera_hfov_deg
        if not math.isfinite(shift) or abs(shift) > .08:
            return selected
        previous = (previous[0]+shift, previous[1], previous[2]+shift, previous[3])
        from continuous_follow.tracking import box_iou

        if box_iou(previous, box) < (.35 if seed else .55) or not self.owner_is_current(target, capture_id, captured_at):
            return selected
        if seed or trial:
            # A later observation can advance the exact source link only. It
            # cannot renew the review window, restore a withdrawn binding or
            # authorize appearance learning.
            deadline = captured_at+self.trial_window_s if seed else link.deadline
            self._trial_link = _TrialLink((target.session_id, target.binding, target.track_id),
                                          capture_id, captured_at, box, deadline)
        if ordinary_single:
            return selected
        reason = ('provisional_owner_size_continuation' if trial else 'delayed_supported_person_size_continuation')
        resumed = replace(detection, continuation_track_id=target.track_id)
        return ([resumed], [], [], dict(accepted=True, reason=reason,
                track_id=target.track_id, source_capture_id=target.capture_id, capture_id=capture_id,
                captured_at=captured_at, gap_s=gap, bbox=list(box),
                confidence=detection.confidence, bypassed_filters=['min_height'], camera_shift_ratio=shift,
                identity_confirmed=False, learning_authorized=False))
