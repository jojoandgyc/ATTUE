"""Offline tracking of a single operator-selected identity in continuous local odometry.

Instantiate TargetTrack(selected_id). At each image exposure call
update(stamp_s, wheel_reference.at(stamp_s), observations) once. Each Observation
contains the detector/identity association and metric coordinates in the vehicle
frame, x forward and y left, already aligned at that exposure. Pass None for a
rejected depth/association measurement. A planner can distinguish a measured
odom position from a short extrapolation by examining TrackState.status. This
module has no hardware I/O and does not infer identity from spatial proximity.
"""
import math
from collections import deque
from dataclasses import dataclass
from itertools import combinations
from statistics import median
from typing import Optional, Tuple, Union

from .replay import transform


Identity = Union[str, int]
Point = Tuple[float, float]


@dataclass(frozen=True)
class Observation:
    identity: Optional[Identity]
    position: Optional[Point]


@dataclass(frozen=True)
class TrackState:
    status: str
    selected_id: Identity
    stamp_s: float
    segment: Optional[int]
    position: Optional[Point]
    velocity: Optional[Point]
    last_observed_s: Optional[float]
    reason: str


class TargetTrack:
    """Bounded, single-identity position and velocity in metres and metres/second.

    Velocity is the componentwise median of pairwise slopes over recent accepted
    observations. Predictions only advance from the last accepted measurement.
    Horizon and speed gate are offline experiment settings, not vehicle limits.
    """
    def __init__(self, selected_id, *, prediction_s=0.35, history_s=0.8,
                 max_speed_m_s=3.5, position_slack_m=0.15):
        if not all(math.isfinite(v) and v > 0 for v in (prediction_s, history_s, max_speed_m_s)):
            raise ValueError("prediction horizon, history length and speed bound must be positive")
        if not math.isfinite(position_slack_m) or position_slack_m < 0:
            raise ValueError("position slack must be finite and nonnegative")
        self.prediction_s = prediction_s
        self.history_s = history_s
        self.max_speed_m_s = max_speed_m_s
        self.position_slack_m = position_slack_m
        self._samples = deque(maxlen=16)
        self._segment = None
        self._time = None
        self.select(selected_id)

    def select(self, identity):
        """Explicit operator selection, also usable to reset a reused identity key."""
        if type(identity) not in (str, int) or (isinstance(identity, str) and not identity.strip()):
            raise ValueError("select requires a nonempty string or integer identity")
        self.selected_id = identity
        self._samples.clear()

    def _velocity(self):
        if len(self._samples) < 2:
            return None
        slopes = [((b[1]-a[1])/(b[0]-a[0]), (b[2]-a[2])/(b[0]-a[0]))
                  for a, b in combinations(self._samples, 2)]
        vx, vy = (median(axis) for axis in zip(*slopes))
        factor = self.max_speed_m_s / max(self.max_speed_m_s, math.hypot(vx, vy))
        return vx * factor, vy * factor

    def _state(self, status, reason, position=None, velocity=None):
        measured = self._samples[-1][0] if self._samples else None
        return TrackState(status, self.selected_id, self._time, self._segment,
                          position, velocity, measured, reason)

    def _missing(self, reason):
        if not self._samples:
            return self._state("unavailable", reason)
        stamp, x, y = self._samples[-1]
        elapsed = self._time - stamp
        if elapsed > self.prediction_s:
            return self._state("expired", reason)
        velocity = self._velocity()
        if velocity is not None:
            x += velocity[0] * elapsed
            y += velocity[1] * elapsed
        return self._state("predicted", reason, (x, y), velocity)

    def update(self, stamp_s, pose, observations=None):
        """One call per exposure, in strictly increasing time order.

        A gap in pose invalidates all old coordinates. The first exposure across
        an explicit segment change reports odom_reset; the following valid image
        can start the selected track in its new local frame.
        """
        if not math.isfinite(stamp_s) or (self._time is not None and stamp_s <= self._time):
            raise ValueError("image timestamps must be finite and strictly increasing")
        self._time = stamp_s
        if (pose is None or pose.segment is None
                or not all(math.isfinite(v) for v in (pose.x, pose.y, pose.yaw))):
            self._samples.clear()
            self._segment = None
            return self._state("odom_reset", "missing_odometry")
        previous_segment = self._segment
        self._segment = pose.segment
        if previous_segment is not None and previous_segment != self._segment:
            self._samples.clear()
            return self._state("odom_reset", "changed_odometry_segment")

        detections = list(observations) if observations is not None else []
        if not detections:
            return self._missing("no_observation")
        matches = [obs for obs in detections
                   if type(obs.identity) is type(self.selected_id) and obs.identity == self.selected_id]
        if len(matches) != 1:
            self._samples.clear()
            return self._state("identity_conflict", "ambiguous_or_missing_selected_identity")
        xy = matches[0].position
        if xy is None or len(xy) != 2 or not all(math.isfinite(v) for v in xy):
            return self._missing("invalid_position")
        x, y = transform(pose, *xy)
        if self._samples:
            last, previous_x, previous_y = self._samples[-1]
            dt = stamp_s - last
            if dt > self.prediction_s:
                self._samples.clear()
            elif math.hypot(x-previous_x, y-previous_y) > self.max_speed_m_s*dt + self.position_slack_m:
                return self._missing("position_jump")
        while self._samples and stamp_s-self._samples[0][0] > self.history_s:
            self._samples.popleft()
        self._samples.append((stamp_s, x, y))
        return self._state("observed", "selected_observation", (x, y), self._velocity())
