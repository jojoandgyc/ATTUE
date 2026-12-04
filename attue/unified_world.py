"""Time-aligned axle, target and follow station in a continuous planar map.

Wheel measurements anchor the execution frame. An RGB-D odometry reset
changes the visual-to-map alignment, without moving that frame. A gap in
wheel sampling is reconciled only between measured endpoints with bounded
motion disagreement. Unobserved motion outside that budget starts a new
scope. No image processing or device I/O here.
"""
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, replace
import math
import threading
from typing import NamedTuple

from .planner import Pose, Segment
from .live_sensor import MAP_OBSERVATION_HORIZON_S as _OBSERVATION_HORIZON
from .spatial_frames import BASE, GYRO, apply_planar, compose_planar, inverse_planar
from .swept_geometry import MEASURED_BODY


_ZERO = (0., 0., 0.)
_WHEEL_GAP = .30
_WHEEL_HOLD = .15
_BRIDGE_MAX_DT = .50
# Coordinate retention may exceed the clearance of an individual route. The
# route controller and historical occupancy use the full per-reference error.
_BRIDGE_CORNER_LIMIT_M = .20
_BRIDGE_TRAVEL_LIMIT_M = .25
_BRIDGE_VISUAL_MARGIN_S = .05
_VISUAL_STILL_HORIZON_S = 1.50
_VISUAL_STILL_MAX_STEP_S = .20
_VISUAL_STILL_PATH_M = .04
_VISUAL_STILL_TURN_RAD = math.radians(2.5)
_EDGE_ALIGNMENT_AGE_S = .35
_EDGE_ALIGNMENT_HORIZON_S = .55
_EDGE_ALIGNMENT_TURN = math.radians(12.)
_DEFAULT_CAMERA_XY = (1., 0.)
FOLLOW_COURSE_MAX_AGE_S = .45
_COURSE_HISTORY_S = .60
_COURSE_MIN_SPAN_S = .25
_COURSE_LOOKAHEAD_S = .95
_COURSE_MAX_EXTENSION_M = .80
_MIN_COURSE_RANGE_M = .60


@dataclass(frozen=True)
class WorldGoal:
    epoch: tuple
    identity: object
    mode: str
    pose: tuple
    target_xy: tuple | None
    station_xy: tuple
    heading: float
    direction: int
    seen_at: float
    evidence_at: float
    valid_until: float
    cap: int
    evidence_kind: str = 'metric'
    camera_xy: tuple = _DEFAULT_CAMERA_XY
    course_velocity: tuple | None = None
    follow_distance_m: float | None = None
    measured_station_xy: tuple | None = None
    captured_range_m: float | None = None


@dataclass(frozen=True)
class WheelGapDecision:
    epoch: tuple
    start_s: float
    end_s: float
    retained: bool
    reason: str
    distance_error_m: float | None = None
    yaw_error_rad: float | None = None
    corner_error_m: float | None = None
    gyro_used: bool = False
    visual_used: bool = False


class _WheelKnot(NamedTuple):
    stamp: float
    pose: tuple
    speed: float
    yaw_rate: float
    used_gyro: bool
    interval_distance: float
    total_travel: float


def _advance(pose, distance, angle):
    result = Segment(distance, angle).advance(Pose(*pose))
    return result.x, result.y, result.yaw


class UnifiedWorld:
    """One bounded pose timeline and one observed target, scoped to a camera generation."""

    def __init__(self, wheel_model, follow_distance=1.4, camera_xy=_DEFAULT_CAMERA_XY, search_after_s=10.,
                 *, moving_follow=False):
        self.model = wheel_model
        self.follow_distance = float(follow_distance)
        self.camera_xy = tuple(map(float, camera_xy))
        self.search_after_s = float(search_after_s)
        self.moving_follow = moving_follow
        if (len(self.camera_xy) != 2 or
                not all(map(math.isfinite, (*self.camera_xy, self.follow_distance, self.search_after_s))) or
                min(self.follow_distance, self.search_after_s) <= 0):
            raise ValueError('invalid follow station or exploration interval')
        self._lock = threading.RLock()
        self._generation = None
        self._segment = 0
        self._wheel_head = -math.inf
        self._wheels = deque(maxlen=512)
        self._gyro = deque(maxlen=512)
        self._imu_source = None
        self._imu_tf = None
        self._gyro_axis = None
        self._corrections = deque(maxlen=512)
        self.wheel_gap_decision = None
        self._gap_events = deque(maxlen=64)
        self._reset_segment()

    def _reset_segment(self):
        # Publish the fence before clearing any old coordinates. Wheel updates
        # publish a nonempty interval only after the whole batch is committed.
        epoch = None if self._generation is None else (self._generation, self._segment)
        self._wheel_coverage = (epoch, math.inf, -math.inf)
        # Immutable sample-bounded history for readers in the send path.
        self._gap_history = (epoch, -math.inf, ())
        self._last_wheel_pair = None
        self._visual_samples = deque(maxlen=64)
        self._wheels.clear()
        self._corrections.clear()
        self._visual_epoch = self._visual_alignment = None
        self._visual_stamp = -math.inf
        self._metric = self._sighting = self._loss = None
        self._course_samples = deque(maxlen=16)
        self._course_velocity = None
        self._metric_head = -math.inf

    @property
    def epoch(self):
        return self._wheel_coverage[0]

    def has_pose_at(self, stamp, epoch):
        """Whether pose_at can resolve this instant, without interpolating a pose.

        Gyro and visual corrections change coordinates but never the time
        interval covered by a wheel segment. Read one immutable publication.
        """
        frame, oldest, newest = self._wheel_coverage
        return frame == epoch and math.isfinite(stamp) and oldest <= stamp <= newest + _WHEEL_HOLD + 1e-9

    def gap_map_error(self, epoch, since, until=None):
        """Relative translation/yaw uncertainty from sample gaps crossed by an observation.

        Charge the full transition even if an observation lies inside it. Later
        metres travelled convert angular disagreement into position uncertainty.
        Ordinary queries outside a gap need only an immutable snapshot.
        """
        frame, forgotten, entries = self._gap_history
        if frame != epoch or not isinstance(since, (int,float)) or math.isnan(since) or since < forgotten:
            return math.inf, math.inf
        if until is not None and (not math.isfinite(until) or until < since):
            return math.inf, math.inf
        if since == until:
            return 0., 0.
        if not entries or since >= entries[-1][0].end_s or (until is not None and until <= entries[0][0].start_s):
            return 0., 0.
        with self._lock:
            frame, forgotten, entries = self._gap_history
            if frame != epoch or since < forgotten or not self._wheels:
                return math.inf, math.inf
            # Locate distance along the wheel timeline, rather than guessing
            # travel from net displacement (out-and-back travel counts).
            query = self._wheels[-1][0] if until is None else until
            idx = bisect_right(self._wheels, query, key=lambda row: row[0])-1
            if idx < 0:
                return math.inf, math.inf
            knot = self._wheels[idx]
            travel = knot.total_travel
            if idx+1 < len(self._wheels):
                nxt = self._wheels[idx+1]
                travel += abs(nxt.interval_distance) * (query-knot.stamp) / (nxt.stamp-knot.stamp)
            else:
                travel += abs(knot.speed) * max(0.,query-knot.stamp)
            distance = yaw = 0.
            for gap, odometer in entries:
                if gap.end_s > since and gap.start_s < query:
                    chord = 2.*math.sin(gap.yaw_error_rad*.5)
                    distance += gap.distance_error_m + max(0., travel-odometer)*chord
                    yaw += gap.yaw_error_rad
            return distance, yaw

    def gap_pose_error(self, epoch, since, until=None):
        distance, yaw = self.gap_map_error(epoch, since, until)
        return distance + 2.*MEASURED_BODY.radius*math.sin(min(math.pi, yaw)*.5)

    def recent_wheel_bridges(self, epoch, since, until=None):
        frame, _, entries = self._gap_history
        if epoch != frame or (until is not None and until <= since):
            return ()
        return tuple(event for event, _ in entries if event.end_s > since and
                     (until is None or event.start_s < until))

    def drain_wheel_gap_decisions(self):
        with self._lock:
            items = tuple(self._gap_events)
            self._gap_events.clear()
            return items

    def _note_gap(self, decision):
        self.wheel_gap_decision = decision
        self._gap_events.append(decision)

    @property
    def metric_owner(self):
        with self._lock:
            return self._metric[0].identity if self._metric is not None else None

    def missing_goal_reason(self, now, owner, loss, bearing):
        """Describe the inputs to an empty publication, without recomputing a goal."""
        with self._lock:
            if self._metric is None:
                return 'no_metric_target'
            person = self._metric[0]
            if loss is not None:
                return ('detector_evidence_expired' if now >= loss.loss_s + _OBSERVATION_HORIZON
                        else 'no_usable_direction_from_observation')
            if owner != person.identity:
                return 'awaiting_compatible_owner_or_loss_evidence'
            if now >= person.exposure_s + _OBSERVATION_HORIZON:
                return 'metric_expired' if bearing is None else 'metric_expired_without_new_alignment'
            return 'metric_not_yet_available_at_query_time'

    def set_generation(self, generation):
        if generation is None:
            return False
        with self._lock:
            if self._generation is not None and generation <= self._generation:
                return False
            self._generation, self._segment = generation, 0
            self._reset_segment()
            self._gyro.clear()
            self._imu_source = self._imu_tf = self._gyro_axis = None
            return True

    def clear_target(self):
        """Retire the old association; a duplicate old measurement cannot restore it."""
        with self._lock:
            self._metric = self._sighting = self._loss = None
            self._course_samples.clear()
            self._course_velocity = None

    def invalidate_motion(self, stamp=None):
        """Unobserved axle travel cannot be reconstructed across a driver fault."""
        with self._lock:
            if stamp is not None and not math.isfinite(stamp):
                raise ValueError('invalid feedback fault timestamp')
            if stamp is not None:
                self._wheel_head = max(self._wheel_head, stamp)
            self._segment += 1
            self._reset_segment()
            self._gyro.clear()

    def integrate_guarded_stop(self, epoch, cancelled_at, verified_at, rows, rpm_limit):
        """Retain coordinates only for an unbroken measured coast ending in two zeros."""
        with self._lock:
            if (epoch != self.epoch or not self._wheels or len(rows) < 2
                    or rows[-2][1:3] != (0., 0.) or rows[-1][1:3] != (0., 0.)
                    or not all(map(math.isfinite, (cancelled_at, verified_at, rpm_limit)))
                    or rpm_limit <= 0. or self._wheel_head > cancelled_at
                    or rows[0][0] <= cancelled_at or not 0. <= verified_at-rows[-1][0] <= _WHEEL_HOLD):
                return False
            previous = self._wheel_head
            for stamp, left, right, accepted in rows:
                if (accepted is not True or not all(map(math.isfinite, (stamp, left, right)))
                        or not 0. < stamp-previous <= _WHEEL_GAP + 1.e-9
                        or max(abs(left), abs(right)) > rpm_limit):
                    return False
                previous = stamp
            self.update_wheels(rows)
            return self.epoch == epoch

    def update_imu(self, samples, sensor_tf):
        """Use only calibrated, timestamped base-up gyro rates (rad/s)."""
        with self._lock:
            if sensor_tf is None or sensor_tf.generation != self._generation:
                return
            if sensor_tf is not self._imu_tf:
                self._imu_tf = sensor_tf
                self._gyro.clear()
                try:
                    self._gyro_axis = tuple(sensor_tf.lookup(BASE, GYRO)[2, :3])
                except ValueError:
                    self._gyro_axis = None
            if self._gyro_axis is None:
                return
            before = self._gyro[-1][0] if self._gyro else -math.inf
            for sample in samples:
                if (sample.kind != 'gyro' or sample.camera_generation != self._generation or
                        sample.imu_generation < (self._imu_source if self._imu_source is not None else 0) or
                        not all(map(math.isfinite, (sample.exposure_s, *sample.xyz)))):
                    continue
                if self._imu_source != sample.imu_generation:
                    self._imu_source = sample.imu_generation
                    self._gyro.clear()
                if not self._gyro or sample.exposure_s > self._gyro[-1][0]:
                    rate = sum(a*b for a, b in zip(self._gyro_axis, sample.xyz))
                    self._gyro.append((sample.exposure_s, rate))
            if self._gyro and self._gyro[-1][0] > before:
                self._refine_wheel_turns()

    def _refine_wheel_turns(self):
        # Feedback is published immediately; a measured gyro sample bracketing
        # its timestamp usually arrives in the next batch. Refine only recent
        # unfinished intervals, carrying the correction into subsequent knots.
        wheels = self._wheels
        if len(wheels) < 2:
            return
        first = max(1, bisect_right(wheels,wheels[-1][0]-.6,key=lambda row:row[0]))
        changed_since = None
        previous_old = wheels[first-1][1]
        for i in range(first,len(wheels)):
            a, previous = wheels[i-1][:2]
            b, old, next_v, next_w, used, distance, travel = wheels[i]
            # An accepted gap already records the rotation and the uncertainty
            # used to approve its coordinate bridge. Do not retrospectively
            # change that decision on a late gyro batch.
            turn = None if used or b-a > _WHEEL_GAP+1e-9 else self._gyro_turn(a,b)
            if turn is not None:
                changed_since = a if changed_since is None else changed_since
            if changed_since is not None:
                angle = old[2]-previous_old[2] if turn is None else turn
                refined = _advance(previous, distance, angle)
                wheels[i] = _WheelKnot(b,refined,next_v,next_w,used or turn is not None,distance,travel)
            previous_old = old
        if changed_since is not None:
            self._reproject_target(changed_since)

    def _reproject_target(self, changed_since):
        if self._metric is not None:
            person, _, _, seen = self._metric
            if person.exposure_s >= changed_since:
                pose = self.pose_at(person.exposure_s)
                if pose is not None:
                    self._metric = person, apply_planar(pose, person.xy), pose, seen
            if self._course_samples and self._course_samples[-1].exposure_s >= changed_since:
                self._update_course_velocity()

    def _gyro_turn(self, start, end, *, absolute=False):
        # A gyro interval must have real samples at both ends. Missing,
        # late or gapped gyro data falls back to the measured wheel turn.
        dt = end-start
        if not self._gyro or dt <= 0 or self._gyro[-1][0] < end or self._gyro[0][0] > start:
            return None
        samples = self._gyro
        i = bisect_right(samples, start, key=lambda row: row[0])-1
        total = 0.
        for j in range(i+1, len(samples)):
            a, wa = samples[j-1]
            b, wb = samples[j]
            if b-a > .030000001:
                return None
            lo, hi = max(start, a), min(end, b)
            # Integral of a linearly interpolated angular rate over the overlap.
            mean = wa + (wb-wa)*((lo+hi)*.5-a)/(b-a)
            if absolute:
                rate_lo = wa + (wb-wa)*(lo-a)/(b-a)
                rate_hi = wa + (wb-wa)*(hi-a)/(b-a)
                # Split at the zero crossing of the interpolated gyro rate.
                mean = ((rate_lo**2+rate_hi**2)/(2.*abs(rate_hi-rate_lo))
                        if rate_lo*rate_hi < 0 else abs(mean))
            total += mean*(hi-lo)
            if b >= end:
                return total
        return None

    def _visual_gap_samples(self, start, end):
        """Measured background poses spanning the wheel interval in one visual frame."""
        if self._visual_epoch is None or not self._visual_samples:
            return ()
        samples = tuple(self._visual_samples)
        i = min(range(len(samples)), key=lambda i: abs(samples[i][0]-start))
        j = min(range(len(samples)), key=lambda i: abs(samples[i][0]-end))
        window = samples[i:j+1]
        if (i >= j or abs(start-samples[i][0]) > _BRIDGE_VISUAL_MARGIN_S
                or abs(end-samples[j][0]) > _BRIDGE_VISUAL_MARGIN_S
                or any(epoch != self._visual_epoch for _,epoch,_ in window)):
            return ()
        return window

    @staticmethod
    def _visual_gap_motion(samples, start, end, v0, w0, v1, w1):
        if not samples:
            return None
        a, b = samples[0], samples[-1]
        delta = compose_planar(inverse_planar(a[2]), b[2])
        prefix = _advance(_ZERO, v0*(a[0]-start), w0*(a[0]-start))
        suffix = _advance(_ZERO, v1*(end-b[0]), w1*(end-b[0]))
        return compose_planar(compose_planar(prefix, delta), suffix)

    @staticmethod
    def _stationary_visual_path(samples):
        # Equal first/last poses can conceal an excursion and return. Check
        # each intervening step, its actual spacing, and accumulated motion.
        if len(samples) < 4:
            return None
        distance = turn = 0.
        for (t0,_,p0), (t1,_,p1) in zip(samples,samples[1:]):
            if t1-t0 > _VISUAL_STILL_MAX_STEP_S+1.e-9:
                return None
            distance += math.dist(p0[:2],p1[:2])
            turn += abs(math.remainder(p1[2]-p0[2],math.tau))
        return ((distance,turn) if distance <= _VISUAL_STILL_PATH_M
                and turn <= _VISUAL_STILL_TURN_RAD else None)

    def _wheel_gap(self, stamp, pair, v1, w1, gyro):
        start, _, v0, w0 = self._wheels[-1][:4]
        dt = stamp-start
        reference = self.epoch, start, stamp
        delayed_stop = dt > _BRIDGE_MAX_DT+1e-9
        if dt > _VISUAL_STILL_HORIZON_S+1e-9 or (delayed_stop and
                max(map(abs, (*self._last_wheel_pair, *pair))) > 1.):
            return WheelGapDecision(*reference, False, 'gap_too_long')
        # The preceding real samples are in this same supported segment.
        # A previous reconciled delay contributes its own uncertainty; it
        # does not make a second otherwise-supported transition a reset.
        if len(self._wheels) < 3:
            return WheelGapDecision(*reference, False, 'insufficient_recent_feedback')
        if any(x*y < 0 for x,y in zip(self._last_wheel_pair, pair)):
            return WheelGapDecision(*reference, False, 'wheel_reversal')
        radius = MEASURED_BODY.radius
        # Bound how much chassis motion is being interpolated at all; equal
        # endpoint speeds at full throttle are not a reliable short bridge.
        travel = max(abs(v0), abs(v1))*dt
        if travel + radius*max(abs(w0), abs(w1))*dt > _BRIDGE_TRAVEL_LIMIT_M:
            return WheelGapDecision(*reference, False, 'large_unobserved_motion')
        vm, wm = (v0+v1)*.5, (w0+w1)*.5
        turn = wm*dt if gyro is None else gyro
        if gyro is not None and (abs(turn)*radius+travel > _BRIDGE_TRAVEL_LIMIT_M or
                abs(gyro - wm*dt)*radius > _BRIDGE_CORNER_LIMIT_M):
            return WheelGapDecision(*reference, False, 'gyro_motion_disagreement', gyro_used=True)
        # Early/late-transition hypotheses include the preceding measured
        # trend. This is a model disagreement allowance, not a guaranteed
        # bound on arbitrary motion between two samples.
        earlier = self._wheels[-1], self._wheels[-2], self._wheels[-3]
        velocities = [(k.speed, k.yaw_rate) for k in earlier] + [(v1, w1)]
        linear_error = max(abs(v-vm) for v,_ in velocities)*dt
        yaw_error = max(abs(w*dt-turn) for _,w in velocities)
        shift = _advance(_ZERO, vm*dt, turn)
        samples = self._visual_gap_samples(start, stamp)
        observed = self._visual_gap_motion(samples,start,stamp,v0,w0,v1,w1)
        if delayed_stop:
            max_creep = abs(self.model.motion(1.,1.)[0])
            max_turn = max(abs(self.model.motion(1.,-1.)[1]), abs(self.model.motion(-1.,1.)[1]))
            if any(abs(v) > max_creep+1.e-9 or abs(w) > max_turn+1.e-9 for v,w in velocities):
                return WheelGapDecision(*reference, False, 'stationary_wheels_unconfirmed')
            still = self._stationary_visual_path(samples)
            gyro_travel = self._gyro_turn(start, stamp, absolute=True) if gyro is not None else None
            if still is None or (gyro_travel is not None and gyro_travel > _VISUAL_STILL_TURN_RAD):
                return WheelGapDecision(*reference, False, 'stationary_visual_unconfirmed',
                                        gyro_used=gyro is not None, visual_used=bool(samples))
            # Charge the full observed excursion for intermediate exposures,
            # not just the displacement between the two static endpoints.
            linear_error = max(linear_error, abs(vm)*dt + still[0])
            yaw_error = max(yaw_error, abs(turn) + still[1])
        if observed is None:
            # Equal speeds at both ends do not prove constant motion. A
            # short stop followed by a restart can occur between both reads.
            linear_error = max(linear_error, abs(vm)*dt)
            if gyro is None:
                yaw_error = max(yaw_error, abs(turn))
        else:
            linear_error = max(linear_error, math.dist(observed[:2], shift[:2]))
            yaw_error = max(yaw_error, abs(math.remainder(observed[2]-turn, math.tau)))
        # Integer RPM feedback leaves up to half an RPM per wheel unobserved.
        # The two opposite choices need not have equal yaw calibration.
        linear_error += abs(self.model.motion(.5,.5)[0])*dt
        yaw_error += max(abs(self.model.motion(.5,-.5)[1]),abs(self.model.motion(-.5,.5)[1]))*dt
        linear_error += 2.*travel*math.sin(min(math.pi,yaw_error)*.5)
        corner_error = linear_error + 2.*radius*math.sin(min(math.pi,yaw_error)*.5)
        retained = corner_error <= _BRIDGE_CORNER_LIMIT_M
        reason = 'stationary_visual_bridge' if delayed_stop else 'bounded_measured_transition'
        return WheelGapDecision(*reference, retained, reason if retained else 'corner_error_exceeded',
                                linear_error,yaw_error,corner_error,gyro is not None,observed is not None)

    def update_wheels(self, rows, *, return_latest_pose=False):
        """Append actual feedback; duplicate batches may be delivered safely."""
        with self._lock:
            if self._generation is None:
                return
            for row in rows:
                if isinstance(row, dict):
                    stamp, left, right, accepted = (row[k] for k in ('timestamp','left_rpm','right_rpm','accepted'))
                else:
                    stamp, left, right, accepted = row
                if not math.isfinite(stamp) or stamp <= self._wheel_head:
                    continue
                self._wheel_head = stamp
                valid = accepted is True and all(map(math.isfinite, (left, right)))
                v,w = self.model.motion(left,right) if valid else (0.,0.)
                valid = valid and math.isfinite(v) and math.isfinite(w)
                gap = None
                angle = None
                if self._wheels and valid:
                    prev = self._wheels[-1][0]
                    angle = self._gyro_turn(prev, stamp)
                    if stamp-prev > _WHEEL_GAP+1e-9:
                        gap = self._wheel_gap(stamp, (left,right), v,w, angle)
                        self._note_gap(gap)
                if self._wheels and (not valid or (gap is not None and not gap.retained)):
                    if not valid:
                        self._note_gap(WheelGapDecision(
                            self.epoch, self._wheels[-1][0], stamp, False, 'feedback_rejected'))
                    self._segment += 1
                    self._reset_segment()
                if not valid:
                    continue
                pose = _ZERO
                distance = travel = 0.
                if self._wheels:
                    prev, origin, old_v, old_w, _, _, travel = self._wheels[-1]
                    delta = stamp-prev
                    distance = old_v*delta if gap is None else (old_v+v)*.5*delta
                    wheel_turn = old_w*delta if gap is None else (old_w+w)*.5*delta
                    pose = _advance(origin, distance, wheel_turn if angle is None else angle)
                    travel += abs(distance)
                    if gap is not None:
                        epoch, forgotten, entries = self._gap_history
                        if len(entries) == 64:
                            forgotten, entries = entries[0][0].end_s, entries[1:]
                        self._gap_history = epoch, forgotten, (*entries, (gap, travel))
                else:
                    angle = None
                self._last_wheel_pair = left,right
                self._wheels.append(_WheelKnot(stamp, pose, v, w, angle is not None, distance, travel))
                if gap is not None and gap.retained:
                    self._reproject_target(gap.start_s)
            if self._wheels:
                self._wheel_coverage = (self._wheel_coverage[0], self._wheels[0][0], self._wheels[-1][0])
                if return_latest_pose:
                    stamp, raw_pose, *_ = self._wheels[-1]
                    return self.epoch, stamp, compose_planar(self._correction(stamp), raw_pose)

    def _wheel_pose(self, stamp):
        if not math.isfinite(stamp) or not self._wheels or stamp < self._wheels[0][0]:
            return None
        if stamp > self._wheels[-1][0]+_WHEEL_HOLD+1e-9:
            return None
        idx = bisect_right(self._wheels, stamp, key=lambda row: row[0])-1
        start, origin, v, w = self._wheels[idx][:4]
        if stamp == start:
            return origin
        if idx+1 < len(self._wheels):
            # Interpolate the turn committed to the current pose timeline.
            end, following, _, _, _, distance, _ = self._wheels[idx+1]
            angle = (following[2]-origin[2])*(stamp-start)/(end-start)
            return _advance(origin, distance*(stamp-start)/(end-start), angle)
        else:
            angle = self._gyro_turn(start, stamp)
            if angle is None:
                angle = w*(stamp-start)
        return _advance(origin, v*(stamp-start), angle)

    def _correction(self, stamp):
        idx = bisect_right(self._corrections, stamp, key=lambda row: row[0])-1
        return self._corrections[idx][1] if idx >= 0 else _ZERO

    def pose_at(self, stamp, *, epoch=None):
        with self._lock:
            if epoch is not None and epoch != (self._generation, self._segment):
                return None
            raw = self._wheel_pose(stamp)
            return None if raw is None else compose_planar(self._correction(stamp), raw)

    def _valid_tracking_visual(self, result):
        return (result is not None and result.quality == 'tracking'
                and self._generation == result.camera_generation
                and result.color_pose is not None and len(result.color_pose) == 3
                and all(map(math.isfinite, result.color_pose))
                and math.isfinite(result.color_exposure_s)
                and result.color_exposure_s > self._visual_stamp)

    def _cache_gap_visual(self, result):
        stamp = result.color_exposure_s
        if (getattr(result, 'source', None) in ('registered_rgbd_pnp', 'registered_rgbd_pnp_visual_only')
                and (not self._visual_samples or stamp > self._visual_samples[-1][0])):
            self._visual_samples.append((stamp, result.epoch, tuple(result.color_pose)))
            return True
        return False

    def remember_gap_visual(self, result):
        """Make an independent observation available to odometry without consuming its correction."""
        with self._lock:
            return self._valid_tracking_visual(result) and self._cache_gap_visual(result)

    def update_visual(self, result):
        """Align a visual epoch at its original exposure and smoothly correct wheel drift."""
        with self._lock:
            if not self._valid_tracking_visual(result):
                return False
            self._cache_gap_visual(result)
            stamp = result.color_exposure_s
            raw = self._wheel_pose(stamp)
            if raw is None:
                return False
            current = compose_planar(self._correction(stamp), raw)
            if self._visual_epoch != result.epoch:
                self._visual_epoch = result.epoch
                self._visual_alignment = compose_planar(current, inverse_planar(result.color_pose))
            visual = compose_planar(self._visual_alignment, result.color_pose)
            dx, dy = visual[0]-current[0], visual[1]-current[1]
            da = math.remainder(visual[2]-current[2], 2*math.pi)
            # A single delayed feature update cannot teleport the axle while
            # an existing route is being tracked. Limit correction by elapsed time.
            elapsed = min(.5, stamp-self._visual_stamp)
            factor = min(1., .20*elapsed/max(1e-9, math.hypot(dx,dy)),
                         math.radians(15.)*elapsed/max(1e-9, abs(da)))
            adjusted = (current[0]+factor*dx, current[1]+factor*dy, current[2]+factor*da)
            correction = compose_planar(adjusted, inverse_planar(raw))
            self._corrections.append((stamp, correction))
            self._visual_stamp = stamp
            self._reproject_target(stamp)
            return True

    def observe(self, person, *, seen_at=None):
        """Project a measured axle-relative target at the depth exposure, keeping RGB time separately."""
        with self._lock:
            if (person is None or person.camera_generation != self._generation or person.identity is None or
                    person.xy is None or len(person.xy) != 2 or not all(map(math.isfinite, person.xy)) or
                    not math.isfinite(person.exposure_s) or person.exposure_s <= self._metric_head):
                return False
            pose = self.pose_at(person.exposure_s)
            seen = person.exposure_s if seen_at is None else seen_at
            if pose is None or not math.isfinite(seen):
                return False
            xy = apply_planar(pose, person.xy)
            if self.moving_follow:
                if self._metric is None or self._metric[0].identity != person.identity or self._loss is not None:
                    self._course_samples.clear()
                self._course_samples.append(person)
                while self._course_samples[0].exposure_s < person.exposure_s-_COURSE_HISTORY_S:
                    self._course_samples.popleft()
                self._update_course_velocity()
            self._metric = person, xy, pose, seen
            self._metric_head = person.exposure_s
            if self._sighting is None or self._sighting[0] != person.identity or self._sighting[2] <= seen:
                self._sighting = (person.identity, person.cap, seen)
            if self._loss is None or seen > self._loss[1]:
                self._loss = None
            return True

    def _update_course_velocity(self):
        self._course_velocity = None
        samples = self._course_samples
        if len(samples) < 3:
            return
        first, last = samples[0], samples[-1]
        span = last.exposure_s-first.exposure_s
        if span < _COURSE_MIN_SPAN_S or self.gap_pose_error(self.epoch, first.exposure_s, last.exposure_s):
            return
        midpoint = (first.exposure_s+last.exposure_s)*.5
        middle = min(tuple(samples)[1:-1], key=lambda sample: abs(sample.exposure_s-midpoint))
        if min(middle.exposure_s-first.exposure_s, last.exposure_s-middle.exposure_s) < .07:
            return
        points = []
        for sample in (first, middle, last):
            pose = self.pose_at(sample.exposure_s)
            if pose is None:
                return
            points.append(apply_planar(pose, sample.xy))
        v1 = tuple((b-a)/(middle.exposure_s-first.exposure_s) for a,b in zip(*points[:2]))
        v2 = tuple((b-a)/(last.exposure_s-middle.exposure_s) for a,b in zip(*points[1:]))
        if max(math.hypot(*v1), math.hypot(*v2)) <= 1.40 and math.dist(v1, v2) <= .45:
            self._course_velocity = tuple((b-a)/span for a,b in zip(points[0], points[-1]))

    def _moving_station(self, pose, xy, measured, heading, now, exposure):
        velocity = self._course_velocity
        if velocity is None or not 0. <= now-exposure < FOLLOW_COURSE_MAX_AGE_S:
            return None
        front, side = apply_planar(inverse_planar(pose), xy)
        front -= self.camera_xy[0]
        side -= self.camera_xy[1]
        speed = velocity[0]*math.cos(heading)+velocity[1]*math.sin(heading)
        lateral_speed = -velocity[0]*math.sin(heading)+velocity[1]*math.cos(heading)
        if (front < max(_MIN_COURSE_RANGE_M, self.follow_distance-.15)
                or abs(side) > .12*front or speed < .18 or abs(lateral_speed) > .20):
            return None
        extension = min(_COURSE_MAX_EXTENSION_M, speed*_COURSE_LOOKAHEAD_S,
                        self.follow_distance-_MIN_COURSE_RANGE_M)
        if extension <= 0.:
            return None
        return (measured[0]+extension*math.cos(heading), measured[1]+extension*math.sin(heading))

    def _trial_goal(self, now, pose, ray, seen, p):
        if (p is None or ray.chain_start is None or p.trial_bearing.identity != ray.identity
                or p.trial_bearing.chain_start != ray.chain_start or p.cap > ray.cap
                or p.published_s > now or not all(map(math.isfinite, p.trial_xy))
                or not 0 <= ray.exposure_s-p.trial_bearing.exposure_s <= _EDGE_ALIGNMENT_AGE_S
                or abs(ray.error_ratio-p.trial_bearing.error_ratio) > .075):
            return None
        until = min(p.exposure_s, p.trial_bearing.exposure_s) + _OBSERVATION_HORIZON
        source = self.pose_at(p.exposure_s)
        if source is None or not p.exposure_s <= now < until:
            return None
        xy = apply_planar(source, p.trial_xy)
        station, heading = self._station(source, xy, visible=True)
        # Fix a finite endpoint at the measured exposure. Polling cannot move it
        # another step, even if the solver replans from a later vehicle pose.
        span = math.dist(source[:2], station)
        scale = min(1., .30 / max(span, 1.e-9))
        station = tuple(source[i] + scale*(station[i]-source[i]) for i in range(2))
        heading = source[2] + scale*math.remainder(heading-source[2], math.tau)
        return WorldGoal(self.epoch, ray.identity, 'follow', pose, xy, station, heading, 0,
                         seen, p.exposure_s, until, p.cap, 'provisional_range', self.camera_xy)

    def note_sighting(self, bearing):
        """Allow a newer real RGB sighting to refine the loss anchor during a range hole."""
        with self._lock:
            if (self._metric is not None and bearing is not None and bearing.camera_generation == self._generation
                    and bearing.identity == self._metric[0].identity and
                    math.isfinite(bearing.exposure_s) and bearing.exposure_s > self._sighting[2]):
                self._sighting = (bearing.identity, bearing.cap, bearing.exposure_s)
                self._loss = None

    def _station(self, pose, target, *, visible=False):
        camera_x, camera_y = self.camera_xy
        reach_x = camera_x + self.follow_distance
        forward, left = apply_planar(inverse_planar(pose), target)
        bearing = math.atan2(left - camera_y, forward - camera_x)
        heading = pose[2] + bearing
        if visible and forward > camera_x:
            # The axle's arc chord bisects the start and end headings. Solve
            # for the endpoint that puts the target directly ahead of the
            # camera at the desired distance. The arc turns toward the target
            # even when the camera overhang requires the axle to back up.
            heading = pose[2] + 2. * math.atan2(left - camera_y, forward + reach_x)
        # The desired point is a rear-axle position. The camera ends one
        # follow distance from the person with the vehicle facing the person.
        reach = apply_planar((0.,0.,heading),(reach_x,camera_y))
        return (target[0]-reach[0],target[1]-reach[1]),heading

    def _visible_heading(self, pose, bearing):
        """Bound a re-centering turn at the RGB exposure and subtract measured motion."""
        at_capture = self.pose_at(bearing.exposure_s)
        if at_capture is None:
            return None
        if abs(bearing.error_ratio) <= .04:
            return pose[2]
        direction = -1 if bearing.error_ratio > 0 else 1
        turn = direction * math.remainder(at_capture[2] + direction*_EDGE_ALIGNMENT_TURN - pose[2], math.tau)
        return pose[2] + direction * min(_EDGE_ALIGNMENT_TURN, max(0., turn))

    def compensate_trial_bearing(self, loss, mount):
        """Check a discontinuous image bearing against measured motion between its two exposures."""
        if loss is None or loss.turn_observations is None:
            return loss
        pair = loss.turn_observations
        ray = pair.bearing
        first, last = pair.previous_exposure, ray.exposure_s
        with self._lock:
            epoch, oldest, newest = self._wheel_coverage
            if (epoch is None or epoch[0] != ray.camera_generation or not oldest <= first < last <= newest
                    or self.recent_wheel_bridges(epoch, first, last)):
                return loss
            # Use the same relative odometry timeline for both exposures.
            # Delayed global map corrections do not represent camera rotation.
            before, after = self._wheel_pose(first), self._wheel_pose(last)
        turn = math.remainder(after[2]-before[2], math.tau)
        if abs(turn) < math.radians(5.):
            return loss
        previous, observed_ray = pair.axle_point_and_direction(mount)
        expected = apply_planar(inverse_planar(after), apply_planar(before, previous[:2]))
        cx, cy = self.camera_xy
        ex, ey = expected[0]-cx, expected[1]-cy
        ax, ay = observed_ray[:2]
        if min(ex, ax) <= 0:
            return loss
        residual = math.remainder(math.atan2(ay, ax)-math.atan2(ey, ex), math.tau)
        if abs(residual) > math.radians(7. if pair.current_depth is None else 8.) or abs(residual) >= abs(turn):
            return loss
        if pair.current_depth is not None:
            actual_range = pair.current_depth * math.hypot(ax, ay)
            if abs(math.hypot(ex, ey)-actual_range) > max(.20, .15*actual_range):
                return loss
        # A true box can now steer this exposure. It acquires no longitudinal
        # authority, and a missed/withdrawn trial still retains its original search.
        return replace(loss, search_bearing=ray, direction=ray.direction, trial_metric=None)

    def _remaining_approach(self, now, pose, loss, last_rgb):
        """Carry a moving approach to its measured station across a detector miss."""
        person, xy, source_pose, seen = self._metric
        until = min(person.exposure_s, seen) + _OBSERVATION_HORIZON
        if now >= until or loss.edge_only:
            return None
        ray = loss.search_bearing
        if ray is not None and (ray.identity != person.identity or abs(ray.error_ratio) > .075):
            return None
        index = bisect_right(self._wheels, last_rgb, key=lambda row: row.stamp) - 1
        if index < 0:
            return None
        # This is the measured velocity on the same pose timeline at the last
        # sighting. A later reading does not restart a stopped or pivoting car.
        wheel = self._wheels[index]
        if wheel.speed <= .5 * MEASURED_BODY.width * abs(wheel.yaw_rate):
            return None
        station, heading = self._station(source_pose, xy, visible=True)
        forward, left = apply_planar(inverse_planar(pose), station)
        if forward <= .08 or abs(math.atan2(left, forward)) > math.radians(40.):
            return None
        # Later negative frames confirm camera operation. They cannot move the
        # endpoint or renew the distance measurement used to reach it.
        return WorldGoal(self.epoch, person.identity, 'follow', pose, xy, station, heading, 0,
                         last_rgb, person.exposure_s, until, person.cap, 'last_metric_course', self.camera_xy)

    def _edge_alignment(self, now, pose, owner, bearing, *, measured_owner=False):
        horizon = _OBSERVATION_HORIZON if measured_owner else _EDGE_ALIGNMENT_HORIZON_S
        max_age = horizon if measured_owner else _EDGE_ALIGNMENT_AGE_S
        if (bearing is None or not (bearing.continuous_edge or measured_owner)
                or bearing.camera_generation != self._generation
                or owner not in (None, bearing.identity) or not .04 < abs(bearing.error_ratio) <= .5
                or not bearing.exposure_s <= bearing.received_s <= now
                or not 0 <= now-bearing.exposure_s < max_age):
            return None
        heading = self._visible_heading(pose, bearing)
        if heading is None or abs(heading-pose[2]) <= .045:
            return None
        # Follow the observed direction without inventing a metric target. The
        # route owner still checks contact and the swept body for this rotation.
        direction = -1 if bearing.error_ratio > 0 else 1
        return WorldGoal(self.epoch, bearing.identity, 'align', pose, None, pose[:2], heading, direction,
                         bearing.exposure_s, bearing.exposure_s,
                         bearing.exposure_s+horizon, bearing.cap, 'visible_bearing', self.camera_xy)

    def goal(self, now, *, owner, loss=None, bearing=None):
        with self._lock:
            if not math.isfinite(now):
                return None
            pose = self.pose_at(now)
            if pose is None:
                return None
            exact_bearing = (loss is not None and loss.evidence_kind == 'visible_bearing' and
                             self.metric_owner == loss.identity and bearing is not None and
                             bearing.identity == loss.identity and loss.loss_cap == bearing.cap)
            alignment = self._edge_alignment(now, pose, owner, bearing, measured_owner=exact_bearing)
            if self._metric is None:
                return alignment
            person, xy, source_pose, first_seen = self._metric
            if now < max(person.published_s, person.exposure_s, first_seen):
                return alignment
            seen = self._sighting[2]
            pending = loss is not None and loss.evidence_kind in ('candidate_pending', 'range_pending', 'size_only_bearing')
            if exact_bearing and owner is None:
                return alignment
            fresh_owner_range = (pending and loss.evidence_kind == 'range_pending' and
                                 owner == person.identity and loss.identity == owner and
                                 now < person.exposure_s+_OBSERVATION_HORIZON)
            if loss is not None and (loss.evidence_kind == 'visible_bearing' or
                    pending and owner == person.identity and
                    (loss.identity != person.identity or person.cap >= loss.loss_cap or fresh_owner_range)):
                # A metric for the new binding arrived in this very batch.
                # The previous binding's observation must not hide it.
                loss = None
            if loss is None:
                until = person.exposure_s+_OBSERVATION_HORIZON
                if owner != person.identity or now >= until:
                    return alignment
                station, heading = self._station(pose,xy,visible=True)
                moving_station = self._moving_station(pose, xy, station, heading, now, person.exposure_s)
                return WorldGoal(self.epoch, owner, 'follow', pose, xy, moving_station or station, heading, 0,
                                 seen, person.exposure_s, until, person.cap, camera_xy=self.camera_xy,
                                 course_velocity=self._course_velocity if moving_station is not None else None,
                                 follow_distance_m=self.follow_distance if moving_station is not None else None,
                                 measured_station_xy=station if moving_station is not None else None,
                                 captured_range_m=math.dist(person.xy, self.camera_xy))
            # At the image edge the RGB owner can stay visible after the last
            # range. LossSearch preserves the metric anchor and the newer true
            # RGB bearing separately. Count loss from the latter.
            last_rgb = loss.bearing_s if loss.edge_only and loss.bearing_s is not None else loss.anchor_s
            if loss.edge_only and loss.loss_s == last_rgb and bearing is not None and bearing.continuous_edge:
                return alignment
            if ((owner not in (None,person.identity) and not pending) or loss.identity != person.identity or
                    loss.generation != self._generation or not loss.observed or
                    not loss.anchor_s <= last_rgb <= loss.loss_s <= now or
                    last_rgb < seen-1e-6 or loss.loss_cap <= loss.anchor_cap or
                    (loss.anchor_cap < self._sighting[1] and not loss.edge_only) or
                    not loss.loss_s <= loss.loss_received_s <= now or now >= loss.loss_s+_OBSERVATION_HORIZON):
                return None
            if last_rgb == loss.loss_s and not loss.edge_only:
                return None
            key = (loss.identity, loss.anchor_cap, last_rgb)
            continuous = (self._loss is not None and self._loss[0] == key and
                          self._loss[1] <= loss.loss_s <= self._loss[1]+_OBSERVATION_HORIZON)
            if self._loss is not None and self._loss[0] == key and loss.loss_s < self._loss[1]:
                return None
            ray = loss.search_bearing
            foreign_trial = pending and ray is not None and ray.identity != person.identity
            remembered_direction = loss.origin_direction if foreign_trial else loss.direction
            if continuous:
                _, previous_loss, start, direction, search_heading, station, explore = self._loss
                # Advance the sweep only on a new real negative after actual
                # rotation. Re-reading the same frame cannot move its endpoint.
                remaining = direction * math.remainder(search_heading-pose[2], 2*math.pi)
                if not pending and loss.loss_s > previous_loss and remaining < math.radians(10.):
                    search_heading += direction*loss.max_turn
            else:
                explore = False
                at_loss = self.pose_at(last_rgb) or source_pose
                station, bearing = self._station(at_loss,xy)
                offset = math.remainder(bearing-at_loss[2], 2*math.pi)
                direction = remembered_direction or (1 if offset >= 0 else -1)
                search_heading = at_loss[2]+direction*loss.max_turn
                start = None
            if ray is not None and not (ray.camera_generation == self._generation and
                    ray.identity[0] == person.identity[0] and loss.anchor_cap < ray.cap <= loss.loss_cap
                    and last_rgb <= ray.exposure_s <= ray.received_s <= now and ray.exposure_s <= loss.loss_s):
                return None
            visible = pending and ray is not None and ray.cap == loss.loss_cap and ray.exposure_s == loss.loss_s
            turn_only = loss.evidence_kind == 'size_only_bearing'
            if turn_only and (
                    not visible or foreign_trial or now >= ray.exposure_s + _EDGE_ALIGNMENT_HORIZON_S):
                return None
            if not pending:
                # Begin the monitored loss at the first genuine negative. A run
                # of linked positive boxes before that negative was visible time.
                # A trial during an existing search does not restart its clock.
                if start is None:
                    origin = ray.exposure_s if ray is not None else last_rgb
                    start = origin if loss.loss_s-origin <= _OBSERVATION_HORIZON else loss.loss_s
                explore = explore or loss.loss_s-start >= self.search_after_s
            if not foreign_trial and loss.direction and (visible or direction != loss.direction):
                direction = loss.direction
                observed_pose = self.pose_at(ray.exposure_s) if ray is not None else None
                search_heading = (observed_pose or pose)[2] + direction*loss.max_turn
            self._loss = (key, loss.loss_s, start, direction, search_heading, station, explore)
            if loss.evidence_kind == 'detector_miss' and not explore:
                approach = self._remaining_approach(now, pose, loss, last_rgb)
                if approach is not None:
                    return approach
            if visible:
                if loss.evidence_kind == 'candidate_pending':
                    provisional = self._trial_goal(now, pose, ray, last_rgb, loss.trial_metric)
                    if provisional is not None:
                        return provisional
                heading = self._visible_heading(pose, ray)
                if heading is None:
                    return None
                horizon = _EDGE_ALIGNMENT_HORIZON_S if turn_only else _OBSERVATION_HORIZON
                return WorldGoal(self.epoch, person.identity, 'align' if turn_only else 'search', pose, xy, pose[:2], heading,
                                 loss.direction, last_rgb, loss.loss_s, loss.loss_s+horizon,
                                 loss.loss_cap, loss.evidence_kind, self.camera_xy)
            move_to_station = explore and not pending
            return WorldGoal(self.epoch, person.identity, 'explore' if move_to_station else 'search', pose, xy,
                             station if move_to_station else pose[:2],
                             math.atan2(xy[1]-station[1], xy[0]-station[0]) if move_to_station else search_heading,
                             direction, last_rgb, loss.loss_s, loss.loss_s+_OBSERVATION_HORIZON,
                             loss.loss_cap, loss.evidence_kind, self.camera_xy)
