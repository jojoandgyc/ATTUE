"""Read-only taps on the existing Gemini/YOLO owner; only SensorSession.start opens devices.

Instantiate under the board's Python/RKNN environment. Pass the existing motor
owner's real feedback to hub.wheel. No method here sends a wheel command.
"""
from collections import OrderedDict, deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path
import math
import sys
import threading
import time

import numpy as np

from .perception import (CameraGeometry, LatestTorsoPixels, _MAX_DEPTH_MM, _MIN_DEPTH_MM, _matching_range,
                         _bbox_matches, _edge_direction, _mount_parameters, _valid_box, camera_geometry,
                         optical_ray, person_boxes_for, target_observation, to_base)
from .spatial_frames import camera_mount_edge, sensor_tree

_TARGET_AGE_S = .35
MAP_OBSERVATION_HORIZON_S = 1.2
# Match the range owner's short continuity window. A reason to associate the
# next real detection does not extend metric age or a stationary sweep budget.
_EDGE_CONTINUITY_S = .75
# The legacy owner sets this deadline once, at creation of its committed review.
_COMMITTED_REVIEW_S = 5.
_IR_MAX_AGE_S = .15
_IR_SAMPLE_INTERVAL_S = .05


@dataclass(frozen=True)
class Person:
    cap: int
    camera_generation: int
    exposure_s: float
    published_s: float
    identity: object
    xy: object
    status: str
    boxes: tuple
    detector_received_s: float
    range_received_s: object
    # Edge bearings use their exact RGB stamp for sequencing. A paired metric
    # retains its original depth exposure, with both source clocks for admission.
    authority_s: float | None = None
    rgb_exposure_s: float | None = None
    # Transport and computation clocks are diagnostic only. They never renew an exposure.
    depth_received_s: float | None = None
    metric_started_s: float | None = None
    metric_finished_s: float | None = None
    metric_cpu_ms: float | None = None
    pending_count: int = 1
    # Separate from confirmed geometry and never published as a new identity.
    trial_bearing: "VisibleBearing | None" = None
    trial_xy: tuple | None = None
    depth_lookup: str | None = None


@dataclass(frozen=True)
class VisibleBearing:
    cap: int
    camera_generation: int
    identity: tuple
    exposure_s: float
    received_s: float
    error_ratio: float  # Positive is to the right, as a fraction of image width.
    continuous_edge: bool = False
    chain_start: float | None = None

    @property
    def direction(self):
        return -1 if self.error_ratio > .04 else 1 if self.error_ratio < -.04 else 0


@dataclass(frozen=True)
class TrialTurnObservations:
    """Consecutive RGB bearings and matching ROI ranges available at this instant."""
    previous_exposure: float
    bearing: VisibleBearing
    centers: tuple
    previous_depth: float
    current_depth: float | None
    geometry: CameraGeometry

    def axle_point_and_direction(self, mount):
        g = self.geometry
        u, v = np.asarray(self.centers).T
        rays = optical_ray(u * g.width, v * g.height, g)
        source, direction = np.column_stack((rays, np.ones(2)))
        origin = (mount["camera_x_m"], mount["camera_y_m"], mount["camera_height_m"])
        point, axis = to_base((source * self.previous_depth, direction), mount)
        return point, axis - origin


@dataclass(frozen=True)
class LossSearch:
    generation: int
    identity: tuple
    anchor_cap: int
    anchor_s: float
    direction: int
    loss_cap: int
    loss_s: float
    loss_received_s: float
    edge_only: bool = False
    bearing_s: float | None = None
    # A real exposure backs the last sighting and this heartbeat. Archive
    # placeholders can retain pre-existing replay semantics without claiming it.
    observed: bool = False
    evidence_kind: str = 'detector_miss'
    # An exclusive linked RGB box may steer a search without becoming its metric anchor.
    search_bearing: VisibleBearing | None = None
    origin_direction: int = 0
    trial_metric: Person | None = None
    turn_observations: TrialTurnObservations | None = None

    # A new negative detection refreshes the vision heartbeat, never the sighting.
    duration_s = 3.
    max_turn = math.radians(65.)

    @property
    def anchor(self):
        return self.anchor_cap, self.anchor_s


@dataclass(frozen=True)
class IMUSample:
    kind: str
    camera_generation: int
    imu_generation: int
    device_us: int
    exposure_s: float
    received_s: float
    xyz: tuple


@dataclass(frozen=True)
class SensorBatch:
    frames: tuple
    people: tuple
    imu: tuple
    wheels: tuple


def _record(value):
    return asdict(value) if is_dataclass(value) else dict(value)


def _remember(table, key, value, limit):
    table[key] = value
    while len(table) > limit:
        table.popitem(last=False)


def _registered_person_source(camera, stamp):
    """Read one exact exposure from the bundled Gemini owner's immutable caches.

    copy_depth_history(after_timestamp, max_frames=1) selects the newest
    eligible sample. A target worker often needs an earlier retained sample.
    Neither of the camera producer's short locks is nested or waited on here.
    """
    if not camera._depth_lock.acquire(blocking=False):
        return None, None, "depth_cache_busy"
    try:
        depth = next((pixels for at, pixels in reversed(camera._depth_history) if at == stamp), None)
    finally:
        camera._depth_lock.release()
    if depth is None:
        return None, None, "source_miss"
    if not camera._rgb_condition.acquire(blocking=False):
        return None, None, "metadata_cache_busy"
    try:
        timing = next((dict(row) for row in reversed(camera._frame_metadata)
                       if row.get("source_monotonic") == stamp), None)
    finally:
        camera._rgb_condition.release()
    if timing is None:
        return None, None, "metadata_miss"
    view = depth.view()
    view.setflags(write=False)
    return view, timing, "camera_exact"


class LiveSensorHub:
    """Exact source-key joins. Late targets/ranges revise their original CAP.

    Large arrays are owned snapshots from the original runtime. Latest depth
    wins for mapping; bounded capture history still supports late metric joins.
    poll() is a single-consumer call; interlock() independently reads fresh
    status without computing target geometry or touching a device.
    """
    def __init__(self, mount, clock=time.monotonic, *, ir_stop_enabled=True, visual_trace=None):
        self.mount, self.clock = mount, clock
        self._ir_stop_enabled = ir_stop_enabled
        self._visual_trace=visual_trace
        self.binding = self.imu_calibration = None
        self._registered_geometry = None
        self.tf_mount=self.sensor_tf=None
        self.lock = threading.Lock()
        self.generation = None
        self.images, self.depths = OrderedDict(), OrderedDict()
        self.targets, self.ranges = OrderedDict(), OrderedDict()
        # Only actual detected target exposures compete for these four references.
        # Later full-rate mapping frames cannot evict the working person's input.
        self._person_inputs = {}
        self._person_retry = None
        self.dirty = set()
        self._torso_pixels = LatestTorsoPixels()
        self.frame_ready = threading.Event()
        self.people_ready = threading.Event()
        self.visual_ready = threading.Event()
        self._registered_arrivals = OrderedDict()
        self._registered_highest = None
        self._registered_ticket_received = None
        self._active_registration = None
        self.registered_reader = self._registered_ticket = self._person_reader = None
        self._mapping = None
        self._last_map = -1
        self._gyro = deque(maxlen=256)
        self._imu = deque(maxlen=1024)
        self._wheel = deque(maxlen=128)
        self._execution_wheels = deque(maxlen=256)
        self._imu_generation = None
        self._target_head = (-1, 0., None)
        self._execution_identity = None
        self._bearing_head = (-1, -math.inf)
        self._bearing_boundary_s = -math.inf
        self._visible_bearing = None
        self._bearing_transfer = None
        self._retired_bindings = OrderedDict()
        self._sighting = self._loss = self._search_trial = None
        self._ended_search = OrderedDict()
        self._last_unbound = -math.inf
        self._edge_head = None
        self._edge_sighting = self._edge_anchor = None
        self._edge_metrics = OrderedDict()
        self._edge_floor = self._edge_invalidated_at = -math.inf
        self._edge_operator_floor = -math.inf
        self._ir = (0., "ir_unavailable") if ir_stop_enabled else None
        self._ir_blocked_at = None
        self._search_ir_veto_at = -math.inf
        self._map_gate_floor = -math.inf
        self._map_sighting = None
        self._map_rgb_sightings = OrderedDict()
        self._map_bearings = OrderedDict()
        self._map_trial_metric = None
        self._map_search_bearings = OrderedDict()
        self._map_trial_context = None
        self._map_previous_box = None
        self._map_revision_origin = (None, None)
        self._map_selected_session = None
        self._operator = "sensor_starting"
        self._terminal = None
        self._camera_generation_source = None
        self._bound_generation = self._bound_since = None
        self.imu_cleanup_error = None
        self._restart_gesture_after = None
        self.mapping_superseded = self.imu_queue_overruns = 0

    def calibration(self, binding):
        shape = (binding["depth_profile"]["height"], binding["depth_profile"]["width"])
        geometry = camera_geometry(binding, shape)
        with self.lock:
            self.binding = binding
            self._registered_geometry = geometry
            if self._mapping is not None:
                self.frame_ready.set()

    def bind_camera(self, generation, binding, generation_source, *, gesture_after=None):
        shape = (binding["depth_profile"]["height"], binding["depth_profile"]["width"])
        geometry = camera_geometry(binding, shape)
        with self.lock:
            if generation_source() != generation or not self._epoch(generation):
                return False
            self.binding = binding
            self._registered_geometry = geometry
            if self.tf_mount is not None:
                # Camera recovery has already checked that the RGB-D binding and
                # owner did not change. Optional IMU is requalified separately.
                self.sensor_tf=sensor_tree(self.tf_mount,generation,binding)
            self._camera_generation_source = generation_source
            self._bound_generation, self._bound_since = generation, gesture_after
            self._restart_gesture_after = gesture_after
            if gesture_after is not None:
                self._operator = "gesture_identity_unconfirmed"
            return True

    def configure_spatial_frames(self):
        """Board startup only; pure calibration validation before opening devices."""
        self.tf_mount=camera_mount_edge(_mount_parameters(self.mount))

    def bind_imu_calibration(self, metadata, *, generation=None):
        with self.lock:
            if generation is not None and (generation!=self._bound_generation or generation!=self.generation):
                return None
            self.imu_calibration=metadata
            if self.tf_mount is None or self._bound_generation is None:
                return None
            self.sensor_tf=sensor_tree(self.tf_mount,self._bound_generation,self.binding,metadata)
            return self.sensor_tf

    def confirm_rebound_gesture(self, event):
        with self.lock:
            gate = self._restart_gesture_after
            stamp, cap = event.get("captured_at"), event.get("capture_id")
            key = (self._bound_generation, stamp)
            source = self.targets.get(key)
            frame = self.images.get(key)
            owner = event.get("owner")
            if (gate is not None and source and isinstance(owner, (list,tuple))
                    and tuple(owner) == source[3] and event.get("accepted") is True
                    and event.get("reason") == "start_gesture_confirmed"
                    and type(cap) is int and cap > 0 and isinstance(stamp, (float, int)) and stamp > gate
                    and frame is not None and frame[0] == cap and frame[1] is not None):
                self._restart_gesture_after = None
                self._execution_identity = source[3]
                if self._real_rgb(frame[1]):
                    self._edge_sighting = self._edge_anchor = (source[3], cap, stamp)

    def _epoch(self, gen):
        if type(gen) is not int or gen < 0 or (self.generation is not None and gen < self.generation):
            return False
        if gen != self.generation:
            if self.generation is not None:
                self._registered_geometry = None
            self.generation = gen
            self._map_selected_session = None
            self._map_sighting = None
            self._map_rgb_sightings.clear()
            self._map_bearings.clear()
            self._map_search_bearings.clear()
            self._map_trial_metric = self._map_trial_context = None
            self._map_previous_box = None
            self.sensor_tf=None
            for cache in (self.images, self.depths, self.targets, self.ranges, self._person_inputs, self.dirty, self._gyro, self._imu):
                cache.clear()
            self._registered_arrivals.clear()
            self._person_retry = None
            self._registered_highest=self._registered_ticket_received=self._active_registration=None
            self._mapping = None
            self._registered_ticket = None
            self._last_map = -1
            self._imu_generation = None
            self._target_head = (-1, 0., None)
            self._execution_identity = None
            self._bearing_head = (-1, -math.inf)
            self._bearing_boundary_s = -math.inf
            self._visible_bearing = None
            self._bearing_transfer = None
            self._retired_bindings.clear()
            self._sighting = self._loss = self._search_trial = None
            self._ended_search.clear()
            self._last_unbound = -math.inf
            self._edge_head = None
            self._edge_sighting = self._edge_anchor = None
            self._edge_metrics.clear()
            self._edge_floor = self._edge_invalidated_at = -math.inf
            self._edge_operator_floor = -math.inf
        return True

    def registered(self, generation, stamp):
        """The SDK has published a pair. Signal work without copying pixels in its callback."""
        if type(generation) is not int or not isinstance(stamp,(int,float)) or not math.isfinite(stamp) or stamp<=0:
            return
        key = (generation,stamp)
        overwritten=None
        with self.lock:
            if (generation==self.generation and key not in self._registered_arrivals
                    and (self._registered_highest is None or key>self._registered_highest)):
                _remember(self._registered_arrivals,key,self.clock(),24)
                self._registered_highest=key
                if key in self._person_inputs and self._person_inputs[key][2] is None:
                    self.dirty.add(key)
                    self.people_ready.set()
            if self._person_retry is not None:
                retry_key, waiting = self._person_retry
                if waiting and key > retry_key and generation == retry_key[0]:
                    self._person_retry = (retry_key, False)
                    if self._person_inputs and retry_key == max(self._person_inputs):
                        self.dirty.add(retry_key)
                        self.people_ready.set()
            if (self.registered_reader is not None and generation==self.generation and
                    key not in self.depths and (self._registered_ticket is None or key>self._registered_ticket)):
                overwritten=self._registered_ticket
                self._registered_ticket = key
                self._registered_ticket_received=self._registered_arrivals.get(key)
                self.frame_ready.set()
        if overwritten is not None and self._visual_trace is not None:
            self._visual_trace("attue_visual_hub",phase="registered_ticket_overwritten",
                camera_generation=overwritten[0],capture_source=overwritten[1],replacing_source=stamp)

    def set_registered_reader(self, reader, *, person_reader=None):
        with self.lock:
            self.registered_reader = reader
            self._person_reader = person_reader or reader
            self._person_retry = None
            self._registered_ticket = None
            self._registered_ticket_received = None

    def _join(self, key):
        if key not in self.images or key not in self.depths:
            return
        cap, image, _color_exposure = self.images[key]
        depth, timing = self.depths[key]
        overwritten=None
        if cap > self._last_map and (self._mapping is None or cap > self._mapping[0]):
            if self._mapping is not None:
                self.mapping_superseded += 1
                if self._visual_trace is not None:
                    old_cap,old_key,*_=self._mapping
                    overwritten=(old_cap,old_key,cap)
            ready=self._registered_arrivals.get(key)
            if self._active_registration is not None and self._active_registration[0]==key:
                ready=self._active_registration[1]
            elif ready is None and (self._registered_highest is None or key>self._registered_highest):
                ready=self.clock()  # direct image/depth ingress, no prior registered notification
            self._mapping = (cap, key, image, depth, timing,ready)
            self.frame_ready.set()
        if key in self.targets:
            self.dirty.add(key)
            self.people_ready.set()
        return overwritten

    def _trace_join_overwrite(self, discarded):
        if discarded is not None:
            cap,(generation,stamp),replacement=discarded
            self._visual_trace("attue_visual_hub",phase="joined_source_overwritten",cap=cap,
                camera_generation=generation,capture_source=stamp,replacing_cap=replacement)

    def image(self, cap, stamp, generation, image, *, color_exposure_s=None):
        if type(cap) is not int or cap <= 0 or not math.isfinite(stamp):
            return
        # The packet key is the earlier RGB/depth exposure. Retain the real
        # RGB clock when available and use the older packet key as fallback.
        if (type(color_exposure_s) not in (int, float)
                or not stamp <= color_exposure_s <= self.clock()):
            color_exposure_s = stamp
        discarded=None
        with self.lock:
            if self._epoch(generation):
                key = (generation, stamp)
                _remember(self.images, key, (cap, image, color_exposure_s), 24)
                discarded=self._join(key)
        self._trace_join_overwrite(discarded)

    def depth(self, stamp, generation, depth_mm, timing):
        from .live_mapping import MAX_PAIR_SKEW_US, HOST_PAIR_TOLERANCE_S
        if (not isinstance(timing, dict) or timing.get("source_monotonic") != stamp
                or timing.get("capture_generation") != generation
                or not all(isinstance(timing.get(k), (int, float)) and math.isfinite(timing[k]) and timing[k] > 0
                           for k in ("color_device_us", "depth_device_us", "color_capture_monotonic",
                                     "depth_capture_monotonic"))
                or not isinstance(depth_mm, np.ndarray) or depth_mm.dtype != np.uint16 or depth_mm.ndim != 2):
            return
        color = timing["color_capture_monotonic"]
        depth = timing["depth_capture_monotonic"]
        device_color, device_depth = timing["color_device_us"], timing["depth_device_us"]
        skew_us = device_depth-device_color
        skew_s = skew_us*1e-6
        residual = depth-color-skew_s
        domains = timing.get("timestamp_source", "")
        arrival = timing.get("arrival_monotonic")
        note = None
        with self.lock:
            if not self._epoch(generation):
                return
            key = (generation,stamp)
            if key in self.depths:
                return
            if not all(isinstance(t,int) and not isinstance(t,bool) for t in (device_color,device_depth)):
                decision = "invalid_device_timestamp"
            elif abs(skew_us)>MAX_PAIR_SKEW_US:
                decision = "physical_pair_skew"
            elif domains not in ("color:global,depth:global","color:system,depth:system",
                                 "color:global,depth:system","color:system,depth:global"):
                decision = "untrusted_timestamp_source"
            elif abs(residual)>HOST_PAIR_TOLERANCE_S:
                fps = (self.binding or {}).get("depth_profile",{}).get("fps",0)
                same_fit = domains=="color:global,depth:global"
                observed = isinstance(arrival,(int,float)) and math.isfinite(arrival) and max(color,depth)<=arrival
                # Allow a sub-frame discrepancy in the two SDK global-clock fits
                # only for this exact registered pair. A half-frame discrepancy
                # or an ambiguous source cannot be assigned to this exposure.
                if (same_fit and observed and isinstance(fps,(int,float)) and fps>0 and
                        abs(residual)<.5/fps and stamp==min(color,depth)):
                    decision = "aligned_device_pair"
                else:
                    decision = "inconsistent_host_clocks"
            else:
                decision = None
            if decision:
                note = dict(decision=decision,capture_id=self.images.get(key,(None,))[0],
                            camera_generation=generation,source_monotonic=stamp,timestamp_source=domains,
                            color_index=timing.get("color_index"),depth_index=timing.get("depth_index"),
                            color_device_us=device_color,depth_device_us=device_depth,
                            raw_color_s=color,raw_depth_s=depth,arrival_monotonic=arrival,
                            host_minus_device_us=residual*1e6)
                if decision!="aligned_device_pair":
                    return note
                # Choose the earlier of the two offsets. Neither exposure can gain
                # freshness. Keep the original source key for RGB and target joins.
                color=min(color,depth-skew_s)
                depth=color+skew_s
                note.update(aligned_color_s=color,aligned_depth_s=depth)
            clocks=dict(timing,color_capture_monotonic=color,depth_capture_monotonic=depth,
                        hub_depth_received_s=self.clock())
            ticket = self._person_inputs.get(key)
            pair = ticket[2] if ticket is not None and ticket[2] is not None else (depth_mm, clocks)
            _remember(self.depths, key, pair, 24)
            if ticket is not None and ticket[2] is None:
                self._person_inputs[key] = (ticket[0], ticket[1], pair)
                self.dirty.add(key)
                self.people_ready.set()
            discarded=self._join(key)
        self._trace_join_overwrite(discarded)
        return note

    def target(self, target, candidates, correction=None, reacquire=None, *, early_generation=None,
               filter_rejections=()):
        target = _record(target)
        event = dict(target=target, candidates=candidates, correction=correction, reacquire=reacquire)
        cap, stamp = target["capture_id"], target["captured_at"]
        with self.lock:
            if self._bound_since is not None and stamp <= self._bound_since:
                return
            key = (self.generation, stamp)
            frame = self.images.get(key)
            previous = self.targets.get(key)
            if not candidates and filter_rejections and frame is not None and self._real_rgb(frame[1]):
                box = self._single_height_rejection(filter_rejections, frame[1].shape)
                if box is not None:
                    event['size_only_box'] = box
            if early_generation is None and previous is not None and previous[0].get('continuing_owner'):
                early = previous[0]
                # The final event also carries diagnostics such as hits and
                # candidate depth. An identical decision retains its first receipt.
                old_people, new_people = early['candidates'], candidates or ()
                if (all(early[k] == event[k] for k in ('target','correction','reacquire'))
                        and len(old_people) == len(new_people) and all(
                            isinstance(new, dict) and all(new.get(k) == v for k,v in old.items())
                            for old,new in zip(old_people,new_people))):
                    if frame is not None and self._target_head[:2] == (cap,stamp):
                        self._note_map_anchor(event, frame, previous[1], previous[3], previous)
                    return True
            received = self.clock()
            if early_generation is not None:
                if (early_generation != self.generation or frame is None or frame[0] != cap
                        or not self._continue_bound_geometry(event, frame, received)):
                    return False
                event["continuing_owner"] = True
            # Use the same ownership and overlap checks as metric projection.
            visual = target_observation(None, None, self.mount, event, edge_continuity=False,
                                        continuing_owner=event.get("continuing_owner", False))
            owned = visual["target_status"] == "no_registered_depth"
            edge = visual["target_edge_direction"]
            if early_generation is not None and not owned:
                return False
            visual_identity = tuple(target[k] for k in ("session_id", "binding", "track_id")) if owned else None
            ident = visual_identity
            if frame is None or frame[0] != cap:
                if cap >= self._target_head[0]:
                    self._map_previous_box = None
                    if edge:
                        self._withdraw_edge(cap, stamp)
                    self._end_search(stamp)
                    self._target_head = (cap, stamp, None)
                    self._last_unbound = max(stamp, self._last_unbound)
                    self._sighting = self._loss = self._search_trial = None
                    self._note_visible_bearing(event, None, self.clock())
                return
            duplicate = (previous is not None and previous[0].get('size_only_box') == event.get('size_only_box')
                         and all(previous[0].get(k) == event[k] for k in event))
            if ident is not None and ident[1] <= self._retired_bindings.get(ident[0], 0):
                ident = visual_identity = None
            if cap >= self._target_head[0]:
                real_rgb = self._real_rgb(frame[1])
                if real_rgb:
                    self._revoke_contradicted_owner(target, cap, stamp)
                if not duplicate:
                    self._note_map_search_box(event, frame, received)
                    if real_rgb and ('size_only_box' in event or target.get('provisional') and candidates):
                        self._link_size_only_bearing(event, frame, received)
                else:
                    for name in ("trial_bearing", "turn_predecessor", "size_only_bearing"):
                        if name in previous[0]:
                            event[name] = previous[0][name]
                transfer = (self._visible_edge_transfer(event, ident, edge, received)
                            if edge and real_rgb and not duplicate else None)
                if edge:
                    if not real_rgb:
                        self._withdraw_edge(cap, stamp)
                        ident = None
                        self._end_search(stamp)
                        self._loss = None
                    elif duplicate and ident is not None and ident == previous[2]:
                        return True
                    elif not self._note_edge(event, ident, edge, received):
                        self._withdraw_edge(cap, stamp)
                        ident = None
                        self._note_search(event, None, real_rgb=real_rgb)
                    elif self._has_edge_metric(received):
                        self._edge_head = (cap, stamp)
                        self._target_head = (cap, stamp, ident)
                    else:
                        self._withdraw_edge(cap, stamp)
                else:
                    if ident is None and target.get("detected") is True and self._edge_metrics:
                        self._withdraw_edge(cap, stamp)
                    self._edge_head = None
                    self._edge_metrics.clear()
                    self._target_head = (cap, stamp, ident)
                    if ident is not None:
                        self._execution_identity = ident
                        box = target["bbox"]
                        if (real_rgb and self._operator is None and self._restart_gesture_after is None
                                and stamp > self._edge_operator_floor and .015 < box[0] and box[2] < .985
                                and target.get("appearance_status") in ("supported", "trusted")
                                and not target.get("lateral_source") and not target.get("resume_search_origin")
                                and not target.get("withdrawal_kind")):
                            self._edge_sighting = self._edge_anchor = (ident, cap, stamp)
                    self._note_search(event, ident, real_rgb=real_rgb)
                if (ident is not None and real_rgb and target.get("detected") is True
                        and target.get("last_seen_at") == stamp and not target.get("lateral_source")
                        and not target.get("resume_search_origin") and not target.get("withdrawal_kind")):
                    if self._operator is None:
                        if self._map_selected_session is not None and ident[0] != self._map_selected_session:
                            # A genuinely new user session retires its predecessor
                            # immediately. Its first exposure is eligible to plan.
                            self._map_gate_floor = max(self._map_gate_floor, math.nextafter(stamp, -math.inf))
                        self._map_selected_session = ident[0]
                    _remember(self._map_rgb_sightings, (ident, stamp), (cap, frame[2]), 64)
                # This source is for visible alignment only. Keep longitudinal
                # authority and the earlier finite loss path independent.
                if not duplicate:
                    edge_visible = (self._edge_sighting == (ident,cap,stamp) and
                                    not event.get("edge_commitment"))
                    visible = ident if real_rgb and (not edge or edge_visible) else None
                    self._note_visible_bearing(event, transfer[1] if transfer else visible, received,
                                               exposure=frame[2], transfer=transfer,
                                               continuous_edge=bool(edge and edge_visible and not transfer))
                    if (self._visible_bearing is not None and self._visible_bearing.cap == cap
                            and self._visible_bearing.continuous_edge):
                        self._note_sighting(target, ident, real_rgb=True)
                if early_generation is None:
                    self._note_map_anchor(event, frame, received, visual_identity, previous)
            elif edge:
                ident = None  # Late visual evidence cannot reopen an older edge decision.
            if target.get("detected") is True and frame is not None:
                if key not in self._person_inputs:
                    self._person_inputs[key] = (cap, frame[2], self.depths.get(key))
                    if len(self._person_inputs) > 4:
                        del self._person_inputs[min(self._person_inputs)]
            else:
                self._person_inputs.pop(key, None)
            _remember(self.targets, key, (event, received, ident, visual_identity), 40)
            self.visual_ready.set()
            self.dirty.add(key)
            self.people_ready.set()
            return True

    def can_continue_confirmed_person(self, target, capture_id, captured_at, generation):
        """Check the selected session, its latest real RGB sighting and the new capture."""
        identity = target.session_id, target.binding, target.track_id
        with self.lock:
            now = self.clock()
            frame = self.images.get((generation, captured_at))
            source = self.targets.get((generation, target.captured_at))
            if source is None or self._owner_review_blocked(source[0], target.track_id):
                return False
            cap, stamp, head_owner = self._target_head
            if target.provisional:
                # The early exact-owner publication can retain the original
                # owner, whereas the finalized trial carries only geometry.
                # In both cases the saved real observation must still match.
                previous = self._map_previous_box
                saved = source[0]['target']
                if (head_owner not in (None, identity) or saved.get('provisional') is not True
                        or saved.get('detected') is not True or previous is None
                        or previous[:2] != (identity, target.captured_at)
                        or not _bbox_matches(previous[2], target.bbox)):
                    return False
            elif head_owner != identity:
                return False
            return (generation == self.generation and self._common_interlock(now) is None
                    and (cap, stamp) == (target.capture_id, target.captured_at)
                    and self._execution_identity == identity and target.captured_at > self._map_gate_floor
                    and identity[1] > self._retired_bindings.get(identity[0], 0)
                    and 0 <= now-captured_at < MAP_OBSERVATION_HORIZON_S
                    and frame is not None and frame[0] == capture_id and self._real_rgb(frame[1]))

    def _note_map_anchor(self, event, frame, received, identity, previous):
        """Only a finalized sighting can replace the search origin of the measured person."""
        t = event['target']
        cap, stamp, box = t['capture_id'], t['captured_at'], t.get('bbox')
        if (identity is not None and identity == self._execution_identity and self._real_rgb(frame[1])
                and self._operator is None and self._restart_gesture_after is None
                and t.get('last_seen_at') == stamp and t.get('provisional') is False
                and t.get('appearance_status') in ('supported','trusted') and not self._search_review_blocked(event)):
            anchor = VisibleBearing(cap, self.generation, identity, frame[2], received,
                                    (box[0]+box[2])*.5-.5, bool(_edge_direction(box)))
            _remember(self._map_bearings, identity, (stamp, anchor), 8)
        elif previous is not None:
            revised = previous[3]
            anchor = self._map_bearings.get(revised)
            if anchor is not None and anchor[1].cap == cap:
                del self._map_bearings[revised]

    @staticmethod
    def _search_review_blocked(event):
        t = event['target']
        review = event.get('reacquire') or {}
        return (t.get('ambiguous') or t.get('occluded') or t.get('withdrawal_kind')
                or t.get('resume_search_origin') or t.get('lateral_source')
                or t.get('appearance_status') in ('contradicted', 'rejected')
                or (event.get('correction') or {}).get('pending')
                or review.get('near_field_occluded') or review.get('distinct_person')
                or review.get('color_conflict') or review.get('outcome') in ('unconfirmed', 'rejected')
                or (review.get('crossing_owner') or {}).get('held')
                or (review.get('association_review') or {}).get('active'))

    def _owner_review_blocked(self, event, track_id):
        review = event.get('reacquire') or {}
        return self._search_review_blocked(event) or any(
            track_id in (review.get(key) or ()) for key in
            ('unresolved_color_track_ids', 'lower_color_conflict_track_ids',
             'rejected_track_ids', 'deferred_track_ids'))

    @staticmethod
    def _single_height_rejection(rows, shape):
        if len(rows) != 1 or not isinstance(rows[0], dict):
            return None
        row = rows[0]
        score, pixels = row.get('score'), row.get('bbox')
        if (row.get('reason') != 'min_height' or type(score) not in (int, float) or not .8 <= score <= 1.
                or not isinstance(pixels, (tuple, list)) or len(pixels) != 4
                or not all(type(x) in (int, float) for x in pixels)):
            return None
        h, w = shape[:2]
        box = tuple(x / dim for x, dim in zip(pixels, (w, h, w, h)))
        return box if _valid_box(box) else None

    def _link_size_only_bearing(self, event, frame, received):
        """An uninterrupted run of measured boxes can steer, even after the metric trial expires."""
        t = event['target']
        ident = tuple(t.get(k) for k in ('session_id', 'binding', 'track_id'))
        cap, _, exposure = frame
        old_cap, old_stamp, _ = self._target_head
        source = self.targets.get((self.generation, old_stamp))
        if (ident != self._execution_identity or event.get('trial_bearing')
                or source is None or cap <= old_cap or self._common_interlock(received)
                or not 0 <= received-exposure < MAP_OBSERVATION_HORIZON_S
                or self._owner_review_blocked(event, ident[2])):
            return
        old = source[0]
        b = event.get('size_only_box')
        if b is not None:
            if (t.get('status') != 'searching' or t.get('detected') is not False or
                    t.get('reason') not in ('supported_candidate_temporarily_missing', 'no_real_detection')):
                return
        else:
            # The first regular box can name the original owner again before
            # MOT has a linked predecessor. Carry the visible angle across that
            # boundary until normal tracked bearings or a real range take over.
            people, b = event['candidates'], t.get('bbox')
            if (not old.get('size_only_bearing') or t.get('provisional') is not True
                    or t.get('detected') is not True or t.get('status') != 'following'
                    or t.get('reason') != 'track_continuity' or t.get('last_seen_at') != t['captured_at']
                    or not _valid_box(b) or len(people) != 1 or not isinstance(people[0], dict)
                    or people[0].get('ambiguous') is not False or people[0].get('track_id') != ident[2]
                    or not _bbox_matches(people[0].get('bbox'), b)):
                return
        prior = old.get('size_only_bearing') or old.get('trial_bearing')
        if (prior is None or prior.identity != ident or prior.cap != old_cap
                or prior.camera_generation != self.generation
                or prior.exposure_s <= max(self._map_gate_floor, self._search_ir_veto_at)
                or not 0 < exposure-prior.exposure_s <= _TARGET_AGE_S
                or self._owner_review_blocked(old, ident[2])):
            return
        a = old.get('size_only_box') or old['target']['bbox']
        # A horizontal pan can move the centre by over half the box width.
        # Require actual image overlap and consistent width and height.
        for axis in (0, 1):
            x, y = a[axis+2]-a[axis], b[axis+2]-b[axis]
            overlap = min(a[axis+2], b[axis+2])-max(a[axis], b[axis])
            if overlap < .20*min(x, y) or min(x, y) < .75*max(x, y):
                return
        event['size_only_bearing'] = VisibleBearing(cap, self.generation, ident, exposure, received,
                                                    (b[0]+b[2])*.5-.5)

    def _note_map_search_box(self, event, frame, received):
        """Keep turn-only evidence from consecutive, exclusive detector selections."""
        t = event['target']
        cap, stamp, box = t['capture_id'], t['captured_at'], t.get('bbox')
        ident = tuple(t.get(k) for k in ('session_id', 'binding', 'track_id'))
        previous, self._map_previous_box = self._map_previous_box, None
        if t.get('detected') or (self._map_trial_context is not None and self._map_trial_context[2] == stamp):
            self._map_trial_context = None
        first_received = received
        if cap == self._target_head[0]:
            if previous is None:
                return
            early = previous
            previous, prior_ray = self._map_revision_origin
            staged = self._map_search_bearings.get(early[0])
            if staged is not None and staged[1].cap == cap:
                # Evaluate the final verdict against the preceding frame. A
                # withdrawal restores the direction available before this CAP.
                first_received = staged[1].received_s
                del self._map_search_bearings[early[0]]
                if prior_ray is not None:
                    self._map_search_bearings[early[0]] = prior_ray
            if early[:2] != (ident, stamp) or not _bbox_matches(early[2], box):
                return
        else:
            self._map_revision_origin = previous, self._map_search_bearings.get(ident)
        if self._search_review_blocked(event):
            if t.get('appearance_status') in ('contradicted', 'rejected') or t.get('withdrawal_kind'):
                self._map_search_bearings.pop(ident, None)
            return
        people = event.get('candidates') or ()
        exposure = frame[2]
        if (t.get('detected') is not True or t.get('status') != 'following'
                or t.get('last_seen_at') != stamp or not _valid_box(box)
                or not all(type(n) is int and n > 0 for n in ident)
                or ident[1] <= self._retired_bindings.get(ident[0], 0)
                or not self._real_rgb(frame[1]) or self._common_interlock(received)
                or not max(self._map_gate_floor, self._search_ir_veto_at) < exposure <= received
                or received-exposure >= MAP_OBSERVATION_HORIZON_S
                or len(people) != 1 or not isinstance(people[0], dict)
                or people[0].get('ambiguous') is not False or people[0].get('track_id') != ident[2]
                or not _bbox_matches(people[0].get('bbox'), box)):
            return
        self._map_previous_box = ident, stamp, tuple(box), exposure
        owner = self._execution_identity
        if (owner and ident[0] == owner[0] and ident[1] > owner[1]
                and t.get('provisional') is True):
            # Name the source of a real missed trial, even if it vanished after
            # one box. This stores no trial heading, position or motion authority.
            self._map_trial_context = owner, ident, stamp
        if (previous is None or previous[0] != ident or not 0 < stamp-previous[1] < MAP_OBSERVATION_HORIZON_S
                or people[0].get('previous_seen_at') != previous[1]
                or not _bbox_matches(people[0].get('previous_bbox'), previous[2])
                or t.get('reason') != 'track_continuity'):
            return
        review = event.get('reacquire') or {}
        committed = review.get('committed_review') or {}
        appearance = t.get('appearance_status')
        if appearance not in ('supported', 'trusted'):
            if (appearance not in ('unknown', 'uncertain') or owner != ident
                    or not self._continuous_boxes(box, previous[2])):
                return
        trial = (t.get('provisional') is True and owner is not None and ident[0] == owner[0]
                 and (ident == owner or ident[1] > owner[1]))
        if trial and not self._continuous_boxes(box, previous[2]):
            # Only lateral jumps are eligible for a second, exposure-scoped
            # check by the map. This does not admit a trial range or identity.
            old = previous[2]
            heights = (box[3]-box[1], old[3]-old[1])
            if (appearance in ('supported', 'trusted') and 0 < exposure-previous[3] <= _EDGE_CONTINUITY_S
                    and abs(box[1]+box[3]-old[1]-old[3]) <= .30
                    and min(heights) >= .5*max(heights)):
                event['turn_predecessor'] = previous[1], previous[3]
            trial = False
        if owner != ident and not trial and not (owner and ident[:2] == (owner[0], owner[1]+1)
                and t.get('provisional') is False and review.get('reason') == 'supported_committed'
                and committed.get('track_id') == ident[2] and committed.get('ambiguous_return') is False
                and committed.get('negative_count') == 0):
            return
        previous_ray = self._map_search_bearings.get(ident)
        linked = previous_ray is not None and previous_ray[0] == previous[1]
        chain_start = None
        if trial:
            chain_start = previous_ray[1].chain_start if linked else None
            if chain_start is None:
                chain_start = exposure
        ray = VisibleBearing(cap, self.generation, ident, exposure, first_received, (box[0]+box[2])*.5-.5,
                             chain_start=chain_start)
        if trial:
            event["trial_bearing"] = ray
        last_side = previous_ray[2] if linked else 0
        _remember(self._map_search_bearings, ident, (stamp, ray, ray.direction or last_side), 8)

    def _continue_bound_geometry(self, event, frame, now):
        """An appearance vote can follow an exact detection on the current owner."""
        target = event["target"]
        cap, stamp, box = target["capture_id"], target["captured_at"], target.get("bbox")
        old_cap, old_stamp, owner = self._target_head
        review = event.get("reacquire") or {}
        identity = tuple(target.get(key) for key in ("session_id", "binding", "track_id"))
        if (owner is None or owner != self._execution_identity or identity != owner
                or self._operator is not None or self._terminal is not None
                or self._restart_gesture_after is not None or not self._real_rgb(frame[1])
                or not cap > old_cap or not 0 < stamp-old_stamp < _TARGET_AGE_S
                or not self._edge_operator_floor < stamp <= now or now-stamp >= _TARGET_AGE_S
                or not _valid_box(box) or _edge_direction(box)
                or target.get("reason") != "track_continuity" or target.get("last_seen_at") != stamp
                or type(target.get("provisional")) is not bool
                or target.get("lateral_source") or target.get("resume_search_origin")
                or target.get("withdrawal_kind") or review.get("near_field_occluded")):
            return False
        if not target.get("provisional") and not (event.get("correction") or {}).get("pending"):
            return True
        previous = self.targets.get((self.generation, old_stamp))
        old_box = previous[0]["target"].get("bbox") if previous is not None else None
        people = event.get("candidates") or ()
        if (not _valid_box(old_box) or len(people) != 1 or review.get("distinct_person")
                or review.get("color_conflict") or review.get("outcome") in ("rejected", "unconfirmed")
                or not isinstance(people[0], dict)
                or people[0].get("track_id") != owner[2]
                or people[0].get("previous_seen_at") != old_stamp
                or not _bbox_matches(people[0].get("previous_bbox"), old_box)):
            return False
        # These are the legacy selector's bounds for a continuous box, applied
        # to the original predecessor rather than inferred from the track ID.
        return self._continuous_boxes(box, old_box)

    @staticmethod
    def _continuous_boxes(box, old_box):
        height, old_height = box[3]-box[1], old_box[3]-old_box[1]
        drift = max(abs(box[axis]+box[axis+2]-old_box[axis]-old_box[axis+2])*.5 for axis in (0,1))
        return drift <= .15 and min(height, old_height) >= .5*max(height, old_height)

    def _note_visible_bearing(self, event, identity, received, *, exposure=None, committed_edge=False,
                              transfer=None, continuous_edge=False):
        """Record a single source clock under lock, even when its verdict denies alignment."""
        target = event["target"]
        cap, stamp = target["capture_id"], target["captured_at"]
        prior_cap, prior_stamp = self._bearing_head
        if cap < prior_cap or not math.isfinite(stamp) or not prior_stamp <= stamp <= received:
            return
        exposure = stamp if exposure is None else exposure
        prior = self._visible_bearing
        appearance = target.get("appearance_status")
        continuity = (prior is not None and prior.identity == identity
                      and 0 <= exposure-prior.exposure_s < _TARGET_AGE_S)
        expected_owner = transfer[1] if transfer else self._execution_identity
        eligible = (identity is not None and identity == expected_owner
                    and self._operator is None and self._terminal is None
                    and self._restart_gesture_after is None
                    and max(self._edge_operator_floor, self._search_ir_veto_at) < exposure
                    and self._bearing_boundary_s <= exposure <= received
                    and received-exposure < _TARGET_AGE_S and target.get("last_seen_at") == stamp
                    and not target.get("lateral_source") and not target.get("resume_search_origin")
                    and not target.get("withdrawal_kind")
                    and not (event.get("reacquire") or {}).get("near_field_occluded")
                    and (appearance in ("supported", "trusted")
                         or continuity and appearance in ("unknown", "uncertain")))
        error = (target["bbox"][0]+target["bbox"][2])/2-.5 if eligible else None
        if cap == prior_cap or stamp == prior_stamp:
            # A re-evaluation may withdraw this exposure, never refresh it or
            # replace its direction. The staged edge commit is the sole path
            # explicitly waiting for a same-CAP metric to authorize the bearing.
            if not (committed_edge and (cap,stamp) == self._bearing_head and prior is None):
                if (cap,stamp) != self._bearing_head or not eligible or prior is None or (
                        prior.identity != identity or prior.exposure_s != exposure or prior.error_ratio != error):
                    self._visible_bearing = None
                    self._bearing_transfer = None
                return
        self._bearing_head = cap,stamp
        self._bearing_boundary_s = max(self._bearing_boundary_s, exposure)
        self._visible_bearing = (VisibleBearing(cap,self.generation,identity,exposure,received,error,continuous_edge)
                                 if eligible else None)
        self._bearing_transfer = transfer if eligible else None

    def _visible_bearing_status(self, now):
        fault = self._common_interlock(now)
        if fault:
            return None,fault
        bearing = self._visible_bearing
        owner = self._execution_identity
        transfer = self._bearing_transfer
        if transfer is not None and transfer[0] == owner:
            owner = transfer[1]
        if bearing is None or bearing.identity != owner:
            return None,"alignment_bearing_unavailable"
        if bearing.exposure_s <= self._search_ir_veto_at:
            return None,"alignment_bearing_revoked_by_ir"
        if not bearing.received_s <= now or not 0 <= now-bearing.exposure_s < _TARGET_AGE_S:
            return None,"alignment_bearing_stale"
        return bearing,None

    def visible_bearing_status(self, now=None):
        """Latest wholly observed target direction and the current operator/IR gate."""
        with self.lock:
            return self._visible_bearing_status(self.clock() if now is None else now)

    def visible_bearing(self, now=None):
        return self.visible_bearing_status(now)[0]

    def bearing_interlock(self, now, bearing):
        """Recheck the exact snapshot immediately before handing over wheel writes."""
        with self.lock:
            current, fault = self._visible_bearing_status(self.clock() if now is None else now)
            if fault and fault != "alignment_bearing_unavailable":
                return fault
            if bearing is None:
                return "alignment_bearing_unavailable"
            if bearing.camera_generation != self.generation or (
                    current is not None and bearing.identity != current.identity):
                return "owner_or_camera_changed"
            if current is None:
                return fault
            return None if current == bearing else "alignment_bearing_superseded"

    def _revoke_contradicted_owner(self, target, cap, stamp):
        owner = self._execution_identity
        if owner is None:
            return
        reported = tuple(target.get(k) for k in ("session_id", "binding", "track_id"))
        binding_withdrawn = (reported == (owner[0], owner[1]+1, None)
                             and target.get("withdrawal_kind") == "contradiction"
                             and target.get("status") == "searching"
                             and target.get("detected") is False and target.get("bbox") is None)
        if binding_withdrawn:
            # The detector has advanced its binding. A delayed positive under
            # the retired binding cannot re-establish motion or a gesture.
            _remember(self._retired_bindings, owner[0], owner[1], 16)
            if self._edge_head is not None:
                self._withdraw_edge(cap, stamp)
        if binding_withdrawn or (reported == owner and target.get("appearance_status") in
                                ("rejected", "contradicted")):
            self._map_bearings.pop(owner, None)
            self._edge_sighting = self._edge_anchor = self._execution_identity = None

    @staticmethod
    def _real_rgb(image):
        # An exact archive index can preserve a missing image's original
        # detector metadata. It does not supply pixels for edge continuity.
        return isinstance(image, np.ndarray) and image.ndim in (2, 3) and image.size > 0

    def _withdraw_edge(self, cap, stamp, *, source_stamp=None):
        """Revoke the current edge metric interval at the real source boundary."""
        source_stamp = stamp if source_stamp is None else source_stamp
        if self._edge_head is None or self._edge_metrics:
            self._edge_invalidated_at = source_stamp
        self._edge_head = (cap, stamp)
        self._edge_metrics.clear()
        self._edge_floor = max(self._edge_floor, source_stamp)
        self._target_head = (cap, stamp, None)

    def _has_edge_metric(self, now):
        latest = next(reversed(self._edge_metrics), -math.inf)
        return 0 <= now-latest < _TARGET_AGE_S

    def _note_edge(self, event, identity, direction, received):
        target = event["target"]
        cap, stamp = target["capture_id"], target["captured_at"]
        edge_sighting, anchor, loss = self._edge_sighting, self._edge_anchor, self._loss
        if (identity is None or self._execution_identity != identity or self._operator or self._terminal
                or self._restart_gesture_after is not None or stamp <= self._edge_operator_floor
                or target.get("reason") != "track_continuity" or target.get("last_seen_at") != stamp
                or target.get("appearance_status") not in ("supported", "trusted")
                or target.get("lateral_source") or target.get("resume_search_origin")
                or target.get("withdrawal_kind") or (event.get("reacquire") or {}).get("near_field_occluded")):
            return False
        if (edge_sighting is None or edge_sighting[0] != identity or cap <= edge_sighting[1]
                or not 0 < stamp-edge_sighting[2] <= _EDGE_CONTINUITY_S):
            if not self._fresh_edge_commitment(event, identity, received):
                return False
            # Preserve visual continuity while the exact CAP's metric finishes.
            # This CAP grants no bearing until the metric agrees. A later real
            # detection can independently link back to its committed box.
            event["edge_commitment"] = True
            self._edge_sighting = (identity, cap, stamp)
            self._end_search(stamp)
            self._loss = self._search_trial = None
            return True
        if edge_sighting != anchor:
            prior = self.targets.get((self.generation, edge_sighting[2]))
            if prior is None or prior[2] != identity:
                return False
            if prior[0].get("edge_commitment") or prior[0].get("edge_visual_chain"):
                selected = next((p for p in event.get("candidates") or ()
                                 if isinstance(p, dict) and p.get("track_id") == identity[2]), None)
                prior_box = prior[0]["target"]["bbox"]
                if (selected is None or selected.get("previous_seen_at") != edge_sighting[2]
                        or not _bbox_matches(selected.get("previous_bbox"), prior_box)):
                    return False
                event["edge_visual_chain"] = True
        self._edge_sighting = (identity, cap, stamp)
        self._search_trial = None
        # Real clipped positives can await a new metric even after the finite
        # sweep expires. They cannot reset the sweep anchor merely by arriving.
        continuing = (loss is not None and loss.edge_only and loss.direction == direction
                      and anchor is not None and loss.anchor == anchor[1:])
        if (anchor is not None and anchor[0] == identity and anchor[1] < cap
                and 0 < stamp-anchor[2] <= (_EDGE_CONTINUITY_S if not continuing else LossSearch.duration_s)
                and 0 <= received-stamp < _TARGET_AGE_S):
            self._loss = LossSearch(self.generation, identity, anchor[1], anchor[2], direction,
                                    cap, stamp, received, edge_only=True, bearing_s=stamp,
                                    observed=True)
        else:
            self._end_search(stamp)
            self._loss = None
        return True

    def _visible_edge_transfer(self, event, identity, direction, received):
        """Bridge a proven consecutive visual handoff without changing the metric owner."""
        target = event["target"]
        cap, stamp = target["capture_id"], target["captured_at"]
        owner = self._execution_identity
        if (owner is None or identity is None or identity[0] != owner[0] or identity[1] != owner[1]+1
                or identity[2] == owner[2] or cap <= self._bearing_head[0]
                or target.get("reason") != "track_continuity"
                or target.get("appearance_status") not in ("supported", "trusted")
                or len(event.get("candidates") or ()) != 1):
            return None
        transfer = owner, identity
        prior = self._visible_bearing
        current = event["candidates"][0]
        previous_box = current.get("previous_bbox")
        if (transfer == self._bearing_transfer and prior is not None
                and current.get("previous_seen_at") == self._bearing_head[1]
                and _valid_box(previous_box) and _edge_direction(previous_box) == direction
                and max(prior.exposure_s, self._search_ir_veto_at, self._edge_operator_floor) < stamp
                and 0 < stamp-prior.exposure_s < _TARGET_AGE_S):
            predecessor = self.targets.get((self.generation, self._bearing_head[1]))
            prior_box = predecessor[0]["target"].get("bbox") if predecessor else None
            if _valid_box(prior_box) and tuple(prior_box) == tuple(previous_box):
                return transfer
        return transfer if self._fresh_edge_commitment(event, identity, received, visual_direction=direction) else None

    def _fresh_edge_commitment(self, event, identity, received, *, visual_direction=0):
        """Prove the current CAP closed the real provisional appearance review."""
        target = event["target"]
        cap, stamp = target["capture_id"], target["captured_at"]
        review = event.get("reacquire") or {}
        commitment = review.get("committed_review") or {}
        learning = review.get("learning_review") or {}
        deadline = commitment.get("deadline")
        if (review.get("reason") != "supported_committed" or review.get("provisional") is not False
                or commitment.get("track_id") != identity[2] or commitment.get("ambiguous_return") is not False
                or commitment.get("discontinuous_reacquisition") is not True
                or commitment.get("negative_count") != 0 or commitment.get("mature") is not False
                or (learning.get("binding"), learning.get("track_id")) != identity[1:]
                or learning.get("reason") != "reacquisition_learning_pending" or learning.get("positive_count") != 0
                or not isinstance(deadline, (int, float)) or deadline != target.get("review_origin_until")
                or not math.isclose(deadline-stamp, _COMMITTED_REVIEW_S, rel_tol=0., abs_tol=1e-6)
                or not 0 <= received-stamp < _TARGET_AGE_S):
            return False
        prior_cap, prior_stamp, _ = self._target_head
        if not prior_cap < cap or not 0 < stamp-prior_stamp <= _EDGE_CONTINUITY_S:
            return False
        key = (self.generation, prior_stamp)
        prior_frame, prior_entry = self.images.get(key), self.targets.get(key)
        if prior_frame is None or prior_entry is None or prior_frame[0] != prior_cap or not self._real_rgb(prior_frame[1]):
            return False
        prior_event = prior_entry[0]
        prior = prior_event["target"]
        prior_review = prior_event.get("reacquire") or {}
        appearance = ("supported", "trusted")
        if visual_direction:
            # The unknown first trial is usable only as the exact observed
            # predecessor of today's exclusive, positively committed owner.
            current = event["candidates"][0]
            prior_people = prior_event.get("candidates") or ()
            box = prior.get("bbox")
            if (prior_review.get("reason") != "trial_started" or len(prior_people) != 1
                    or not _valid_box(box) or _edge_direction(box) != visual_direction
                    or not isinstance(prior_people[0], dict)
                    or prior_people[0].get("track_id") != identity[2]
                    or prior_people[0].get("ambiguous") is not False
                    or tuple(prior_people[0].get("bbox") or ()) != tuple(box)
                    or current.get("previous_seen_at") != prior_stamp
                    or tuple(current.get("previous_bbox") or ()) != tuple(box)
                    or prior_stamp <= max(self._search_ir_veto_at, self._edge_operator_floor)):
                return False
            appearance += ("unknown",)
        return (tuple(prior.get(k) for k in ("session_id", "binding", "track_id")) == identity
                and prior.get("status") == "following" and prior.get("detected") is True
                and prior.get("provisional") is True and prior.get("last_seen_at") == prior_stamp
                and prior.get("appearance_status") in appearance
                and not prior.get("lateral_source") and not prior.get("withdrawal_kind")
                and not prior.get("resume_search_origin") and prior_review.get("provisional") is True
                and not (prior_entry[0].get("correction") or {}).get("pending")
                and not (prior_review.get("association_review") or {}).get("active")
                and not (prior_review.get("crossing_owner") or {}).get("held")
                and not prior_review.get("near_field_occluded")
                and prior_review.get("committed_review") is None)

    def _note_sighting(self, target, ident, *, real_rgb):
        previous = self._sighting
        cap, stamp = target["capture_id"], target["captured_at"]
        x = (target["bbox"][0]+target["bbox"][2])/2
        # At the edge prefer the side the person actually occupied. Near
        # centre, a sufficiently large displacement can break the tie.
        side = .5-x
        if abs(side) < .04:
            side = previous[3]-x if (previous and previous[0]==ident
                    and 0 < stamp-previous[2] <= _TARGET_AGE_S) else 0.
            if abs(side) < .015:
                side = 0.
        if (real_rgb and target.get("detected") is True and target.get("last_seen_at") == stamp
                and not target.get("resume_search_origin") and not target.get("withdrawal_kind")):
            self._map_sighting = (ident, cap, stamp)
        observed = (real_rgb and target.get("last_seen_at") == stamp
                    and target.get("appearance_status") in ("supported", "trusted")
                    and not target.get("resume_search_origin") and not target.get("withdrawal_kind"))
        self._sighting = (ident, cap, stamp, x, (1 if side>0 else -1 if side<0 else 0), observed)

    def _note_search(self, event, ident, *, real_rgb):
        """Called under lock for an exact RGB/candidate join, never an inferred detection."""
        target = event["target"]
        review = event.get("reacquire") or {}
        cap, stamp = target["capture_id"], target["captured_at"]
        previous = self._sighting
        old_loss = self._loss
        edge_loss = old_loss if old_loss is not None and old_loss.edge_only else None
        origin = (edge_loss.identity, edge_loss.anchor_cap, edge_loss.anchor_s) if edge_loss else previous
        if ident is None:
            self._last_unbound = max(stamp, self._last_unbound)
        reported = tuple(target.get(k) for k in ("session_id", "binding", "track_id"))
        trial = self._search_trial
        preserve_origin = (old_loss is not None and old_loss.identity == self._execution_identity
                           and old_loss.identity[0] == reported[0] and stamp > old_loss.loss_s
                           and old_loss.anchor_s > self._search_ir_veto_at and real_rgb
                           and self._operator is None and self._terminal is None
                           and self._restart_gesture_after is None and not review.get("near_field_occluded"))
        if (preserve_origin and reported[2] is not None and target.get("provisional") is True
                and target.get("detected") is True and target.get("status") == "following"
                and target.get("last_seen_at") == stamp and review.get("provisional") is True
                and any(isinstance(candidate, dict) and candidate.get("track_id") == reported[2]
                        and _bbox_matches(candidate.get("bbox"), target.get("bbox"))
                        for candidate in event.get("candidates") or ())
                and not target.get("withdrawal_kind") and not target.get("lateral_source")):
            # A visible uncommitted candidate does not replace the last real
            # sighting, nor does it refresh the last negative detector event.
            self._search_trial = reported, stamp
            return
        self._loss = self._search_trial = None
        real_negative = (target.get("status") == "searching" and target.get("detected") is False
                         and target.get("reason") in ("no_real_detection", "candidates_excluded"))
        trial_negative = (real_negative and target.get("provisional") is True
                          and (reported, target.get("last_seen_at")) == trial
                          and not target.get("withdrawal_kind") and not target.get("resume_search_origin"))
        original_stamp = (edge_loss.bearing_s if edge_loss is not None else previous[2] if previous else None)
        returned_origin = (target.get("status") == "searching" and target.get("detected") is False
                           and target.get("resume_search_origin") is True
                           and target.get("withdrawal_kind") == "unconfirmed"
                           and target.get("last_seen_at") == original_stamp
                           and (real_negative or (target.get("reason") == "candidate_unconfirmed"
                                                  and not event.get("candidates"))))
        if (preserve_origin and trial is not None and (trial_negative or returned_origin)
                and not (event.get("correction") or {}).get("pending")
                and not (review.get("crossing_owner") or {}).get("held")
                and not (review.get("association_review") or {}).get("active")
                and target.get("appearance_status") not in ("rejected", "contradicted")):
            self._loss = replace(old_loss, loss_cap=cap, loss_s=stamp, loss_received_s=self.clock())
            self._search_trial = trial
            return
        if self._operator or self._terminal or self._restart_gesture_after is not None:
            self._sighting = None
        elif ident is not None and not target.get("lateral_source"):
            self._note_sighting(target, ident, real_rgb=real_rgb)
        elif (origin and real_negative
              and not (event.get("correction") or {}).get("pending")
              and not (review.get("crossing_owner") or {}).get("held")
              and not (review.get("association_review") or {}).get("active")
              and target.get("appearance_status") not in ("rejected","contradicted")
              and not target.get("resume_search_origin")
              and not target.get("provisional") and not target.get("withdrawal_kind")
              and reported == origin[0]
              and target.get("last_seen_at") == original_stamp
              and cap > origin[1] and stamp > origin[2]):
            self._loss = LossSearch(self.generation, origin[0], origin[1], origin[2],
                                    edge_loss.direction if edge_loss else previous[4], cap, stamp, self.clock(),
                                    edge_only=edge_loss is not None, bearing_s=edge_loss.bearing_s if edge_loss else None,
                                    observed=real_rgb and (self._edge_anchor == origin if edge_loss else previous[5]))
        else:
            self._sighting = None
        if old_loss is not None and (self._loss is None or self._loss.anchor != old_loss.anchor
                                     or self._loss.identity != old_loss.identity):
            self._end_search(stamp, old_loss)

    def _end_search(self, stamp, loss=None):
        """Under lock: retain the first real event ending a search, never a poll."""
        loss = self._loss if loss is None else loss
        if loss is not None:
            key = loss.identity, loss.anchor
            if key not in self._ended_search:
                _remember(self._ended_search, key, stamp, 256)

    def execution_invalidation_at(self, plan, reason):
        """Source boundary for an explicitly ended loss episode, not new motion authority."""
        if reason in ("front_ir","side_ir","ir_unavailable","ir_stale"):
            with self.lock:
                if self._ir is not None and self._common_interlock(self.clock())==reason:
                    return self._ir[0]+_IR_MAX_AGE_S if reason=="ir_stale" else self._ir_blocked_at
            return None
        if reason in ("search_sighting_revoked_by_ir", "alignment_bearing_revoked_by_ir"):
            with self.lock:
                return self._search_ir_veto_at
        if reason in ("alignment_bearing_unavailable", "alignment_bearing_superseded"):
            with self.lock:
                stamp = self._bearing_boundary_s
                return stamp if math.isfinite(stamp) else None
        if reason == "alignment_bearing_stale":
            with self.lock:
                return (self._visible_bearing.exposure_s + _TARGET_AGE_S
                        if self._visible_bearing is not None else None)
        if reason == "edge_metric_unavailable":
            with self.lock:
                return self._edge_invalidated_at
        if reason != "loss_search_ended" or getattr(plan, "search_anchor", None) is None:
            return None
        with self.lock:
            return self._ended_search.get((plan.target_id, plan.search_anchor))

    def loss_search(self, now):
        """Mode-specific authority, rechecked by the motor write guard."""
        with self.lock:
            now = self.clock() if now is None else now
            return self._available_search(now) if self._common_interlock(now) is None else None

    def exploration_support(self, now):
        """Real negative detections may support map exploration beyond a scan.

        This does not refresh the last positive sighting or the in-place scan's
        three-second budget. The exploration coordinator owns another finite
        episode and fresh map admission; the ordinary writer latches still win.
        """
        with self.lock:
            now = self.clock() if now is None else now
            loss = self._loss
            if (self._common_interlock(now) is None and loss is not None
                    and not loss.edge_only and 0 <= now-loss.loss_s < _TARGET_AGE_S
                    and self._execution_identity == loss.identity):
                return loss
            return None

    def metric_capture_anchor(self, cap, depth_stamp, *, rgb_exposure=False):
        """Original RGB callback key for this exact registered metric CAP.

        RGB and depth may differ by a fraction of a millisecond. The exact
        joined capture, rather than a global tolerance or a new timestamp,
        proves that a depth metric belongs to the last visual sighting.
        """
        with self.lock:
            for key,image in reversed(self.images.items()):
                if key[0] != self.generation or image[0] != cap:
                    continue
                pair=self.depths.get(key)
                if pair is not None and pair[1].get("depth_capture_monotonic")==depth_stamp:
                    return image[2] if rgb_exposure else key[1]
        return None

    def _available_search(self, now):
        support = self._loss
        if (support is not None and 0 <= now-support.loss_s < _TARGET_AGE_S
                and 0 < now-support.anchor_s < support.duration_s
                and not (support.edge_only and self._has_edge_metric(now))):
            return support
        return None

    def _edge_route_fault(self, plan, now):
        metric = self._edge_metrics.get(plan.target_stamp)
        if plan.target_stamp < self._edge_floor or (self._edge_head is not None
                and (metric is None or metric[1] != plan.target_id
                     or not 0 <= now-plan.target_stamp < _TARGET_AGE_S)):
            return "edge_metric_unavailable"
        return None

    @staticmethod
    def _search_matches(search, plan, anchor):
        return (search is not None and search.identity == plan.target_id and search.anchor == anchor
                and (not getattr(plan, "wheel_search_recovery", False)
                     or (search.observed and search.direction != 0 and plan.distance_m == 0
                         and getattr(plan, "exploration_token", None) is None
                         and search.direction*plan.angle_rad >= 0))
                and (not search.edge_only or (getattr(plan, "exploration_token", None) is None
                     and plan.distance_m == 0 and search.direction*plan.angle_rad >= 0)))

    def _recovered_search_ir_veto(self, plan):
        # Only a stationary cross-reset scan can borrow a pre-reset sighting.
        return (getattr(plan, "search_recovery_at", None) is not None
                and plan.target_stamp <= self._search_ir_veto_at)

    def route_interlock(self, now, generation, plan):
        # Sample operator, IR, stream generation and identity together. In particular a
        # previously issued FOLLOW must not cross loss/reacquisition of even the same ID.
        with self.lock:
            now = self.clock() if now is None else now
            fault = self._common_interlock(now)
            if fault:
                return fault
            if generation != self.generation:
                return "owner_or_camera_changed"
            if plan.search_anchor is not None:
                search = self._available_search(now)
                if not self._search_matches(search, plan, plan.search_anchor):
                    return "loss_search_ended"
                if self._recovered_search_ir_veto(plan):
                    return "search_sighting_revoked_by_ir"
            else:
                fault = self._edge_route_fault(plan, now)
                if fault:
                    return fault
                fault = self._identity_interlock(now)
                if fault:
                    return fault
                if self._target_head[2] != plan.target_id or plan.target_stamp < self._last_unbound:
                    return "owner_or_camera_changed"
            return None

    def execution_interlock(self, now, generation, plan):
        """Check independent latches for an already accepted, bounded action.

        A detector's missed frame or aged target is not a new identity decision.
        The executor consumes its finite checked geometry in that case. A new
        positively bound identity, camera owner, operator or hardware latch still
        supersedes the old action immediately.
        """
        with self.lock:
            now = self.clock() if now is None else now
            fault = self._common_interlock(now)
            if fault:
                return fault
            if generation != self.generation:
                return "owner_or_camera_changed"
            anchor = getattr(plan, "search_anchor", None)
            if anchor is not None:
                # A real positive sighting ends this loss episode, even when
                # ownership is unchanged and the next plan is still computing.
                # Do not use _available_search here: source age only limits new
                # admissions, not this already accepted finite search segment.
                loss = self._loss
                if (not self._search_matches(loss, plan, anchor)
                        or (loss.edge_only and self._has_edge_metric(now))):
                    return "loss_search_ended"
                if self._recovered_search_ir_veto(plan):
                    return "search_sighting_revoked_by_ir"
            elif self._edge_route_fault(plan, now):
                return "edge_metric_unavailable"
            owner = self._target_head[2] or self._execution_identity
            if owner is None:
                return "identity_unconfirmed"
            if owner != plan.target_id:
                return "owner_or_camera_changed"
            return None

    def range(self, observation):
        obj = _record(observation)
        with self.lock:
            key = (self.generation, obj["roi_timestamp"])
            source = self._person_inputs.get(key) or self.images.get(key)
            if source is not None and source[0] == obj["capture_id"] and obj["sampled_at"] == key[1]:
                old = self.ranges.get(key)
                if old is not None and old[0] == obj:
                    return
                _remember(self.ranges, key, (obj, self.clock()), 40)
                if obj.get("longitudinal_qualified") is not True or old is not None:
                    self._reject_edge_source(key, obj["capture_id"])
                if key in self.targets:
                    self.dirty.add(key)
                    self.people_ready.set()

    def imu(self, camera_generation, kind, imu_generation, device_us, stamp, clock_source, received, raw):
        if (kind not in ("accel", "gyro") or clock_source not in ("global", "system") or device_us <= 0
                or len(raw) != 3 or not all(math.isfinite(v) for v in (*raw, stamp, received))):
            return
        with self.lock:
            if not self._epoch(camera_generation):
                return
            if self._imu_generation is not None and imu_generation < self._imu_generation:
                return
            if imu_generation != self._imu_generation:
                self._gyro.clear()
                self._imu_generation = imu_generation
            sample = IMUSample(kind, camera_generation, imu_generation, int(device_us), stamp, received, tuple(raw))
            self.imu_queue_overruns += len(self._imu) == self._imu.maxlen
            self._imu.append(sample)
            if kind == "gyro":
                self._gyro.append(sample)

    def wheel(self, feedback, *, accepted):
        """Record only actual feedback from the external single motor owner."""
        if not isinstance(feedback, dict) or type(accepted) is not bool:
            raise ValueError("invalid measured wheel feedback")
        row = {k: float(feedback[k]) for k in ("timestamp", "left_rpm", "right_rpm")}
        if not all(map(math.isfinite, row.values())):
            raise ValueError("non-finite measured wheel feedback")
        with self.lock:
            self._wheel.append(dict(row, accepted=accepted, received_s=self.clock()))
            self._execution_wheels.append((row["timestamp"],row["left_rpm"],row["right_rpm"],accepted))

    def verified_rollback_history(self, samples):
        """Keep proven coast measurements only in the depth-retention history."""
        rows=tuple((float(r['timestamp']),float(r['left_rpm']),float(r['right_rpm']),True)
                   for r in samples)
        if (any(not all(map(math.isfinite,r[:3])) for r in rows)
                or any(a[0]>=b[0] for a,b in zip(rows,rows[1:]))):
            raise ValueError('invalid verified rollback wheel history')
        with self.lock:
            # The sole writer holds the bus and must deliver these before the
            # two ordinary zero rows. Fail closed on an ordering violation.
            if rows and self._execution_wheels and rows[0][0]<=self._execution_wheels[-1][0]:
                raise ValueError('rollback feedback is not newer than wheel history')
            self._execution_wheels.extend(rows)

    def execution_wheel_history(self):
        """Read measured support without consuming the mapper's motion queue."""
        with self.lock:
            return tuple(self._execution_wheels)

    @property
    def ir_stop_enabled(self):
        return self._ir_stop_enabled

    def infrared(self, reason, sampled_s):
        if not self.ir_stop_enabled:
            return
        with self.lock:
            prior_at, prior_reason = self._ir
            if reason is None:
                self._ir_blocked_at = None
            elif (math.isfinite(sampled_s) and 0<=self.clock()-sampled_s<=_IR_MAX_AGE_S
                    and (self._ir_blocked_at is None or reason!=prior_reason
                         or not 0<=sampled_s-prior_at<=_IR_MAX_AGE_S)):
                self._ir_blocked_at = sampled_s
            if reason in ("front_ir", "side_ir") and reason != prior_reason:
                self._map_gate_floor = max(self._map_gate_floor, sampled_s)
            self._ir = (sampled_s, reason)
            if reason in ("front_ir", "side_ir") and 0 <= self.clock()-sampled_s <= _IR_MAX_AGE_S:
                # Save the physical sample even if another latch masks it
                # from the controller. A later clear does not revive the sighting.
                self._search_ir_veto_at = max(self._search_ir_veto_at, sampled_s)

    def operator(self, reason):
        with self.lock:
            if bool(reason) != bool(self._operator):
                self._map_gate_floor = self.clock()
                self._map_sighting = None
                self._map_rgb_sightings.clear()
                self._map_bearings.clear()
                self._map_search_bearings.clear()
                self._map_trial_metric = self._map_trial_context = None
                self._map_previous_box = None
            if reason and not self._operator:
                self._edge_operator_floor = self.clock()
                self._edge_sighting = self._edge_anchor = None
            self._operator = reason
            if reason:
                # Pausing ends this episode at the real operator event. After
                # resume, polling the revoked route must not keep moving its
                # source boundary beyond a new, independently checked plan.
                self._end_search(self.clock())
                self._sighting = self._loss = self._search_trial = None
                self._visible_bearing = None
                self._bearing_transfer = None
                if self._edge_head is not None:
                    self._withdraw_edge(*self._edge_head)

    def stop(self, reason):
        with self.lock:
            self._terminal = self._terminal or reason

    def map_motion_gate(self, now):
        """Latched hardware/operator boundary, independent of identity and RGB-D geometry."""
        with self.lock:
            return self.generation, self._map_gate_floor, self._common_interlock(now)

    def map_observations(self):
        """Latest bound target and genuine detector loss in the same camera generation."""
        with self.lock:
            return self._map_observations()

    def map_navigation_inputs(self, metric_owner=None):
        """Read tracking, metric ownership, and loss from the same detector update."""
        with self.lock:
            owner, loss, tf = self._map_observations()
            bearing = self._visible_bearing_status(self.clock())[0]
            saved = self._map_bearings.get(metric_owner)
            if saved is not None and saved[1].exposure_s > max(self._map_gate_floor, self._search_ir_veto_at):
                result = self._search_from_rgb(saved, loss)
                if result is not None:
                    loss, bearing = result
            return owner, loss, tf, bearing

    def _search_from_rgb(self, saved, loss):
        """Direction of the last measured person, paired with an actual newer detector verdict."""
        packet_stamp, anchor = saved
        identity = anchor.identity
        if (self._execution_identity is None or self._execution_identity[0] != identity[0]
                or identity[1] <= self._retired_bindings.get(identity[0], 0)
                or self._common_interlock(self.clock())):
            return None
        cap, stamp, _ = self._target_head
        key = (self.generation, stamp)
        item, image = self.targets.get(key), self.images.get(key)
        if (item is None or image is None or image[0] != cap or not self._real_rgb(image[1])
                or cap < anchor.cap or image[2] < anchor.exposure_s):
            return None
        event, received, _, _ = item
        t = event["target"]
        reported = tuple(t.get(k) for k in ("session_id","binding","track_id"))
        context = self._map_trial_context
        resumed = (context is not None and context[0] == self._execution_identity == identity
                   and t.get("resume_search_origin") is True and t.get("withdrawal_kind") == "unconfirmed"
                   and t.get("detected") is False and t.get("status") == "searching"
                   and t.get("reason") in ("candidate_unconfirmed", "no_real_detection")
                   and t.get("last_seen_at") == packet_stamp and not event.get('candidates')
                   and not (event.get("correction") or {}).get("pending")
                   and not ((event.get("reacquire") or {}).get("crossing_owner") or {}).get("held")
                   and not ((event.get("reacquire") or {}).get("association_review") or {}).get("active"))
        if (t["capture_id"] != cap or reported[0] != identity[0] or not resumed and (t.get("withdrawal_kind")
                or t.get("resume_search_origin")) or t.get("lateral_source")
                or t.get("appearance_status") in ("contradicted", "rejected")
                or (event.get("reacquire") or {}).get("near_field_occluded")
                or not anchor.exposure_s <= image[2] <= received):
            return None
        captured = self._map_search_bearings.get(reported)
        selected = None
        size_bearing = event.get('size_only_bearing')
        if (size_bearing is not None and reported == identity and cap > anchor.cap
                and size_bearing.cap == cap and size_bearing.exposure_s == image[2]):
            kind = 'size_only_bearing'
            selected = (stamp, size_bearing, size_bearing.direction)
        elif resumed and cap > anchor.cap:
            kind = 'detector_miss'
        elif cap == anchor.cap and reported == identity:
            kind = 'visible_bearing'
        elif (cap > anchor.cap and t.get("detected") is False
              and t.get("reason") in ("no_real_detection", "candidates_excluded")
              and t.get("status") == "searching" and not self._search_review_blocked(event)):
            if (captured and captured[0] == t.get("last_seen_at") and captured[1].cap > anchor.cap
                    and captured[1].exposure_s < image[2]):
                # A different trial binding never replaces the original search bearing.
                if reported != identity and t.get("provisional") is True:
                    original = self._map_search_bearings.get(identity)
                    if original and anchor.cap < original[1].cap < captured[1].cap:
                        selected = original
                else:
                    selected = captured
            elif reported != identity or t.get("last_seen_at") != packet_stamp:
                if (not t.get("provisional") or self._execution_identity != identity
                        or context != (identity, reported, t.get("last_seen_at"))):
                    return None
            elif loss is not None and loss.loss_cap == cap and (loss.bearing_s or loss.anchor_s) == anchor.exposure_s:
                return None
            kind = 'detector_miss'
        elif (cap > anchor.cap and t.get("detected") is True and t.get("status") == "following"
              and t.get("last_seen_at") == stamp and type(reported[1]) is int and reported[1] >= identity[1]
              and (t.get("provisional") is True or reported[1] > identity[1]
                   or event.get("continuing_owner") or self._search_review_blocked(event)
                   or captured and captured[0] == stamp)
              and any(isinstance(p, dict) and p.get("track_id") == reported[2]
                      and _bbox_matches(p.get("bbox"), t.get("bbox")) for p in event.get("candidates") or ())):
            kind = 'candidate_pending' if t.get("provisional") or self._search_review_blocked(event) else 'range_pending'
            if captured and captured[0] == stamp:
                selected = captured
            else:
                # A first, unproven handoff retains the last linked box of the
                # measured owner while the selector checks the new binding.
                previous = self._map_search_bearings.get(identity)
                if previous and anchor.cap < previous[1].cap < cap:
                    selected = previous
        else:
            return None
        steering, direction = None, anchor.direction
        if selected is not None:
            _, steering, last_side = selected
            direction = steering.direction if steering.cap == cap else last_side
        metric = None
        if (kind == 'candidate_pending' and steering is not None and steering.cap == cap
                and event.get('trial_bearing') == steering and self._map_trial_metric):
            source, original, measurement, cached = self._map_trial_metric
            # The range owner or detector can revise a result while projection is in
            # flight. Its old geometry loses eligibility immediately upon revision.
            if self.targets.get(source) is original and self.ranges.get(source) is measurement:
                current_range = self.ranges.get(key)
                z = measurement[0]['distance_m']
                if current_range is None or current_range is measurement:
                    metric = cached
                else:
                    current_z = _matching_range(current_range[0], t)
                    if current_z is not None and abs(z-current_z) <= max(.20, .15*z):
                        metric = cached
        turn = (self._trial_turn_observations(event, image[2], received)
                if kind == 'candidate_pending' and 'turn_predecessor' in event else None)
        search = LossSearch(self.generation, identity, anchor.cap, anchor.exposure_s, direction, cap,
                            image[2], received, observed=True, evidence_kind=kind, search_bearing=steering,
                            origin_direction=anchor.direction, trial_metric=metric, turn_observations=turn)
        return search, anchor if kind == 'visible_bearing' else None

    def _trial_turn_observations(self, event, exposure, received):
        stamp, old_exposure = event['turn_predecessor']
        old_key = self.generation, stamp
        previous = self.targets.get(old_key)
        t = event['target']
        old_depth = self.ranges.get(old_key)
        new_depth = self.ranges.get((self.generation, t['captured_at']))
        if previous is None or old_depth is None or self._registered_geometry is None:
            return None
        old_event = previous[0]
        old = old_event['target']
        old_box, box = old.get('bbox'), t['bbox']
        if (not old.get('detected') or not old.get('provisional') or old.get('appearance_status') not in ('supported', 'trusted')
                or self._search_review_blocked(old_event) or len(old_event['candidates']) != 1
                or old_event['candidates'][0].get('ambiguous') is not False
                or not _bbox_matches(old_box, event['candidates'][0].get('previous_bbox'))):
            return None
        owner = tuple(t[k] for k in ('session_id','binding','track_id'))
        if owner != tuple(old[k] for k in ('session_id','binding','track_id')):
            return None
        prior_z = _matching_range(old_depth[0], old)
        z = _matching_range(new_depth[0], t) if new_depth is not None else None
        # A not-yet-published range can supply no distance. Only an established
        # sequence with a measured predecessor may steer on the new ray alone.
        # A present but unqualified range is an explicit withdrawal.
        if prior_z is None or new_depth is not None and z is None:
            return None
        if any(not _MIN_DEPTH_MM <= value*1000 <= _MAX_DEPTH_MM for value in (prior_z,z) if value is not None):
            return None
        if new_depth is None and (self.clock()-old_exposure >= MAP_OBSERVATION_HORIZON_S
                or not ('trial_bearing' in old_event or 'turn_predecessor' in old_event)):
            return None
        centers = tuple(((b[0]+b[2])*.5, (b[1]+b[3])*.5) for b in (old_box, box))
        ray = VisibleBearing(t['capture_id'], self.generation, owner, exposure, received, centers[1][0]-.5)
        return TrialTurnObservations(old_exposure, ray, centers, prior_z, z, self._registered_geometry)

    def _map_observations(self):
        loss = self._loss
        if loss is not None:
            # A real, continuously associated RGB detection also counts as a
            # sighting while expensive appearance review is pending.
            source = (loss.identity, loss.anchor_cap, loss.anchor_s)
            image = self.images.get((loss.generation, loss.loss_s))
            if (not loss.observed and self._map_sighting == source and image is not None
                    and image[0] == loss.loss_cap and self._real_rgb(image[1])):
                loss = replace(loss, observed=True)
            anchor = self._map_rgb_sightings.get((loss.identity,loss.anchor_s))
            bearing = self._map_rgb_sightings.get((loss.identity,loss.bearing_s))
            if (not loss.observed or loss.identity != self._execution_identity or
                    image is None or image[0] != loss.loss_cap or not self._real_rgb(image[1]) or
                    anchor is None or anchor[0] != loss.anchor_cap or
                    (loss.bearing_s is not None and bearing is None)):
                loss = None
            else:
                # Legacy joins use the earliest packet clock as their key.
                # World observations, visible bearings and search all use
                # the actual RGB exposure of each joined frame.
                loss = replace(loss,anchor_s=anchor[1],loss_s=image[2],
                               bearing_s=bearing[1] if bearing is not None else None)
        return self._target_head[2], loss, self.sensor_tf

    def authority(self):
        with self.lock:
            return self.generation, (None if self._edge_head is not None and not self._has_edge_metric(self.clock())
                                     else self._target_head[2])

    def follow_shadow_permission(self, person):
        """Read the current identity and latches together; never authorize writes."""
        with self.lock:
            now=self.clock()
            authority=(self.generation,self._target_head[2])
            hazard=self._common_interlock(now) or self._identity_interlock(now)
            if not hazard and person is not None:
                if (person.camera_generation,person.identity)!=authority:
                    hazard="owner_or_camera_changed"
                elif person.exposure_s<max(self._last_unbound,self._edge_operator_floor):
                    hazard="target_before_identity_or_operator_boundary"
            return authority,hazard

    def gesture_paused(self):
        with self.lock:
            return self._operator == "gesture_paused"

    def _common_interlock(self, now):
        if self._terminal:
            return self._terminal
        if self._camera_generation_source is not None and self._camera_generation_source() != self._bound_generation:
            return "camera_rebinding"
        if self._restart_gesture_after is not None:
            return "camera_rebound_requires_new_gesture"
        if self._operator:
            return self._operator
        return self._infrared_interlock(now)

    def _infrared_interlock(self, now):
        if self._ir is None:
            return None
        ir_at, reason = self._ir
        return reason if 0 <= now-ir_at <= _IR_MAX_AGE_S else "ir_stale"

    def infrared_interlock(self):
        with self.lock:
            return self._infrared_interlock(self.clock())

    def interlock(self, now=None):
        with self.lock:
            now = self.clock() if now is None else now
            return self._common_interlock(now) or self._identity_interlock(now)

    def _identity_interlock(self, now):
        _, captured, ident = self._target_head
        if self._edge_head is not None and not self._has_edge_metric(now):
            return "edge_metric_unavailable"
        if ident is None:
            if self._loss is not None:
                if now-self._loss.anchor_s >= self._loss.duration_s:
                    return "loss_search_timeout"
                if now-self._loss.loss_s >= .35:
                    return "loss_detector_stale"
            return "identity_unconfirmed"
        if not 0 <= now-captured <= .35:
            return "target_stale"
        return None

    def _visual_evidence(self, generation, cap, stamp, ready):
        """Called under hub.lock; only already-arrived causal detector evidence."""
        now=self.clock()
        if not isinstance(ready,(int,float)) or not math.isfinite(ready) or ready>now:
            return None,None
        for source,(evt,received,_,_) in reversed(self.targets.items()):
            if (source[0]==generation and received<=now
                    and evt["target"]["capture_id"]<=cap and 0<=stamp-source[1]<=.25
                    and isinstance(evt.get("candidates"),list)):
                if received>ready and (received>ready+.100 or now>ready+.100):
                    continue
                boxes=tuple(tuple(b) for b in person_boxes_for(evt))
                if boxes or not evt["candidates"]:
                    return boxes,received
        return None,None

    def visual_for(self, packet):
        """Enrich only an original packet's mask, never its source time/pixels."""
        stamp=getattr(packet,"capture_source_s",None)
        if not isinstance(stamp,(int,float)) or not math.isfinite(stamp):
            return None
        with self.lock:
            if (packet.camera_generation!=self.generation
                    or self.images.get((packet.camera_generation,stamp),(None,))[0]!=packet.cap):
                return None
            boxes,received=self._visual_evidence(packet.camera_generation,packet.cap,stamp,getattr(packet,"hub_ready_s",None))
            return None if boxes is None else replace(packet,person_boxes=boxes,visual_mask_received_s=received)

    def take_frame(self):
        from .live_mapping import MappingInput
        with self.lock:
            self.frame_ready.clear()
            ticket,reader = self._registered_ticket,self.registered_reader
            registered_at=self._registered_ticket_received
            self._registered_ticket = None
            self._registered_ticket_received=None
            needs_read = reader is not None and ticket is not None and ticket not in self.depths
            if needs_read:self._active_registration=(ticket,registered_at)
        if needs_read:
            try:
                reader(*ticket)
            finally:
                with self.lock:
                    if self._active_registration is not None and self._active_registration[0]==ticket:
                        self._active_registration=None
        with self.lock:
            if self.binding is None or self._mapping is None:
                return None
            mapped, self._mapping = self._mapping, None
            cap, key, image, depth, clocks, ready = mapped
            self._last_map = cap
            boxes,received=self._visual_evidence(key[0],cap,key[1],ready)
            visual_deadline=ready+.100 if received is not None and received>ready else None
            gyro = tuple((g.device_us, *g.xyz) for g in self._gyro
                         if g.camera_generation == key[0] and abs(g.device_us-clocks["color_device_us"]) <= 500000)
            tf=self.sensor_tf if self.tf_mount is not None and self._bound_generation==key[0] else None
            if self.tf_mount is not None and tf is None:
                return None
            return MappingInput(cap, key[0], int(clocks["color_device_us"]), int(clocks["depth_device_us"]),
                                clocks["color_capture_monotonic"], clocks["depth_capture_monotonic"],
                                image, depth, self.binding, boxes, gyro, hub_ready_s=ready,
                                capture_source_s=key[1],visual_deadline_s=visual_deadline,
                                visual_mask_received_s=received,sensor_tf=tf,imu_generation=self._imu_generation)

    def _read_person_depth(self, key, entry, reader):
        # A lookup on the person worker never holds a hub lock. If a detector
        # revision or rebind occurs, its own ticket wins. A range that arrived
        # in the meantime can be used directly with the same pixels.
        outcome = reader(*key)
        with self.lock:
            if key[0] != self.generation or self.targets.get(key) is not entry:
                return None
            ticket = self._person_inputs.get(key)
            pair = ticket[2] if ticket is not None else self.depths.get(key)
            if pair is not None:
                outcome = "camera_exact"
                self.dirty.discard(key)
                if not self.dirty:
                    self.people_ready.clear()
            elif not isinstance(outcome, str) or outcome == "source_miss":
                outcome = "source_miss" if key in self._registered_arrivals else "not_delivered"
            elif (outcome in ("depth_cache_busy", "metadata_cache_busy")
                    and self._person_inputs and key == max(self._person_inputs)
                    and (self._person_retry is None or key > self._person_retry[0])):
                self._person_retry = (key, True)
            return pair, self.ranges.get(key), outcome

    def take_people(self, *, newest_one=False):
        with self.lock:
            self.people_ready.clear()
            binding = self.binding
            self.dirty.intersection_update(self.targets)
            pending_count = len(self.dirty)
            if newest_one and self.dirty:
                # Publish this result before starting another projection. Remaining sources
                # stay eligible, including late range revisions to an older detection.
                keys = (max(self.dirty),)
            else:
                keys = sorted(self.dirty)
            reader = self._person_reader
            pending = [(key, self.targets[key], self._person_inputs.get(key), self.depths.get(key),
                        self.ranges.get(key), self.images[key][2] if key in self.images else None)
                       for key in keys]
            self.dirty.difference_update(keys)
            if self.dirty:
                self.people_ready.set()
        people = []
        for key, entry, ticket, pair, ref, rgb_at in pending:
            started, cpu = self.clock(), time.thread_time()
            gen, stamp = key
            evt, published, identity, visual_identity = entry
            lookup = "hub_cache" if pair is not None else "not_delivered"
            if ticket is not None:
                rgb_at = ticket[1]
                if ticket[2] is not None:
                    pair, lookup = ticket[2], "target_cache"
                elif newest_one and reader is not None and 0 <= started-stamp < MAP_OBSERVATION_HORIZON_S:
                    refreshed = self._read_person_depth(key, entry, reader)
                    if refreshed is None:
                        continue
                    pair, ref, lookup = refreshed
            depth, timing = pair if pair is not None else (None, {})
            exposure = timing.get("depth_capture_monotonic", stamp)
            deadline = min(stamp, exposure) + MAP_OBSERVATION_HORIZON_S
            if newest_one and started >= deadline:
                depth, lookup = None, "source_expired"
            geom = camera_geometry(binding, depth.shape) if binding is not None and depth is not None else None
            trial = evt.get('trial_bearing') if newest_one and visual_identity is None else None
            qualified = trial is not None and ref is not None and _matching_range(ref[0], evt['target']) is not None
            result = target_observation(depth, geom, self.mount, evt, ref[0] if ref else None,
                                        edge_continuity=identity is not None,
                                        continuing_owner=evt.get("continuing_owner", False) or qualified,
                                        torso_pixels=self._torso_pixels)
            xy = result["target_xy"]
            cap = evt["target"]["capture_id"]
            status = result["target_status"]
            trial_xy = tuple(xy) if qualified and xy is not None else None
            if xy is not None and visual_identity is None:
                xy, status = None, "provisional_range" if trial_xy is not None else "identity_withdrawn"
            now = self.clock() if xy is not None or trial_xy is not None else published
            authority = None
            if newest_one and self.clock() >= deadline:
                xy, trial_xy, status = None, None, "metric_source_expired"
            elif result["target_edge_direction"] and identity is not None:
                if evt.get("edge_commitment") and ref is None:
                    xy, status = None, "edge_commitment_waiting_for_range"
                elif xy is not None and self._publish_edge_metric(key, entry, ref, cap, exposure, now):
                    authority = max(stamp, exposure)
                else:
                    if pair is not None and ref is not None and result["target_xy"] is None:
                        self._reject_edge_metric(key, entry, ref, cap)
                    xy, status = None, "edge_bearing_only"
            person = Person(cap, gen, exposure, max(published, ref[1] if ref else published, now),
                            identity, tuple(xy) if xy is not None else None,
                            status, tuple(tuple(b) for b in person_boxes_for(evt)),
                            published, ref[1] if ref else None, authority, rgb_at,
                            timing.get("hub_depth_received_s"), started, self.clock(),
                            (time.thread_time()-cpu)*1000, pending_count, trial, trial_xy, lookup)
            if newest_one:
                with self.lock:
                    if (self.generation != gen or self.targets.get(key) is not entry or
                            self.ranges.get(key) is not ref or pair is None and key in self.depths):
                        # A newer semantic input is requeued. Eviction of an
                        # immutable depth captured above does not revise it.
                        continue
                    if self.clock() >= deadline and (person.xy is not None or trial_xy is not None):
                        trial_xy = None
                        person = replace(person, xy=None, trial_xy=None, authority_s=None, status="metric_source_expired")
                    old = self._map_trial_metric
                    if old is None or cap >= old[3].cap:
                        if trial_xy is not None:
                            self._map_trial_metric = key, entry, ref, person
                        elif (old is not None and (old[3].cap == cap or trial is not None and
                                ref is not None and status != 'no_registered_depth')):
                            self._map_trial_metric = None
            people.append(person)
        return tuple(people)

    def _reject_edge_metric(self, key, entry, ref, cap):
        with self.lock:
            if self.targets.get(key) is entry and self.ranges.get(key) is ref:
                self._reject_edge_source(key, cap)

    def _reject_edge_source(self, key, cap):
        """A late weak verdict can revoke older evidence, never a newer metric."""
        if key[0] != self.generation or self._edge_head is None or self._edge_head[0] < cap:
            return
        latest = next(reversed(self._edge_metrics.values()), None)
        if cap == self._edge_head[0] or (latest is not None and latest[0] <= cap):
            self._withdraw_edge(*self._edge_head, source_stamp=key[1])

    def _publish_edge_metric(self, key, entry, ref, cap, exposure, now):
        """Commit only the still-current verdict on the original detector and range."""
        gen, stamp = key
        event, received, identity, _ = entry
        if ((ref is not None and not stamp <= ref[1] <= now) or not received <= now
                or not 0 <= now-min(stamp, exposure) < _TARGET_AGE_S):
            return False
        with self.lock:
            if (gen != self.generation or self._edge_head != (cap, stamp)
                    or self._operator or self._terminal or self._restart_gesture_after is not None
                    or stamp <= self._edge_operator_floor
                    or self._execution_identity != identity
                    or self.targets.get(key) is not entry or self.ranges.get(key) is not ref):
                return False
            self._end_search(min(stamp, exposure))
            self._loss = None
            self._note_sighting(event["target"], identity, real_rgb=True)
            self._edge_sighting = self._edge_anchor = (identity, cap, stamp)
            _remember(self._edge_metrics, exposure, (cap, identity), 16)
            if self._edge_floor == stamp:
                self._edge_floor = exposure
            self._target_head = (cap, stamp, identity)
            image = self.images.get(key)
            if event.get("edge_commitment") and image is not None and self._real_rgb(image[1]):
                self._note_visible_bearing(event, identity, received, exposure=image[2], committed_edge=True)
            return True

    def take_motion(self):
        with self.lock:
            imu, wheels = tuple(self._imu), tuple(self._wheel)
            self._imu.clear()
            self._wheel.clear()
        return imu, wheels

    def poll(self):
        people = self.take_people()
        frame = self.take_frame()
        return SensorBatch((frame,) if frame is not None else (), people, *self.take_motion())


class CameraRecovery:
    """Runs on the capture worker. A stream restart may keep its verified SDK owner."""
    def __init__(self, inputs, hub, events):
        self.inputs, self.hub, self.events = inputs, hub, events
        self.generation = inputs.capture_generation
        self.device = inputs.camera.sdk_device()
        self.binding = inputs.obstacle_preview_binding()
        if not hub.bind_camera(self.generation, self.binding, lambda: inputs.capture_generation):
            raise RuntimeError("Gemini generation changed during startup")
        if hub.sensor_tf is not None:
            events.emit('attue_tf_static',**hub.sensor_tf.payload())
        self.pending = self.first_seen = self.first_running = self.first_pair = None
        self.use_imu = True

    def _end(self, reason, detail):
        self.hub.stop(reason)
        message = "Gemini 无法恢复，正在停车并结束本轮。请等程序退出、检查相机连接后再启动。"
        self.events.emit("attue_camera_recovery", state=reason, detail=detail, operator_message=message)
        raise RuntimeError(f"{message} {detail}")

    def check(self, health, runtime):
        if not health or runtime.stop_event.is_set():
            return
        generation, state = health.get("generation"), health.get("state")
        if state == "exhausted":
            self.events.emit("camera_health", **health)
            self._end("camera_recovery_exhausted", health.get("last_error") or "RGB-D retries exhausted")
        if generation == self.generation or generation != self.inputs.capture_generation:
            return
        now = self.hub.clock()
        if self.pending != generation:
            self.pending, self.first_seen, self.first_running, self.first_pair = generation, now, None, None
            self.events.emit("attue_camera_recovery", state="waiting_for_stream", generation=generation,
                             operator_message="Gemini 断流，小车保持停止，正在等待相机恢复。")
        if state != "running":
            return
        if self.first_running is None:
            self.first_running = now
        pair = self.inputs.latest_registered_source
        if self.inputs.camera.sdk_device() is not self.device:
            self._end("camera_owner_changed", "RGB-D device ownership changed")
        imu = runtime.camera_imu
        status = imu.diagnostics() if imu is not None else {}
        cleanup_error = self.hub.imu_cleanup_error or status.get("cleanup_error")
        if cleanup_error:
            self._end("camera_imu_handles_retained", cleanup_error)
        # An already-retired optional IMU can release its device pointer.
        if imu is not None and imu.device is not self.device and (
                imu.device is not None or not status.get("disabled_reason")):
            self._end("camera_owner_changed", "IMU and RGB-D device ownership differ")
        current = (pair is not None and pair[0] == generation and self.first_seen < pair[1] <= now
                   and now-pair[1] <= .25)
        if current and (self.first_pair is None or pair[1]-self.first_pair > .25):
            self.first_pair = pair[1]
        if not current or pair[1] <= self.first_pair or status.get("cleanup_pending"):
            if now-self.first_running > 2.:
                self._end("camera_rebind_data_timeout", "missing consecutive RGB-D pairs or pending IMU cleanup")
            return
        binding = self.inputs.obstacle_preview_binding()
        if binding != self.binding:
            self._end("camera_calibration_changed", "active RGB-D calibration changed")
        raw = imu.raw_snapshot() if imu is not None else {}
        extrinsics = runtime._imu_camera_calibration or {}
        matched_imu = bool(imu is not None and not status.get("disabled_reason") and extrinsics.get("valid")
            and extrinsics.get("serial") == binding["device"]["serial"] and runtime._imu_optical_rotation is not None
            and all(raw.get(k) and self.first_seen < raw[k]["timestamp"] <= now
                and abs(raw[k]["timestamp"]-pair[1]) <= imu.config.max_age_sec for k in ("accel","gyro")))
        with runtime.lock:
            # Use the normal gesture/identity confirmation path. Old queued votes
            # and late confirmations cannot authorize this new camera generation.
            runtime.gesture_gate.reject_start()
            runtime._gesture_deferred_results = ()
            runtime._gesture_identity_confirmed = False
            runtime._gesture_identity_request = runtime._gesture_identity_result = None
            runtime._gesture_zone_blocked_at = max(runtime._gesture_zone_blocked_at, now)
            if not self.hub.bind_camera(generation, binding, lambda: self.inputs.capture_generation,
                                        gesture_after=now):
                return
            tf=self.hub.bind_imu_calibration(extrinsics if matched_imu else None,generation=generation)
            self.use_imu = matched_imu
            self.first_seen = now
            self.generation = generation
            runtime._imu_vision_origin = None
            if not matched_imu:
                runtime._camera_imu_controls_heading = False
        source = "RGB-D 和 IMU" if matched_imu else "RGB-D，使用视觉和轮速定位"
        if tf is not None:
            self.events.emit('attue_tf_static',**tf.payload())
        self.events.emit("attue_camera_recovery", state="rebound", generation=generation,
                         paired_imu=matched_imu, operator_message=f"Gemini 已恢复 {source}。请重新点赞确认跟随目标。")


class _InfraredSampler:
    """Single physical reader, independent of vision and legacy control ticks."""

    def __init__(self, hub, events, hal, inputs, legacy_reason):
        self.hub, self.events, self.hal = hub, events, hal
        self.backend = hal.IR_BACKEND
        self.side_blocks = inputs.sensors.config.side_ir_blocks_rotation
        self.legacy_reason = legacy_reason
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="attue-ir-sampler", daemon=True)
        self.last_sample = None
        self.last_log = -math.inf
        self.last_outcome = None
        self.max_gap = 0.

    def _read(self, started):
        if self.backend in ("iio", "sysfs"):
            read_iio = getattr(self.hal, "_read_iio_value", None)
            paths = getattr(self.hal, "_IDX_TO_IIO_PATH", None)
            if callable(read_iio) and paths is not None:
                # Only the equipped driver's public is_triggered() collapses
                # read errors into a trigger. Preserve fail-closed behavior
                # while reporting an IIO read failure distinctly here.
                active = self.hal.IR_TRIGGER_VALUE
                if read_iio(paths[1]) == active:
                    return "front_ir", started
                if self.side_blocks and any(read_iio(paths[idx]) == active for idx in (2, 0)):
                    return "side_ir", started
                return None, started
            return self.legacy_reason(), started

        read_http = getattr(self.hal, "_read_status", None)
        previous = getattr(self.hal, "_last_read_ts", 0.)
        if callable(read_http):
            status = read_http(force=True)
            if getattr(self.hal, "_last_read_ts", 0.) <= previous:
                # A failed request can return the cached payload. Keep its
                # original age instead of creating another clear sample.
                raise OSError("HTTP IR did not refresh")
            triggered = self.hal._mapped_triggered(status)
            reason = "front_ir" if triggered["front"] else None
            if reason is None and self.side_blocks and (triggered["left"] or triggered["right"]):
                reason = "side_ir"
            return reason, started
        reason = self.legacy_reason()
        read_at = getattr(self.hal, "_last_read_ts", 0.)
        if not math.isfinite(read_at) or read_at <= previous:
            raise OSError("HTTP IR did not refresh")
        return reason, min(started, read_at)

    def _run(self):
        clock = self.hub.clock
        while not self.stop.is_set():
            started = clock()
            error = None
            try:
                reason, sampled = self._read(started)
            except Exception as exc:
                reason, sampled = "ir_unavailable", None
                error = f"{type(exc).__name__}: {exc}"
            finished = clock()
            if self.stop.is_set():
                return
            if sampled is not None:
                if self.last_sample is not None:
                    self.max_gap = max(self.max_gap, sampled - self.last_sample)
                self.last_sample = sampled
                self.hub.infrared(reason, sampled)
            elif self.backend in ("iio", "sysfs"):
                # Preserve the local HAL's immediate stop on a failed read.
                self.hub.infrared(reason, started)
            outcome = (reason, error is not None)
            if outcome != self.last_outcome or finished - self.last_log >= 1.:
                self.events.emit("attue_ir_sample", backend=self.backend, result=reason or "clear",
                                 sampled_at=sampled, last_sample_at=self.last_sample, error=error,
                                 read_started_at=started, read_completed_at=finished,
                                 max_sample_gap_ms=1000.*self.max_gap)
                self.last_log, self.last_outcome = finished, outcome
                self.max_gap = 0.
            self.stop.wait(max(0., _IR_SAMPLE_INTERVAL_S - (clock() - started)))

    def close(self):
        self.stop.set()
        self.thread.join(1.)
        if self.thread.is_alive():
            raise RuntimeError("infrared sampler still shutting down")


class SensorSession:
    """One original RGB-D/YOLO owner with optional physical IR and a ShadowMotor.

    Call start() only after the operator starts a session. close() requests the
    original owner's regular shutdown and waits for it to release its handles.
    The normal legacy session lock spans opening, streaming and cleanup.
    """
    def __init__(self, legacy_root, parser, events, hub, *, record_dir=None, session_lock_held=False):
        self.legacy_root = Path(legacy_root).resolve()
        self.parser, self.events, self.hub = parser, events, hub
        self.record_dir = record_dir
        self.session_lock_held = session_lock_held
        self.runtime = self.thread = self.error = None
        self._stop = threading.Event()
        self.ready = threading.Event()
        self.done = threading.Event()

    def start(self):
        if self.thread is not None or self._stop.is_set():
            raise RuntimeError("sensor session is single-use")
        if not (self.legacy_root / "continuous_follow/runtime.py").is_file():
            raise ValueError("existing board runtime root unavailable")
        self.thread = threading.Thread(target=self._run, name="attue-sensor-owner", daemon=False)
        self.thread.start()
        return self

    def _run(self):
        hub = self.hub
        try:
            if str(self.legacy_root) not in sys.path:
                sys.path.insert(0, str(self.legacy_root))
            from continuous_follow.hardware import BoardInput, ShadowMotor, session_lock
            from continuous_follow.runtime import ContinuousRuntime
            from .person_continuity import DelayedPersonContinuation
            if self._stop.is_set():
                return
            if self.parser.get("astra_depth", "backend") != "orbbec_sdk_v2":
                raise ValueError("ATTUE live input requires existing Gemini SDK v2 profile")
            original_events = self.events
            ready = self.ready

            class Events:
                owner = None

                def __getattr__(self, name):
                    return getattr(original_events, name)

                def emit(self, event, **values):
                    runtime = self.owner
                    if event == "startup":
                        ready.set()
                    elif event == "camera_registered_pair" and values.get("status")=="published":
                        hub.registered(values.get("capture_generation"),values.get("source_monotonic"))
                    elif event in ("runtime_failure", "worker_failure", "shutdown", "process_failure"):
                        hub.stop(event)
                    elif event == "capture" and runtime is not None:
                        cap, stamp = values["capture_id"], values["captured_at"]
                        packet = runtime.packet
                        generation = runtime.inputs.capture_generation_for(stamp)
                        if (packet is not None and packet[:2] == (cap, stamp)
                                and generation == runtime.inputs.recovery.generation):
                            timing = values.get("camera_timing") or {}
                            color = (timing.get("color_capture_monotonic")
                                     if timing.get("source_monotonic") == stamp
                                     and timing.get("capture_generation") == generation else None)
                            hub.image(cap, stamp, generation, packet[2], color_exposure_s=color)
                    elif event == "target":
                        target = values["target"]
                        early = (target.capture_id, target.captured_at) == runtime.early_target_source
                        values["attue_geometry_at_detection"] = early
                        hub.target(target, values["candidates"], values.get("correction"), values.get("reacquire"),
                                   filter_rejections=values.get("person_filter_rejections") or ())
                    elif event == "range":
                        hub.range(values["range"])
                    elif event == "gemini_imu_cleanup_error":
                        hub.imu_cleanup_error = values.get("error") or "Gemini IMU cleanup failed"
                    elif event == "gesture_identity_confirmation":
                        hub.confirm_rebound_gesture(values)
                    elif event == "camera_imu_calibration":
                        tf=hub.bind_imu_calibration(values['calibration'],generation=runtime.inputs.capture_generation)
                        if tf is not None:
                            original_events.emit('attue_tf_static',**tf.payload())
                    return original_events.emit(event, **values)

            event_tap = Events()

            class Inputs(BoardInput):
                ir_sampler = None

                def open(self):
                    if self.sensors.config.ir_enable != hub.ir_stop_enabled:
                        raise RuntimeError("ATTUE infrared configuration mismatch")
                    super().open()
                    if not self.shared or not self.requires_exact_depth_pair:
                        raise RuntimeError("paired Gemini camera owner with exact source stamps required")
                    if hub.ir_stop_enabled and self.sensors.ir is None:
                        raise RuntimeError("existing real IR inputs unavailable")
                    self.recovery = CameraRecovery(self, hub, event_tap)
                    hub.set_registered_reader(self.published_depth, person_reader=self.person_depth)
                    if hub.ir_stop_enabled:
                        import ir_hal
                        self.ir_sampler = _InfraredSampler(hub, event_tap, ir_hal, self, super().obstacle_reason)
                        self.ir_sampler.thread.start()

                def camera_health(self):
                    health = super().camera_health()
                    self.recovery.check(health, event_tap.owner)
                    return health

                def published_depth(self, generation, stamp):
                    camera = self.camera
                    if camera is None or generation != self.recovery.generation or self.capture_generation != generation:
                        return
                    rows = camera.copy_depth_history(after_timestamp=math.nextafter(stamp, 0.),
                                                     max_frames=1, nonblocking=True)
                    if rows and rows[-1][0] == stamp:
                        self.publish_snapshot(stamp, generation, rows[-1][1], camera)

                def person_depth(self, generation, stamp):
                    camera = self.camera
                    if camera is None or generation != self.recovery.generation or self.capture_generation != generation:
                        return "camera_changed"
                    pixels, timing, outcome = _registered_person_source(camera, stamp)
                    if pixels is None:
                        return outcome
                    if self.camera is not camera or self.capture_generation != generation:
                        return "camera_changed"
                    if timing.get("capture_generation") != generation:
                        return "metadata_mismatch"
                    note = hub.depth(stamp, generation, pixels, timing)
                    if note is not None:
                        event_tap.emit("attue_exposure_clock", **note)
                        return note["decision"]
                    return "source_not_admitted"

                def publish_snapshot(self, stamp, generation, image, camera=None):
                    if camera is None:
                        camera = self.camera
                    if camera is None or self.camera is not camera:
                        return
                    timing = camera.metadata_snapshot(stamp, nonblocking=True)
                    if self.camera is camera and self.capture_generation == generation:
                        note = hub.depth(stamp,generation,image,timing)
                        if note is not None:
                            event_tap.emit("attue_exposure_clock",**note)

                def close(self):
                    hub.set_registered_reader(None)
                    try:
                        if self.ir_sampler is not None:
                            self.ir_sampler.close()
                    finally:
                        super().close()

                def depth_after(self, timestamp):
                    generation = self.capture_generation
                    batch = super().depth_after(timestamp)
                    if self.capture_generation == generation:
                        if generation != self.recovery.generation:
                            return batch
                        for stamp, image in batch:
                            self.publish_snapshot(stamp,generation,image)
                    return batch

                def obstacle_reason(self):
                    event_tap.owner.report_operator()
                    return hub.infrared_interlock()

            class SensorRuntime(ContinuousRuntime):
                early_target_source = None

                def _wake_control_owner(self, source, reference=None):
                    super()._wake_control_owner(source, reference)
                    if source != "target" or not self._gesture_identity_confirmed or self._gesture_identity_lost:
                        return
                    target = self.target
                    generation = self.inputs.capture_generation
                    if generation is None or target.reason != "track_continuity" or not target.detected:
                        return
                    candidates = [dict(track_id=row.track_id, bbox=row.bbox, confidence=row.confidence,
                        ambiguous=row.ambiguous, previous_seen_at=row.previous_seen_at,
                        previous_bbox=row.previous_bbox) for row in self.candidates
                        if row.observed and row.capture_id == reference and row.captured_at == target.captured_at]
                    if hub.target(target, candidates, self.manager.correction_diagnostics,
                                  self.manager.reacquire_diagnostics, early_generation=generation):
                        # Mark the early geometry in the final diagnostic. The
                        # hub compares the final review against this exact CAP.
                        self.early_target_source = (reference, target.captured_at)

                def report_operator(self):
                    if self.stop_event.is_set():
                        hub.stop("sensor_stop_requested")
                        return
                    gate = self.gesture_gate
                    gesture = gate.reason if gate is not None else None
                    if gate is not None and (not self._gesture_identity_confirmed or self._gesture_identity_lost):
                        gesture = gesture or "gesture_identity_unconfirmed"
                    hub.operator(gesture)

                def _publish_gesture_operator_state(self):
                    super()._publish_gesture_operator_state()
                    if hasattr(self, "_gesture_identity_confirmed") and hasattr(self, "stop_event"):
                        self.report_operator()

                def request_stop(self, reason="requested"):
                    hub.stop(reason)
                    return super().request_stop(reason)

                def _start_camera_imu(self):
                    super()._start_camera_imu()
                    if self.camera_imu is None:
                        event_tap.emit("attue_imu_unavailable", source="visual_wheels")
                        return
                    old = self.camera_imu.raw_sample_sink
                    gen = self.inputs.capture_generation
                    def accept(kind, imu_gen, device_us, stamp, domain, received, raw):
                        current = self.inputs.capture_generation
                        recovery = self.inputs.recovery
                        if (recovery.use_imu and current == recovery.generation
                                and (recovery.first_seen is None or stamp > recovery.first_seen)):
                            hub.imu(current, kind, imu_gen, device_us, stamp, domain, received, raw)
                        # The existing VIO file belongs to the initial camera generation.
                        if old is not None and current == gen:
                            old(kind, imu_gen, device_us, stamp, domain, received, raw)
                    self.camera_imu.raw_sample_sink = accept

            lock = nullcontext() if self.session_lock_held else session_lock()
            with lock:
                inputs = Inputs(self.parser, execute=True, camera_event_sink=event_tap.emit)
                if not self._stop.is_set():
                    runtime = SensorRuntime(self.parser, event_tap, inputs=inputs, execute=False, motor=ShadowMotor(),
                                            record_video=False, record_dir=self.record_dir)
                    runtime.person_continuity = DelayedPersonContinuation(runtime.person_continuity,
                        lambda target, cap, stamp: hub.can_continue_confirmed_person(
                            target, cap, stamp, inputs.capture_generation), max_gap_s=_EDGE_CONTINUITY_S,
                        trial_window_s=MAP_OBSERVATION_HORIZON_S)
                    self.runtime = event_tap.owner = runtime
                    if self._stop.is_set():
                        runtime.request_stop("attue_close")
                    else:
                        runtime.run()
        except Exception as exc:
            self.error = exc
            hub.stop("sensor_failure: " + str(exc))
        finally:
            hub.stop("sensor_session_ended")
            self.done.set()

    def close(self, timeout=12.):
        self._stop.set()
        self.hub.stop("sensor_stop_requested")
        if self.runtime is not None:
            self.runtime.request_stop("attue_close")
        if self.thread is not None:
            self.thread.join(timeout)
            if self.thread.is_alive():
                raise RuntimeError("sensor owner still shutting down")

