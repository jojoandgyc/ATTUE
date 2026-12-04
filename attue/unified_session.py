"""Production wiring for the single map route, independent of the motor clock."""
import math
from dataclasses import asdict, replace
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

from .live_frontend import LiveFrontend
from .live_sensor import MAP_OBSERVATION_HORIZON_S
from .live_mapping import MappingWorker, ORIGIN, has_source_depth
from .live_record import SnapshotWriter
from .perception import RESOLUTION, camera_geometry
from .planner import Pose
from .start_area import StartArea
from .swept_geometry import MEASURED_BODY
from .unified_continuation import NEAR_DEPTH_MAX_AGE_S
from .unified_routes import RouteMap, UnifiedRoutePlanner
from .unified_world import UnifiedWorld


class UnifiedNavigation:
    def __init__(self, hub, mount, log, run_dir, *, wheel_model, start_clear_m=0.,
                 follow_distance=1.4, pointcloud=None, scene_archive=True,
                 visual_trace=False, contact_trace=False, moving_follow=False, clock=time.monotonic):
        self.hub, self.log, self.clock = hub, log, clock
        self.mount = mount
        self.world = UnifiedWorld(wheel_model, follow_distance=follow_distance,
                                  camera_xy=(mount["camera_x_m"], mount["camera_y_m"]),
                                  moving_follow=moving_follow)
        self.run_id = uuid4().hex
        self.routes = UnifiedRoutePlanner(on_route=self._published, clock=clock, trace=self._route_trace,
                                         wheel_world=self.world)
        self.start_area = StartArea(start_clear_m, MEASURED_BODY)
        self.moved = threading.Event()
        self.quit = threading.Event()
        self._pose_ready = threading.Event()
        self.error = self.thread = None
        self.motor_floor = self._coordinate_fault = self._applied_fault = -math.inf
        self._scope = self._last_submission = None
        self._world_submission_serial = 0
        self._waiting_person = None
        self._waiting_near = None
        self._waiting_near_lock = threading.Lock()
        self._depth_missing = False
        self._last_goal_event = None
        self._pose_missing = False
        self._gate_boundary = None
        self._last_route_at = -math.inf
        self._motion_route_published = False
        self.pointcloud = pointcloud
        self.recorder = SnapshotWriter(Path(run_dir)/"scenes") if scene_archive else None
        self.mapper = MappingWorker(mount, clock=clock, visual_only=True, bridge_pending=True,
                                    trace=log.emit if visual_trace else None)
        self.frontend = LiveFrontend(hub, mount, log, clock, raw_fanout=True, newest_person_first=True,
                                    classify_person_edges=True, collect_background=False,
                                    wheel_model=wheel_model, on_visual=self.mapper.submit,
                                    visual_trace=visual_trace, contact_trace=contact_trace,
                                    prepare_write_snapshot=contact_trace, on_prepared_grid=self._deliver_depth,
                                    on_near_grid=self._deliver_near_depth,
                                    wait_for_grid_slot=self.routes.wait_for_map_slot)
        self.mapper.set_on_ready(self._visual_ready)

    def _visual_ready(self):
        # A measured wheel pair can arrive before the next navigation tick.
        # Retain the mapper's published observation on its own thread.
        self.world.remember_gap_visual(self.mapper.latest())
        self.frontend.updated.set()

    def start(self):
        if self.recorder:
            self.recorder.start()
        if self.pointcloud:
            try:
                self.pointcloud.start()
            except (OSError, RuntimeError) as exc:
                self.log.emit("attue_pointcloud_unavailable", error=str(exc))
                self.pointcloud = None
        self.routes.start()
        self.mapper.start()
        self.frontend.start()
        self.thread = threading.Thread(target=self._run, name="attue-unified-map", daemon=True)
        self.thread.start()
        return self

    def motion_attempted(self):
        # This one-way episode latch never clears during a session. Avoid
        # re-acquiring its condition on every SPEED and rotating-wheel sample.
        if not self.moved.is_set():
            self.moved.set()

    def feedback(self, row):
        self.hub.wheel(row, accepted=True)
        observation = None
        if self._applied_fault == self._coordinate_fault:
            observation = self.world.update_wheels(
                ((row["timestamp"], row["left_rpm"], row["right_rpm"], True),), return_latest_pose=True)
        if row["left_rpm"] or row["right_rpm"]:
            self.motion_attempted()
        self._pose_ready.set()
        self.frontend.updated.set()
        return observation

    def invalidate_wheels(self, stamp):
        # Single motor-owner write. The token changes immediately even if map work is in flight.
        self._coordinate_fault = max(stamp, self._coordinate_fault)
        self.motor_floor = max(stamp, self.motor_floor)
        self.frontend.updated.set()

    def fence_verified_stop(self, route, cancelled_at, verified_at, zero_feedback, rpm_limit):
        """Retire pre-STOP commands while retaining a fully measured axle trajectory."""
        session, epoch, hazard = self.motion_scope(verified_at)
        retained = False
        if (hazard is None and (session, epoch) == (route.session_id, route.epoch)
                and self._applied_fault == self._coordinate_fault and len(zero_feedback) == 2):
            # Only the single RTU owner publishes this coast history, after
            # both final STOP samples have passed wire validation.
            coast = tuple(row for row in self.hub.execution_wheel_history() if row[0] > cancelled_at)
            zeros = tuple((row["timestamp"], row["left_rpm"], row["right_rpm"], True)
                          for row in zero_feedback)
            retained = self.world.integrate_guarded_stop(epoch, cancelled_at, verified_at,
                                                        coast + zeros, rpm_limit)
        if retained:
            self.motor_floor = max(verified_at, self.motor_floor)
            self.frontend.updated.set()
        else:
            self.invalidate_wheels(verified_at)
        return retained

    def _session(self, gate_floor, fault):
        return f"{self.run_id}/{float(gate_floor).hex()}/{float(fault).hex()}"

    def motion_scope(self, now):
        gen, gate_floor, hazard = self.hub.map_motion_gate(now)
        epoch = self.world.epoch
        if epoch is None or epoch[0] != gen:
            hazard = hazard or "camera_rebinding"
        return self._session(gate_floor, self.motor_floor), epoch, hazard

    def _published(self, route):
        self._last_route_at = self.clock()
        self._motion_route_published |= bool(route.segments)
        self.log.emit("attue_global_route", revision=route.revision, map_revision=route.map_revision,
                      restriction_revision=route.restriction_revision, epoch=route.epoch,
                      session=route.session_id, mode=route.mode, reason=route.reason,
                      cap=route.source_cap, source_exposure=route.source_stamp, issued_at=self._last_route_at,
                      pose_reference_at=route.pose_reference_at,
                      valid_until=route.valid_until, speed_limit_rpm=route.speed_limit_rpm,
                      start=(route.start.x,route.start.y,route.start.yaw),
                      segments=[(s.distance,s.angle) for s in route.segments])

    def _route_trace(self, event, *, phase, t, **fields):
        # Trace the first route and gaps in publication without putting a
        # per-frame diagnostic burden on a healthy run.
        if (event == "attue_near_contact" or not self._motion_route_published or t-self._last_route_at >= .8
                or phase in ("discarded", "ignored", "continuation", "continuation_waiting",
                             "local_evidence", "near_check_timing", "straight_cruise_review", "first_leg_published",
                             "moving_route_review", "same_capture_range_selected",
                             "direct_route_from_raw", "rolling_edge_renewed", "rolling_edge_waiting_wheels",
                             "same_capture_range_selected")
                or (phase == "global_remainder_review" and fields.get("published"))
                or event == "attue_route_map" and fields.get("age_ms", 0) >= 500):
            self.log.emit(event, phase=phase, t=t, **fields)

    @staticmethod
    def _has_source_depth(packet):
        valid = getattr(packet, "source_depth_valid", None)
        return (valid if valid is not None else
                has_source_depth(packet.prepared_layers[0], getattr(packet, "depth_mm", None)))

    def _usable_depth(self, packet):
        # A far wall can leave every local cell unknown. Only in that case
        # inspect raw ranges: an all-hole source cannot renew a route.
        missing = not self._has_source_depth(packet)
        if missing != self._depth_missing:
            self._depth_missing = missing
            self.log.emit("attue_depth_source",cap=packet.cap,exposure=packet.depth_exposure_s,
                          state="missing_ranges" if missing else "available")
        return not missing

    def _deliver_near_depth(self, packet):
        epoch = self.world.epoch
        stamp = packet.depth_exposure_s
        if epoch is None or epoch[0] != packet.camera_generation or stamp <= self.motor_floor:
            return
        pose = self.world.pose_at(stamp, epoch=epoch)
        if not self._has_source_depth(packet):
            return
        if pose is None:
            if 0. <= self.clock()-stamp < NEAR_DEPTH_MAX_AGE_S:
                with self._waiting_near_lock:
                    pending = self._waiting_near
                    if epoch == self.world.epoch and (pending is None or pending[0] != epoch
                                                       or pending[1].depth_exposure_s < stamp):
                        self._waiting_near = epoch, packet
                self.frontend.updated.set()
            return
        self._publish_near_depth(packet, epoch, pose)

    def _retry_near_depth(self, epoch):
        with self._waiting_near_lock:
            pending = self._waiting_near
        if pending is None:
            return
        scope, packet = pending
        stamp = packet.depth_exposure_s
        usable = (scope == epoch and stamp > self.motor_floor
                  and 0. <= self.clock()-stamp < NEAR_DEPTH_MAX_AGE_S)
        pose = self.world.pose_at(stamp, epoch=scope) if usable else None
        if usable and pose is None:
            return
        with self._waiting_near_lock:
            if self._waiting_near is not pending:
                return
            self._waiting_near = None
        if pose is not None:
            self._publish_near_depth(packet, scope, pose)

    def _publish_near_depth(self, packet, epoch, pose):
        grid, static, dynamic, _ = packet.prepared_layers
        stamp = packet.depth_exposure_s
        projection_cpu = next((cpu for phase, cpu, _ in getattr(packet, "grid_timings", ())
                               if phase == "projection"), None)
        self.routes.submit_near_map(RouteMap(grid, ORIGIN, RESOLUTION, pose, stamp, packet.cap,
                                            static=static, dynamic=dynamic, source_depth_valid=True,
                                            occupied_raster=getattr(packet, "occupied_raster", None),
                                            person_edges=getattr(packet, "person_edge_evidence", None),
                                            static_depth_samples=getattr(packet, "static_depth_samples", None),
                                            hub_ready_at=getattr(packet, "hub_ready_s", None),
                                            grid_started_at=getattr(packet, "grid_started_s", None),
                                            grid_finished_at=getattr(packet, "grid_finished_s", None),
                                            projection_cpu_ms=projection_cpu), epoch=epoch)

    def _deliver_depth(self, packet):
        """Called by the independent depth worker after an exposure has been rasterized."""
        if not self._usable_depth(packet):
            return
        deadline = time.monotonic()+.30
        epoch = raster = None
        while not self.quit.is_set():
            self._pose_ready.clear()
            current = self.world.epoch
            if packet.depth_exposure_s <= self.motor_floor or (epoch is not None and epoch != current):
                return
            if current is not None:
                if packet.camera_generation < current[0]:
                    return
                if packet.camera_generation == current[0]:
                    epoch = current
                    if raster is None:
                        raster = self._grid(packet,epoch)
                    if raster is not None:
                        self.routes.submit_map(raster, epoch=epoch)
                        return
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                self._route_trace("attue_route_map", phase="ignored", t=self.clock(),
                                  cap=packet.cap, epoch=epoch, exposure=packet.depth_exposure_s,
                                  reason="depth_pose_unavailable")
                return
            self._pose_ready.wait(min(remaining,.05))

    def _grid(self, packet, epoch):
        stamp = packet.depth_exposure_s
        pose = self.world.pose_at(stamp, epoch=epoch)
        if pose is None:
            return None
        grid, static, dynamic, _ = packet.prepared_layers
        occupied = getattr(packet, "occupied_raster", None)
        if occupied is not None and not occupied.matches(grid, static, dynamic):
            occupied = None
        obs = SimpleNamespace(camera_generation=epoch[0], epoch=epoch[1], grid=grid, static=static,
                              dynamic=dynamic, pose=pose, depth_exposure_s=stamp, origin=ORIGIN,
                              resolution=RESOLUTION, quality="unified_odometry")
        static, added = self.start_area.apply(obs, arm=not self.moved.is_set())
        if self.recorder:
            self.recorder.submit(packet,obs)
        if self.pointcloud:
            self.pointcloud.submit(packet, pose=pose, epoch=epoch, wheels=self.hub.execution_wheel_history())
        if added:
            # The marked start strip is operator evidence. Keep raw recorded observations intact.
            grid = grid.copy()
            grid[(grid < 0) & (static == 0)] = 0
            if occupied is not None:
                # The overlay changes unknown cells to free. Its positive mask is identical.
                grid.setflags(write=False)
                static.setflags(write=False)
                occupied = replace(occupied, layers=(grid, static, dynamic))
        # _deliver_depth verifies the capture before the operator's start strip is applied.
        depth_view = None
        if getattr(packet, "binding", None) is not None:
            depth = packet.depth_mm
            depth_view = (depth, camera_geometry(packet.binding, depth.shape), self.mount)
        return RouteMap(grid, ORIGIN, RESOLUTION, pose, stamp, packet.cap, static=static,
                        dynamic=dynamic, source_depth_valid=True, occupied_raster=occupied,
                        person_edges=getattr(packet, "person_edge_evidence", None), edge_depth=depth_view,
                        static_depth_samples=getattr(packet, "static_depth_samples", None),
                        measured_cells=packet.prepared_layers[0] if added else None)

    def step(self):
        batch = self.frontend.poll()
        now = self.clock()
        generation, gate_floor, hazard = self.hub.map_motion_gate(now)
        if generation is None:
            return
        self.world.set_generation(generation)
        fault = self.motor_floor
        coordinate_fault = self._coordinate_fault
        if coordinate_fault > self._applied_fault:
            self.world.invalidate_motion(coordinate_fault)
            self._applied_fault = coordinate_fault
        if (gate_floor, fault) != self._gate_boundary:
            self.world.clear_target()
            self._waiting_person = None
            self._gate_boundary = (gate_floor, fault)
        owner, loss, sensor_tf, bearing = self.hub.map_navigation_inputs(self.world.metric_owner)
        self.world.update_imu(batch.imu, sensor_tf)
        visual = self.mapper.latest()
        # An already delivered independent visual observation can bracket a
        # delayed wheel sample, even before its own pose can be interpolated.
        if visual is not None and batch.wheels:
            self.world.remember_gap_visual(visual)
        self.world.update_wheels(batch.wheels)
        self.world.update_visual(visual)
        loss = self.world.compensate_trial_bearing(loss, self.mount)
        for decision in self.world.drain_wheel_gap_decisions():
            self.log.emit("attue_wheel_gap", **asdict(decision),
                          interval_ms=round((decision.end_s-decision.start_s)*1000., 3))
        self._pose_ready.set()
        floor = max(gate_floor, fault)
        people = batch.people
        if self._waiting_person is not None:
            people = (self._waiting_person, *people)
            self._waiting_person = None
        for person in sorted(people, key=lambda p: p.exposure_s):
            if (hazard or person.camera_generation != generation or person.exposure_s <= floor or
                    person.identity is None or person.xy is None or
                    person.identity not in (owner, loss.identity if loss else None)):
                continue
            rgb_at = person.rgb_exposure_s
            if rgb_at is None:
                rgb_at = self.hub.metric_capture_anchor(person.cap, person.exposure_s, rgb_exposure=True)
            source_at = min(person.exposure_s, rgb_at) if rgb_at is not None else person.exposure_s
            consumed_at = self.clock()
            if consumed_at >= source_at + MAP_OBSERVATION_HORIZON_S:
                self.log.emit("attue_world_metric_expired", cap=person.cap,
                              camera_generation=generation, source_at=source_at, t=consumed_at)
                continue
            if self.world.observe(person, seen_at=rgb_at):
                self._waiting_person = None
            elif person.exposure_s <= consumed_at and self.world.pose_at(person.exposure_s) is None:
                # A metric can beat the wheel sample bracketing its exposure.
                # Retry only the newest such metric, still under its original time.
                self._waiting_person = person
        if bearing is not None and bearing.exposure_s <= floor:
            bearing = None
        if not hazard and bearing is not None:
            self.world.note_sighting(bearing)
        epoch = self.world.epoch
        session = self._session(gate_floor, fault)
        now = self.clock()
        pose = self.world.pose_at(now, epoch=epoch)
        goal = None if hazard or pose is None else self.world.goal(now, owner=owner, loss=loss,
                                                                   bearing=bearing)
        if self.world.epoch != epoch or fault != self.motor_floor:
            return
        if pose is None and not self._pose_missing:
            self.log.emit("attue_world_pose_unavailable", t=now, session=session, epoch=epoch,
                          detector_owner=owner, evidence_cap=loss.loss_cap if loss else None)
        self._pose_missing = pose is None
        if pose is not None:
            # A late review can change the steering source on the same exposure.
            # Deliver that correction even if neither the axle nor the CAP changed.
            steering = None
            if goal is not None and goal.mode in ('search', 'align', 'explore'):
                steering = (bearing if goal.mode == 'align' and goal.evidence_kind != 'size_only_bearing'
                            else getattr(loss, 'search_bearing', None))
            steering_cap = steering.cap if steering is not None else None
            key = None if goal is None else (goal.identity, goal.mode, goal.cap, goal.evidence_at,
                                             goal.direction, goal.evidence_kind, steering_cap, goal.course_velocity)
            scope = (session, epoch)
            old = self._last_submission
            pose_changed = (old is None or math.dist(old[2][:2],pose[:2]) >= .035
                            or abs(math.remainder(pose[2]-old[2][2],math.tau)) >= .04)
            if pose_changed or (scope,key) != old[:2]:
                prior = old[3] if old is not None and old[0] == scope else None
                paired_rgb_at = None
                if (goal is not None and prior is not None and goal.mode == 'follow'
                        and goal.cap == prior.cap and goal.identity == prior.identity):
                    # Keep the true depth stamp and prove its matching RGB capture at ingress.
                    paired_rgb_at = self.hub.metric_capture_anchor(goal.cap, goal.evidence_at, rgb_exposure=True)
                self._world_submission_serial += 1
                self.routes.submit(goal, None, session_id=session, epoch=epoch, pose=Pose(*pose),
                                   world_serial=self._world_submission_serial, paired_rgb_at=paired_rgb_at)
                self._last_submission = (scope,key,pose,goal)
            if key != self._last_goal_event or scope != self._scope:
                source = (goal.evidence_kind if goal is not None else loss.evidence_kind if loss is not None
                          else 'visible_bearing' if bearing is not None else 'no_visual_direction')
                reason = hazard
                if goal is None and reason is None:
                    reason = self.world.missing_goal_reason(now, owner, loss, bearing)
                self.log.emit("attue_world_target", session=session, epoch=epoch, t=now, pose=pose,
                              cap=goal.cap if goal else None, owner=goal.identity if goal else None,
                              mode=goal.mode if goal else None, last_seen=goal.seen_at if goal else None,
                              target_xy=goal.target_xy if goal else None, station_xy=goal.station_xy if goal else None,
                              measured_station_xy=goal.measured_station_xy if goal else None,
                              course_velocity=goal.course_velocity if goal else None,
                              captured_range_m=goal.captured_range_m if goal else None,
                              follow_distance_m=self.world.follow_distance,
                              evidence_at=goal.evidence_at if goal else None,
                              evidence_kind=source, heading=goal.heading if goal else None,
                              direction=goal.direction if goal else None, steering_cap=steering_cap,
                              steering_motion_compensated=bool(steering_cap and loss and loss.turn_observations
                                  and loss.search_bearing is loss.turn_observations.bearing),
                              valid_until=goal.valid_until if goal else None,
                              detector_owner=owner, metric_owner=self.world.metric_owner, reason=reason)
                self._last_goal_event, self._scope = key, scope
        # The live depth worker delivers directly. Replays can supply prepared
        # packets in their batch using exactly the same metric-map entry.
        self._retry_near_depth(epoch)
        for packet in batch.frames:
            self._deliver_depth(packet)

    def _run(self):
        try:
            while not self.quit.is_set():
                self.step()
                if self.routes.error:
                    raise RuntimeError("global route worker failed") from self.routes.error
                self.frontend.updated.wait(.05)
        except Exception as exc:
            self.error = exc
            self.log.emit("attue_navigation_failure",error=repr(exc))

    def close(self):
        self.quit.set()
        self._pose_ready.set()
        self.frontend.updated.set()
        if self.thread:
            self.thread.join(3.)
        # Release any depth-producer backpressure before joining that worker.
        self.routes.close()
        self.frontend.close()
        self.mapper.close()
        if self.pointcloud:
            self.pointcloud.close()
        if self.recorder:
            self.recorder.close()
            self.log.emit("attue_scene_archive", saved=self.recorder.saved, dropped=self.recorder.dropped,
                          error=self.recorder.error)
