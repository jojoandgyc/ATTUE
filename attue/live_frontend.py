"""Independent consumers for registered depth and bound-person range from the single sensor owner."""
from collections import OrderedDict, deque
from dataclasses import dataclass, replace
import math
import threading
import time

from .evidence_map import OccupiedRaster
from .live_mapping import (_validate_clock, ExposureClockError, has_source_depth, prepare_current,
                           prepare_current_with_edges, prepare_history_candidates)
from .live_sensor import SensorBatch
from .latest_raw import PreparedGrid
from .evidence_retention import ContactRetention


@dataclass(frozen=True)
class FrontendStatistics:
    prepared: int = 0
    overwritten: int = 0
    camera_generation: object = None
    cap: object = None
    timings: tuple = ()
    raw_received: int = 0
    raw_grid_overwritten: int = 0
    raw_visual_overwritten: int = 0
    stale_grid_results: int = 0
    visual_dispatched: int = 0
    visual_rejected: int = 0
    late_visual_pending: int = 0
    late_visual_dispatched: int = 0
    late_visual_expired: int = 0
    late_visual_overwritten: int = 0
    late_visual_skipped: int = 0


class LiveFrontend:
    def __init__(self, hub, mount, log, clock=time.monotonic, *, on_ready=None, wheel_model=None,
                 raw_fanout=False, on_visual=None, visual_trace=False, contact_trace=False,
                 prepare_write_snapshot=True, on_prepared_grid=None, wait_for_grid_slot=None,
                 on_near_grid=None, newest_person_first=False, classify_person_edges=False,
                 collect_background=True):
        if on_visual is not None and not callable(on_visual):
            raise TypeError("visual mailbox publisher must be callable or None")
        if on_near_grid is not None and (not callable(on_near_grid) or not raw_fanout):
            raise ValueError("near-grid publisher requires raw depth fanout")
        self.hub, self.mount, self.log, self.clock = hub, mount, log, clock
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.updated = threading.Event()
        self.frames = deque(maxlen=12)
        self.people = OrderedDict()
        self.current_frame = None
        self.current_control = None
        self.ready_people = OrderedDict()
        self.newest_person_first = newest_person_first
        self.classify_person_edges = classify_person_edges
        self.collect_background = collect_background
        self.on_ready = on_ready
        self.wheel_model = wheel_model
        self.prepare_write_snapshot = prepare_write_snapshot
        self.on_prepared_grid = on_prepared_grid
        self.wait_for_grid_slot = wait_for_grid_slot
        self.on_near_grid = on_near_grid
        self._split_grid_delivery = on_near_grid is not None and on_prepared_grid is not None
        self.contacts = ContactRetention() if prepare_write_snapshot else None
        self.contact_trace=None
        if contact_trace:
            from .contact_trace import ContactTrace
            self.contact_trace=ContactTrace(log,mount)
        self._contact_diagnostic_key=None
        self.error = None
        self.threads = []
        self._statistics=FrontendStatistics()
        self.raw_fanout=bool(raw_fanout)
        self.on_visual=on_visual
        self.direct_visual=self.raw_fanout and on_visual is not None
        self.visual_trace=visual_trace
        self._visual_publish_lock=threading.Lock()
        self._visual_ready=getattr(hub,"visual_ready",None) or threading.Event()
        self._can_enrich_visual=callable(getattr(type(hub),"visual_for",None))
        self._visual_wait=OrderedDict()
        self._visual_head=None
        self._grid_ready=threading.Event()
        self._prepared_ready=threading.Event()
        self._pending_grid=self._pending_visual=None
        self._pending_prepared=None
        self._raw_generation=None

    def _trace_visual(self, packet, phase, **details):
        if self.visual_trace:
            self.log.emit("attue_visual_source",cap=packet.cap,camera_generation=packet.camera_generation,
                depth_exposure=packet.depth_exposure_s,phase=phase,at=self.clock(),hub_ready=packet.hub_ready_s,
                capture_source=packet.capture_source_s,mask_received=packet.visual_mask_received_s,**details)

    def _ingest(self):
        """The only take_frame owner in split mode; no raster or VIO work."""
        packet=self.hub.take_frame()
        if packet is None:
            return
        try:
            _validate_clock(packet)
        except ExposureClockError as exc:
            self.log.emit("attue_exposure_clock",decision="discarded_at_mapping",capture_id=packet.cap,
                          camera_generation=packet.camera_generation,error=str(exc))
            return
        superseded=[]
        with self.lock:
            if (self.closed.is_set() or self._raw_generation is not None
                    and packet.camera_generation<self._raw_generation):
                return
            if self._raw_generation!=packet.camera_generation:
                if self.visual_trace:
                    superseded.extend(item for item,_ in self._visual_wait.values())
                    if self._pending_visual is not None:
                        superseded.append(self._pending_visual)
                self._pending_grid=self._pending_visual=None
                self._pending_prepared=None
                self.frames.clear()
                self.current_frame=self.current_control=None
                self._raw_generation=packet.camera_generation
                self._visual_wait.clear()
                self._visual_head=None
            prior=self._statistics
            visual=packet.person_boxes is not None
            self._statistics=replace(prior,raw_received=prior.raw_received+1,
                raw_grid_overwritten=prior.raw_grid_overwritten+int(self._pending_grid is not None),
                raw_visual_overwritten=prior.raw_visual_overwritten+int(
                    visual and self._pending_visual is not None),
                late_visual_pending=len(self._visual_wait))
            self._pending_grid=packet
            if visual:
                if self.visual_trace and self._pending_visual is not None:
                    superseded.append(self._pending_visual)
                self._pending_visual=packet
            self._grid_ready.set()
            self.updated.set()
            if self.direct_visual and visual:
                self._visual_ready.set()
        self._trace_visual(packet,"mask_at_ingest" if visual else "no_mask_at_ingest",
                           mask_deadline=packet.visual_deadline_s)
        for old in superseded:
            self._trace_visual(old,"frontend_overwritten",replacing_cap=packet.cap,
                               replacing_generation=packet.camera_generation)
        if self.direct_visual and not visual and self._can_enrich_visual:
            self._wait_for_visual(packet)

    def _wait_for_visual(self, packet):
        """Retain original depth while awaiting its causal detector mask."""
        ready=packet.hub_ready_s
        if not isinstance(ready,(int,float)) or not math.isfinite(ready):
            self._trace_visual(packet,"invalid_registration_ready_clock")
            return
        now=self.clock()
        key=(packet.camera_generation,packet.cap)
        discarded=None
        with self.lock:
            prior=self._statistics
            rejected=(self.closed.is_set() or packet.camera_generation!=self._raw_generation
                    or not ready<=now<=ready+.100
                    or self._visual_head is not None and key<=self._visual_head)
            if rejected:
                self._statistics=replace(prior,late_visual_expired=prior.late_visual_expired+1)
            else:
                self._visual_wait[key]=(packet,ready+.100)
                if len(self._visual_wait)>4:
                    _,(discarded,_)=self._visual_wait.popitem(last=False)
                self._statistics=replace(prior,late_visual_pending=len(self._visual_wait),
                     late_visual_overwritten=prior.late_visual_overwritten+int(discarded is not None))
                # The detector may have notified between take_frame and this append.
                self._visual_ready.set()
        self._trace_visual(packet,"mask_wait_rejected" if rejected else "waiting_for_mask",mask_deadline=ready+.100)
        if discarded is not None:
            self._trace_visual(discarded,"mask_wait_overwritten",replacing_cap=packet.cap)

    def _deliver_visual(self, packet, *, deadline=None):
        # The dispatcher is the only production caller. Do not hold hub or
        # frontend locks while calling the mapper mailbox.
        key=(packet.camera_generation,packet.cap)
        superseded=[]
        with self._visual_publish_lock:
            with self.lock:
                skip=(self.closed.is_set() or packet.camera_generation!=self._raw_generation
                        or self._visual_head is not None and key<=self._visual_head
                        or deadline is not None and self.clock()>deadline)
                if skip:
                    prior=self._statistics
                    self._statistics=replace(prior,late_visual_skipped=prior.late_visual_skipped+1)
            if not skip:
                accepted=self.on_visual(replace(packet,visual_deadline_s=deadline)
                    if deadline is not None else packet) is not False
                with self.lock:
                    if accepted and not self.closed.is_set() and packet.camera_generation==self._raw_generation:
                        self._visual_head=key
                        for old in tuple(self._visual_wait):
                            if old<=key:
                                removed,_=self._visual_wait.pop(old)
                                if self.visual_trace and old<key:
                                    superseded.append(removed)
                    prior=self._statistics
                    self._statistics=replace(prior,
                        visual_dispatched=prior.visual_dispatched+int(accepted),
                        visual_rejected=prior.visual_rejected+int(not accepted),
                        late_visual_dispatched=prior.late_visual_dispatched+int(accepted and deadline is not None),
                        late_visual_pending=len(self._visual_wait))
        self._trace_visual(packet,"dispatch_skipped" if skip else "dispatched" if accepted else "mapper_rejected",
                           mask_deadline=deadline)
        for old in superseded:
            self._trace_visual(old,"mask_wait_superseded",replacing_cap=packet.cap)
        return not skip and accepted

    def _retry_visual(self):
        with self.lock:
            self._visual_ready.clear()
            packet,self._pending_visual=self._pending_visual,None
            waiting=tuple(self._visual_wait.items())
        if packet is not None:
            self._deliver_visual(packet,deadline=getattr(packet,"visual_deadline_s",None))
        for key,(packet,deadline) in waiting:
            with self.lock:
                prior=self._statistics
                expired=self.clock()>deadline
                skipped=(self.closed.is_set() or packet.camera_generation!=self._raw_generation
                         or self._visual_head is not None and key<=self._visual_head)
                if expired or skipped:
                    self._visual_wait.pop(key,None)
                    self._statistics=replace(prior,late_visual_pending=len(self._visual_wait),
                        late_visual_expired=prior.late_visual_expired+int(expired),
                        late_visual_skipped=prior.late_visual_skipped+int(skipped))
            if expired or skipped:
                self._trace_visual(packet,"mask_wait_expired" if expired else "mask_wait_superseded",
                                   mask_deadline=deadline)
                continue
            enriched=self.hub.visual_for(packet)
            if enriched is not None:
                self._trace_visual(enriched,"mask_arrived_while_waiting",mask_deadline=deadline)
                self._deliver_visual(enriched,deadline=deadline)
                with self.lock:
                    self._visual_wait.pop(key,None)
                    self._statistics=replace(self._statistics,late_visual_pending=len(self._visual_wait))

    def take_visual(self):
        """Take one raw latest slot; it never claims to contain a prepared map."""
        with self.lock:
            if self.error is not None:
                raise RuntimeError("perception frontend failed") from self.error
            packet,self._pending_visual=self._pending_visual,None
            return packet

    def _consume(self, ready, work, timeout=None):
        try:
            while not self.closed.is_set():
                ready.wait(timeout)
                if not self.closed.is_set():
                    work()
        except Exception as exc:
            with self.lock:
                self.error = exc
                self.updated.set()
            self.hub.stop("perception_frontend_failed")

    def _grid(self):
        if self.raw_fanout:
            # Keep refreshing the raw slot while downstream is backed up.
            # With split delivery the local raster feeds its own mailbox immediately.
            if (not self._split_grid_delivery and self.wait_for_grid_slot is not None
                    and not self.wait_for_grid_slot()):
                return
            with self.lock:
                self._grid_ready.clear()
                packet,self._pending_grid=self._pending_grid,None
        else:
            packet = self.hub.take_frame()
        if packet is None:
            return
        try:
            _validate_clock(packet)
        except ExposureClockError as exc:
            self.log.emit("attue_exposure_clock",decision="discarded_at_mapping",capture_id=packet.cap,
                          camera_generation=packet.camera_generation,error=str(exc))
            return
        started = self.clock()
        total_wall,total_cpu=time.perf_counter(),time.thread_time()
        timings=[]
        def phase(name,work):
            wall,cpu=time.perf_counter(),time.thread_time()
            value=work()
            timings.append((name,(time.thread_time()-cpu)*1000,
                                  (time.perf_counter()-wall)*1000))
            return value
        static_samples = []
        if self.classify_person_edges:
            layers, edges = phase("projection", lambda: prepare_current_with_edges(
                packet, self.mount, collect_background=self.collect_background, on_static_samples=static_samples.append))
        else:
            layers = phase("projection", lambda: prepare_current(packet, self.mount))
            edges = None
        valid = has_source_depth(layers[0], packet.depth_mm) if self.on_near_grid is not None else None
        occupied = (OccupiedRaster.from_layers(*layers[:3]) if valid and self._split_grid_delivery
                    and all(not layer.flags.writeable for layer in layers[:3]) else None)
        packet = replace(packet, prepared_layers=layers, person_edge_evidence=edges,
                         static_depth_samples=static_samples[0] if static_samples else None,
                         source_depth_valid=valid, occupied_raster=occupied, grid_started_s=started)
        control = None
        if self.prepare_write_snapshot:
            if self.mount.get('map_near_filter') is True:
                isolated=phase('map_near_filter',lambda:prepare_history_candidates(packet,self.mount))
                if isolated is not None:
                    packet=replace(packet,history_isolated=isolated)
            history = (self.hub.execution_wheel_history()
                       if hasattr(self.hub,"execution_wheel_history") else ())
            def retained():
                occupied,unresolved=self.contacts.update(packet,history,self.wheel_model)
                return occupied,unresolved,self.contacts.provenance(packet,occupied,trace=self.contact_trace is not None)
            occupied,unresolved,provenance=phase("contact_retention",retained)
            contact_detail=self.contacts.alignment_diagnostic()
            state,event_at,cut_at,reference_at,pending=contact_detail
            packet = replace(packet,grid_finished_s=self.clock(),grid_timings=tuple(timings))
            control = phase("control_summary",lambda:PreparedGrid(packet,occupied=occupied,
                unresolved_contact=unresolved,unresolved_contact_at=event_at,
                contact_reference_at=self.contacts.quarantine_reference(),
                contact_waiting=unresolved and state!="pre_reference_contact_quarantined",
                retained_sources=provenance,retention_reference_at=reference_at if not pending else None))
            packet = replace(packet,control_evidence=control)
        else:
            packet = replace(packet, grid_finished_s=self.clock(), grid_timings=tuple(timings))
        timings.append(("total",(time.thread_time()-total_cpu)*1000,
                                  (time.perf_counter()-total_wall)*1000))
        with self.lock:
            prior=self._statistics
            if self.raw_fanout and packet.camera_generation!=self._raw_generation:
                self._statistics=replace(prior,stale_grid_results=prior.stale_grid_results+1)
                return
            self._statistics=replace(prior,prepared=prior.prepared+1,
                overwritten=prior.overwritten+int(len(self.frames)==self.frames.maxlen),
                camera_generation=packet.camera_generation,cap=packet.cap,timings=tuple(timings))
            if self.on_prepared_grid is None:
                self.frames.append(packet)
            self.current_frame = packet
            self.current_control = control
            self.updated.set()
        if self.on_near_grid is not None:
            self.on_near_grid(packet)
        if self._split_grid_delivery:
            with self.lock:
                if not self.closed.is_set() and packet.camera_generation==self._raw_generation:
                    self._pending_prepared=packet
                    self._prepared_ready.set()
        elif self.on_prepared_grid is not None:
            self.on_prepared_grid(packet)
        if not self.prepare_write_snapshot:
            return
        diagnostic_key=(packet.camera_generation,state,event_at,cut_at)
        # Only transitions are recorded. The contact state still uses exactly
        # the same safety checks and remains independent of the shadow flag.
        if diagnostic_key!=self._contact_diagnostic_key:
            self._contact_diagnostic_key=diagnostic_key
            self.log.emit("attue_contact_alignment",cap=packet.cap,camera_generation=packet.camera_generation,
                depth_exposure=packet.depth_exposure_s,state=state,unresolved_contact=unresolved,
                event_at=event_at,alignment_cut_at=cut_at,reference_at=reference_at,pending_count=pending)
        if self.on_ready is not None:
            self.on_ready()
        trace_pose=None
        if packet.history_isolated is not None:
            trace_pose=self.contacts.trace_pose(packet.depth_exposure_s)
            self.log.emit('attue_map_near_filter',cap=packet.cap,camera_generation=packet.camera_generation,
                depth_exposure=packet.depth_exposure_s,reference_at=trace_pose['reference_at'],
                isolated_cells=int(packet.history_isolated.sum()),
                history_result=trace_pose['isolated_history_result'])
        if self.contact_trace is not None:
            self.contact_trace.submit(packet,trace_pose or self.contacts.trace_pose(packet.depth_exposure_s))

    def _deliver_prepared(self):
        # While full history catches up, completed local rasters keep replacing
        # this one slot. Once selected, a frame stays with the full map owner.
        if self.wait_for_grid_slot is not None and not self.wait_for_grid_slot():
            self._prepared_ready.clear()
            return
        with self.lock:
            self._prepared_ready.clear()
            packet,self._pending_prepared=self._pending_prepared,None
        if packet is not None and not self.closed.is_set():
            self.on_prepared_grid(packet)

    def _people(self):
        people = self.hub.take_people(newest_one=True) if self.newest_person_first else self.hub.take_people()
        with self.lock:
            for person in people:
                self.people[(person.camera_generation,person.cap)] = person
                self.ready_people[(person.camera_generation,person.cap)] = person
            for cache in (self.people, self.ready_people):
                while len(cache)>24:
                    if self.newest_person_first:
                        # A late computation for an old CAP must not evict the newest result.
                        del cache[min(cache)]
                    else:
                        cache.popitem(last=False)
            if people:
                self.updated.set()
        if people:
            latest=max(people,key=lambda p:(p.camera_generation,p.exposure_s,p.cap))
            delivered = self.clock()
            self.log.emit("attue_metric_ready",cap=latest.cap,camera_generation=latest.camera_generation,
                owner=latest.identity,status=latest.status,has_xy=latest.xy is not None,
                target_exposure=latest.exposure_s,metric_published=latest.published_s,
                detector_received=latest.detector_received_s,range_received=latest.range_received_s,
                batch_size=len(people),pending_count=latest.pending_count,
                depth_received=latest.depth_received_s,depth_lookup=latest.depth_lookup,metric_started=latest.metric_started_s,
                metric_finished=latest.metric_finished_s,metric_cpu_ms=latest.metric_cpu_ms,
                frontend_delivered=delivered)
        if people and self.on_ready is not None:
            self.on_ready()

    def start(self):
        if self.contact_trace is not None:
            self.contact_trace.start()
        workers=(("attue-depth-grid",self._grid_ready if self.raw_fanout else self.hub.frame_ready,self._grid),
                 ("attue-person-range",self.hub.people_ready,self._people))
        if self.raw_fanout:
            workers=(("attue-rgbd-ingest",self.hub.frame_ready,self._ingest),)+workers
        if self._split_grid_delivery:
            workers+=(("attue-full-map-input",self._prepared_ready,self._deliver_prepared),)
        for name,ready,work in workers:
            thread = threading.Thread(target=self._consume,args=(ready,work),name=name,daemon=True)
            self.threads.append(thread)
            thread.start()
        if self.direct_visual:
            thread=threading.Thread(target=self._consume,
                args=(self._visual_ready,self._retry_visual,.010 if self._can_enrich_visual else None),
                name="attue-visual-publisher",daemon=True)
            self.threads.append(thread);thread.start()

    def poll(self):
        with self.lock:
            if self.error is not None:
                raise RuntimeError("perception frontend failed") from self.error
            self.updated.clear()
            frames,people = tuple(self.frames),tuple(self.people.values())
            self.frames.clear()
            self.people.clear()
        return SensorBatch(frames,people,*self.hub.take_motion())

    def take_people(self):
        """Take only ready metric observations, preserving newly arrived depth frames."""
        with self.lock:
            if self.error is not None:
                raise RuntimeError("perception frontend failed") from self.error
            people = tuple(self.people.values())
            self.people.clear()
            return people

    def peek_ready(self):
        """Ready sensor observations remain available to the sole motor owner."""
        with self.lock:
            if self.error is not None:
                raise RuntimeError("perception frontend failed") from self.error
            return self.current_frame, tuple(self.ready_people.values())

    def peek_control(self):
        """Precomputed collision evidence, available without scanning image arrays."""
        with self.lock:
            if self.error is not None:
                raise RuntimeError("perception frontend failed") from self.error
            return self.current_control, tuple(self.ready_people.values())

    def statistics(self):
        """Immutable counters/timing snapshot, independent of pending packets."""
        with self.lock:
            return self._statistics

    def close(self):
        self.closed.set()
        with self.lock:
            self._pending_visual=None
            self._pending_prepared=None
            self._visual_wait.clear()
            self._statistics=replace(self._statistics,late_visual_pending=0)
        self.updated.set()
        self.hub.frame_ready.set()
        self.hub.people_ready.set()
        self._grid_ready.set()
        self._prepared_ready.set()
        self._visual_ready.set()
        for thread in self.threads:
            thread.join()
        if self.contact_trace is not None:
            self.contact_trace.close()
