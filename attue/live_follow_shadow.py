"""Bounded live observer for the body-frame preview. Never sends a wire intent."""
from dataclasses import asdict, replace
import math
import threading
import time

from .follow_shadow import preview_follow


class LiveFollowShadow:
    """Coalesce wakeups and read only the newest prepared observations.

    No work is queued per frame and there is no write interface, motor, Route,
    or executor dependency. Older measurements cannot replace an expired or
    invalid newest verdict. Diagnostic failure cannot authorize or stop motion.
    """
    def __init__(self, hub, read_inputs, model, log, *, camera_xy,
                 follow_distance, deceleration_rpm_s, clock=time.monotonic, period_s=.10):
        if not all(math.isfinite(v) and v>0 for v in (period_s,follow_distance,deceleration_rpm_s)):
            raise ValueError("invalid follow shadow budget")
        self.hub,self.read_inputs,self.model,self.log=hub,read_inputs,model,log
        self.clock,self.period=clock,period_s
        self.parameters=dict(camera_xy=camera_xy,follow_distance=follow_distance,
                             deceleration_rpm_s=deceleration_rpm_s)
        self.updated=threading.Event()
        self.closed=threading.Event()
        self.thread=None
        self._last_key=None

    def sample(self):
        ready,people,wheels,floor,state=self.read_inputs()
        authority,hazard=self.hub.follow_shadow_permission(None)
        gen,owner=authority
        person=max((p for p in people if (p.camera_generation,p.identity)==authority and owner is not None),
                   key=lambda p:(p.exposure_s,p.cap,p.published_s),default=None)
        current,check=self.hub.follow_shadow_permission(person)
        if current!=authority:
            hazard="owner_or_camera_changed"
        else:
            hazard=check or hazard
        if state:
            hazard=hazard or state
        packet=ready.packet if ready is not None else None
        if ((person is not None and person.exposure_s<floor) or
                (packet is not None and packet.depth_exposure_s<floor)):
            hazard=hazard or "source_before_feedback_boundary"
        now=self.clock()
        usable_wheels=tuple(row for row in wheels if row[0]>=floor)
        result=preview_follow(ready,person,usable_wheels,self.model,
            now,authority=current,interlock=hazard or False,**self.parameters)
        finished=self.clock()
        if result.status=="preview_only":
            # A permission transition during the sweep is not a successful
            # sample. Neither old inputs nor fresh timestamps replace it.
            checked,blocked=self.hub.follow_shadow_permission(person)
            finished=self.clock()
            if checked!=current:
                blocked="owner_or_camera_changed"
            elif not blocked and (finished-packet.depth_exposure_s>=.25
                    or finished-person.exposure_s>=.35 or finished-usable_wheels[-1][0]>.15):
                blocked="expired_during_preview"
            if blocked:
                result=replace(result,status=blocked,preview_rpm=(0,0))
        # Report the decision-time snapshot rather than claiming it could still
        # be driven later. A failed/current permission check is fail-closed.
        key=(gen,owner,result.status,result.depth_cap,result.target_cap,result.preview_rpm,
             person.published_s if person else None)
        if key!=self._last_key:
            self._last_key=key
            self.log.emit("attue_follow_shadow",**asdict(result),decision_at=now,
                completed_at=finished,elapsed_ms=(finished-now)*1000.,owner=owner,camera_generation=gen,
                target_status=person.status if person else None,
                target_exposure=person.exposure_s if person else None,
                target_published=person.published_s if person else None,
                depth_exposure=packet.depth_exposure_s if packet is not None else None,
                feedback_at=usable_wheels[-1][0] if usable_wheels else None,actuation=False)
        return result

    def _run(self):
        due=self.clock()
        try:
            while not self.closed.is_set():
                self.updated.wait(self.period)
                if self.closed.is_set():
                    return
                if self.closed.wait(max(0.,due-self.clock())):
                    return
                self.updated.clear()
                self.sample()
                due=self.clock()+self.period
        except Exception as exc:
            self.log.emit("attue_follow_shadow_error",error=f"{type(exc).__name__}: {exc}",actuation=False)

    def start(self):
        if self.thread is not None:
            raise RuntimeError("follow shadow already started")
        self.thread=threading.Thread(target=self._run,name="attue-follow-shadow",daemon=True)
        self.thread.start()

    def notify(self):
        self.updated.set()

    def close(self, timeout=1.):
        self.closed.set()
        self.updated.set()
        if self.thread is not None:
            self.thread.join(timeout)
        return self.thread is None or not self.thread.is_alive()