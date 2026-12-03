"""Prepare continuation routes independently of the motor owner.

Jobs retain immutable source snapshots and original exposure times. A newer
pending job replaces an older pending job. An in-flight job may still publish
within its unchanged authority revision, so a busy producer can finish useful
work while the next observation waits. The consumer validates source freshness
and current authority before using a result.
"""
from dataclasses import dataclass
import threading
import time

from .route_handoff import refresh_route


@dataclass(frozen=True)
class ContinuationJob:
    key: object
    revision: int
    oldroute: object
    packet: object
    person: object
    wheels: tuple
    model: object
    motion_since: object
    follow_distance: float = 1.4
    camera_xy: tuple = (1., 0.)

    def __post_init__(self):
        object.__setattr__(self, "wheels", tuple(tuple(row) for row in self.wheels))
        object.__setattr__(self, "camera_xy", tuple(self.camera_xy))


@dataclass(frozen=True)
class ContinuationResult:
    key: object
    revision: int
    route: object
    started_at: float
    completed_at: float
    error: object = None


def continuation_key(revision, oldroute, packet, person, wheels):
    """An exposure uses only the nearest received bounds it needs."""
    target_stamp = person.exposure_s if person is not None else oldroute.plan.target_stamp
    support_until = max(packet.depth_exposure_s, target_stamp)
    before = after = None
    for row in reversed(wheels):
        if row[0] <= support_until:
            before = tuple(row)
            if row[0] == support_until:
                after = None
            break
        after = tuple(row)
    feedback = before, after
    target = ((person.cap, person.exposure_s, person.published_s, person.identity, person.xy,
               getattr(person,"authority_s",None))
              if person is not None else None)
    return (revision, id(oldroute), packet.camera_generation, packet.cap,
            packet.depth_exposure_s, target, feedback)


class ContinuationWorker:
    """A single latest-pending CPU worker with constant-time result reads."""
    def __init__(self, *, work=refresh_route, clock=time.monotonic, on_error=None):
        self.work, self.clock = work, clock
        self._on_error = on_error
        self._condition = threading.Condition()
        self._pending = self._result = self._requested_key = None
        self._revision = -1
        self._generation = 0
        self._closed = False
        self.thread = None

    def start(self):
        with self._condition:
            if self._closed:
                raise RuntimeError("continuation worker is closed")
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="attue-continuation", daemon=True)
                self.thread.start()
        return self

    def submit(self, job):
        """Queue a snapshot. No projection or route calculation runs here."""
        with self._condition:
            if self._closed or job.revision < self._revision:
                return False
            if job.revision != self._revision:
                self._revision = job.revision
                self._generation += 1
                self._result = self._pending = self._requested_key = None
            if job.key == self._requested_key:
                return False
            self._requested_key = job.key
            self._pending = job, self._generation
            self._condition.notify()
            return True

    def invalidate(self, revision):
        """An explicit decision revokes pending, completed and in-flight work."""
        with self._condition:
            if revision < self._revision:
                return False
            self._revision = revision
            self._generation += 1
            self._pending = self._result = self._requested_key = None
            self._condition.notify()
            return True

    def latest(self):
        with self._condition:
            return self._result

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                (job, generation), self._pending = self._pending, None
            started = self.clock()
            route = error = None
            try:
                route = self.work(job.oldroute, job.packet, job.person, job.wheels,
                                  job.model, job.motion_since, started,
                                  follow_distance=job.follow_distance, camera_xy=job.camera_xy)
            except Exception as exc:
                error = exc
            result = ContinuationResult(job.key, job.revision, route, started, self.clock(), error)
            with self._condition:
                current = (not self._closed and job.revision == self._revision
                           and generation == self._generation)
                if current:
                    self._result = result
            if current and error is not None and self._on_error is not None:
                self._on_error(job,result)

    def close(self, timeout=3.):
        with self._condition:
            self._closed = True
            self._pending = self._result = None
            self._condition.notify_all()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(max(0., timeout))
        return self.thread is None or not self.thread.is_alive()
