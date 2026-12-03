"""Offline latest-only map publication and a paced comparison with blocking control.

Call submit(Frame(epoch, cap, source_monotonic_s, immutable_payload)). Advance
epoch whenever the camera or odometry coordinate frame is reset. A single
background worker publishes immutable snapshots, while read() only samples one
immutable state reference (CPython). A newer queued CAP does not certify that
its map exists. No device, driver or actuator is opened by this module.
"""
import argparse
from dataclasses import dataclass, replace
import json
import math
from numbers import Integral
from pathlib import Path
from threading import Condition, Thread
from time import monotonic, sleep
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Frame:
    generation: int
    cap: int
    stamp_s: float
    payload: object


@dataclass(frozen=True)
class Published:
    generation: int
    cap: int
    stamp_s: float
    published_s: float
    value: object


@dataclass(frozen=True)
class StreamState:
    generation: Optional[int] = None
    enqueued_cap: Optional[int] = None
    enqueued_stamp: float = -math.inf
    published: Optional[Published] = None
    error: Optional[str] = None
    closed: bool = False
    enqueued: int = 0
    overwritten: int = 0
    emitted: int = 0
    discarded_in_flight: int = 0
    failed: int = 0


@dataclass(frozen=True)
class ReadResult:
    status: str
    snapshot: Optional[Published]
    state: StreamState


def read_state(state, generation, max_age_s, now):
    if not math.isfinite(max_age_s) or max_age_s < 0 or not math.isfinite(now):
        raise ValueError("need finite read time and nonnegative maximum age")
    pub = state.published
    if state.closed:
        status = "closed"
    elif state.generation is None:
        status = "empty"
    elif generation != state.generation:
        status = "generation_mismatch"
    elif pub is None:
        status = "backend_error" if state.error else "pending"
    elif now < pub.stamp_s or now-pub.stamp_s > max_age_s:
        status = "expired"
    else:
        return ReadResult("ready", pub, state)
    return ReadResult(status, None, state)


class LatestOnlyStream:
    """One in-flight build, at most one queued input, lock-free consumer reads."""
    def __init__(self, build):
        self._build = build
        self._condition = Condition()
        self._pending = None
        self._state = StreamState()
        self._thread = Thread(target=self._run, name="attue-shadow-map", daemon=True)
        self._thread.start()

    @property
    def state(self):
        return self._state

    def advance_generation(self, generation):
        """Signal an odometry/camera reset immediately, even before its first map."""
        if isinstance(generation, bool) or not isinstance(generation, Integral) or generation < 0:
            raise ValueError("invalid generation")
        with self._condition:
            s = self._state
            if s.closed:
                raise RuntimeError("stream is closed")
            if s.generation == generation:
                return
            if s.generation is not None and generation < s.generation:
                raise ValueError("obsolete generation")
            self._state = replace(s, generation=generation, enqueued_cap=None, enqueued_stamp=-math.inf,
                                  published=None, error=None, overwritten=s.overwritten+int(self._pending is not None))
            self._pending = None

    def submit(self, frame):
        if (not math.isfinite(frame.stamp_s) or
                any(isinstance(v, bool) or not isinstance(v, Integral) or v < 0
                    for v in (frame.generation, frame.cap))):
            raise ValueError("invalid source timestamp, generation or CAP")
        with self._condition:
            s = self._state
            if s.closed:
                raise RuntimeError("stream is closed")
            if s.generation is not None and frame.generation < s.generation:
                raise ValueError("obsolete generation")
            if s.generation == frame.generation and s.enqueued_cap is not None:
                if frame.cap <= s.enqueued_cap or frame.stamp_s < s.enqueued_stamp:
                    raise ValueError("out-of-order or duplicate source frame")
            else:
                s = replace(s, published=None, error=None)
            self._state = replace(s, generation=frame.generation, enqueued_cap=frame.cap,
                                  enqueued_stamp=frame.stamp_s, enqueued=s.enqueued+1,
                                  overwritten=s.overwritten+int(self._pending is not None))
            self._pending = frame
            self._condition.notify()

    def read(self, generation, max_age_s, now=None):
        return read_state(self._state, generation, max_age_s, monotonic() if now is None else now)

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or self._state.closed)
                if self._state.closed:
                    return
                item, self._pending = self._pending, None
            error = None
            try:
                value = self._build(item)
            except Exception as exc:
                error = f"CAP{item.cap} {type(exc).__name__}: {exc}"
            with self._condition:
                s = self._state
                if s.closed or item.generation != s.generation:
                    self._state = replace(s, discarded_in_flight=s.discarded_in_flight+1)
                elif error is not None:
                    self._state = replace(s, error=error, failed=s.failed+1)
                else:
                    pub = Published(item.generation, item.cap, item.stamp_s, monotonic(), value)
                    self._state = replace(s, published=pub, emitted=s.emitted+1, error=None)

    def close(self, timeout=5.):
        """Discard queued work, invalidate consumer reads, then await worker exit."""
        with self._condition:
            self._state = replace(self._state, closed=True, published=None,
                                  overwritten=self._state.overwritten+int(self._pending is not None))
            self._pending = None
            self._condition.notify_all()
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("shadow backend still processing; close may be retried")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@dataclass(frozen=True)
class MapInput:
    cells: bytes
    shape: tuple
    target: Optional[tuple]
    resolution: float
    origin: tuple


@dataclass(frozen=True)
class MapValue:
    grid: MapInput
    known: int
    occupied: int
    route_status: str
    route: tuple


def build_map(item, delay_s=0., geometry=None):
    if delay_s:
        sleep(delay_s)
    m = item.payload
    cells = np.frombuffer(m.cells, np.int8).reshape(m.shape)
    status, route = "disabled", ()
    if geometry is not None:
        if m.target is None:
            status = "no_target"
        else:
            from .planner import plan_grid
            plan = plan_grid(cells, m.origin, m.resolution, start=(0.,0.,0.), target_xy=m.target,
                             front=geometry[0], rear=geometry[1], max_expansions=500)
            status, route = plan["status"], tuple(tuple(p) for p in plan["poses"])
    return MapValue(m, int(np.count_nonzero(cells >= 0)), int(np.count_nonzero(cells == 1)), status, route)


def load_frames(path, limit, rate):
    """Keep the source capture order and gaps; scale timing only for the experiment."""
    with np.load(path, allow_pickle=False) as data:
        grids, targets, times = data["grid"][:limit], data["target_xy"][:limit], data["sampled_at"][:limit]
        caps, generations = data["capture_id"][:limit], data["camera_generation"][:limit]
        resolution = float(data["resolution"])
        origin = float(data["x_min"]), float(data["y_min"])
    if (not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) < 0)
            or grids.ndim != 3 or grids.dtype != np.int8
            or any(len(v) != len(times) for v in (grids, targets, caps, generations))):
        raise ValueError("inconsistent maps or invalid host exposure sequence")
    frames = []
    for grid, xy, t, cap, generation in zip(grids, targets, times, caps, generations):
        target = tuple(map(float, xy)) if np.isfinite(xy).all() else None
        payload = MapInput(grid.tobytes(), grid.shape, target, resolution, origin)
        frames.append(Frame(int(generation), int(cap), float(t-times[0])/rate, payload))
    return frames


def _summary_ms(values):
    if not values:
        return {"p50": None, "p95": None, "max": None}
    ms = np.array(values)*1000
    return dict(p50=float(np.median(ms)), p95=float(np.percentile(ms, 95)), max=float(ms.max()))


def benchmark(frames, asynchronous, period, delay, ttl, geometry=None):
    """Run an identical real-time arrival schedule. Late sensor batches coalesce.

    Missed control slots are counted instead of bursting obsolete control ticks.
    The injected sleep emulates backend latency with the Python GIL released.
    """
    build = lambda frame: build_map(frame, delay, geometry)
    worker = LatestOnlyStream(build) if asynchronous else None
    s = StreamState()
    i, tick, arrival_skips, missed = 0, 0, 0, 0
    ticks, submit_count = [], 0
    duration = frames[-1].stamp_s + max(3*period, delay*2+period)
    scheduled_slots = int(math.floor(duration/period)) + 1
    base = monotonic()
    try:
        while tick < scheduled_slots:
            now = monotonic()
            elapsed = now-base
            if i < len(frames) and frames[i].stamp_s <= elapsed:
                j = i
                while j+1 < len(frames) and frames[j+1].stamp_s <= elapsed:
                    j += 1
                arrival_skips += j-i
                f = replace(frames[j], stamp_s=base+frames[j].stamp_s)
                i = j+1
                submit_count += 1
                if worker:
                    worker.submit(f)
                else:
                    value = build(f)
                    pub = Published(f.generation, f.cap, f.stamp_s, monotonic(), value)
                    s = replace(s, generation=f.generation, enqueued_cap=f.cap, enqueued_stamp=f.stamp_s,
                                published=pub, enqueued=s.enqueued+1, emitted=s.emitted+1)
            now = monotonic()
            newest_slot = min(int((now-base)/period), scheduled_slots-1)
            if newest_slot >= tick:
                skipped = newest_slot-tick
                missed += skipped
                tick = newest_slot+1
                gen = frames[i-1].generation if i else frames[0].generation
                read = worker.read(gen, ttl, now) if worker else read_state(s, gen, ttl, now)
                pub = read.snapshot
                published = read.state.published
                ticks.append(dict(slot=newest_slot, actual_s=now-base,
                                  lateness_s=now-base-newest_slot*period, skipped_before=skipped,
                                  read_status=read.status, latest_enqueued_cap=read.state.enqueued_cap,
                                  latest_published_cap=published.cap if published else None,
                                  used_cap=pub.cap if pub else None, used_age_s=now-pub.stamp_s if pub else None,
                                  known_cells=pub.value.known if pub else None,
                                  route_status=pub.value.route_status if pub else None))
            if tick < scheduled_slots:
                deadline = tick*period
                if i < len(frames):
                    deadline = min(deadline, frames[i].stamp_s)
                sleep(max(0., base+deadline-monotonic()))
        if worker:
            s = worker.state
    finally:
        if worker:
            worker.close()
    return dict(scheduled_slots=scheduled_slots, serviced_slots=len(ticks), missed_slots=missed,
                arrival_coalesced=arrival_skips, enqueued=submit_count, actually_published=s.emitted,
                overwritten_pending=s.overwritten, backend_errors=s.failed, last_error=s.error,
                control_interval_ms=_summary_ms([b["actual_s"]-a["actual_s"] for a,b in zip(ticks,ticks[1:])]),
                served_slot_lateness_ms=_summary_ms([r["lateness_s"] for r in ticks]),
                used_source_age_ms=_summary_ms([r["used_age_s"] for r in ticks if r["used_cap"] is not None]),
                ticks=ticks)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshots", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--rate", type=float, default=8., help="archived arrival speed multiplier")
    p.add_argument("--delay-ms", type=float, default=85., help="additional latency per processed input")
    p.add_argument("--period-ms", type=float, default=50.)
    p.add_argument("--ttl-ms", type=float, default=250., help="age bound in paced replay time")
    p.add_argument("--plan-geometry", nargs=2, type=float, metavar=("FRONT_M","REAR_M"))
    a = p.parse_args(argv)
    if (a.frames <= 0 or not all(map(math.isfinite, (a.rate, a.period_ms, a.ttl_ms, a.delay_ms)))
            or min(a.rate,a.period_ms,a.ttl_ms) <= 0 or a.delay_ms < 0):
        p.error("require positive count, rate, period and age; delay must be nonnegative")
    frames = load_frames(a.snapshots, a.frames, a.rate)
    args = a.period_ms/1000, a.delay_ms/1000, a.ttl_ms/1000, a.plan_geometry
    result = dict(source=str(a.snapshots), frames=len(frames), first_cap=frames[0].cap,
                  last_cap=frames[-1].cap, rate=a.rate, injected_delay_ms=a.delay_ms,
                  control_period_ms=a.period_ms, max_source_age_ms=a.ttl_ms,
                  plan_geometry_m=a.plan_geometry, clock="paced host monotonic, no hardware",
                  synchronous=benchmark(frames, False, *args), asynchronous=benchmark(frames, True, *args))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for mode in ("synchronous", "asynchronous"):
        print(mode, {k:v for k,v in result[mode].items() if k != "ticks"})


if __name__ == "__main__":
    main()
