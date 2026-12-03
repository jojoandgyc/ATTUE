"""Paced HistoryMap benchmark using registered depth exposure timestamps and recorded VIO."""
import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import platform
import shlex
from threading import Event, Thread
from time import monotonic, sleep
from zlib import crc32

import numpy as np

from .history_map import HistoryMap
from .shadow_stream import Frame, LatestOnlyStream, Published, StreamState, read_state


@dataclass(frozen=True)
class Exposure:
    cap: int
    camera_generation: int
    odom_epoch: int
    device_us: int
    exposure_s: float
    pose: tuple
    grid: np.ndarray
    color_us: int
    pose_source: str


def inputs(run, snapshots, trajectory, first, last, limit):
    from .history_replay import PoseLookup, planar_metadata, recorded_inputs
    metadata, anchors, gyro_rotation, _ = planar_metadata(run, trajectory)
    pairs,wheels,gyro = recorded_inputs(run, metadata, gyro_rotation)
    lookup = PoseLookup(anchors,wheels,gyro)
    rows = []
    unsupported = []
    with np.load(snapshots, allow_pickle=False) as z:
        res, origin = float(z["resolution"]), (float(z["x_min"]), float(z["y_min"]))
        grids = z["grid"]
        for i, (cap, t, gen) in enumerate(zip(z["capture_id"], z["sampled_at"], z["camera_generation"])):
            cap, t, gen = int(cap), float(t), int(gen)
            if not first <= cap <= last or gen != metadata["camera_generation"]:
                continue
            pair = pairs.get(cap)
            state = lookup.at_depth(pair,t,cap,"propagate") if pair is not None else None
            if state is None:
                unsupported.append(cap)
                continue
            epoch,pose,source = state
            grid = grids[i]
            grid.flags.writeable = False
            rows.append(Exposure(cap,gen,epoch,pair.depth_us,pair.depth_host,pose,grid,pair.color_us,source))
    rows.sort(key=lambda r:r.exposure_s)
    rows = rows[:limit]
    if len(rows) < 2 or any(b.exposure_s <= a.exposure_s or b.odom_epoch<a.odom_epoch
                           or b.cap<=a.cap for a,b in zip(rows,rows[1:])):
        raise ValueError("need at least two ordered, exactly matched CAPs")
    return rows,res,origin,metadata["provider_generation"],unsupported


def timing_ms(values):
    if not values:
        return {}
    return dict(zip(("p50","p95","max"), map(float,np.percentile(values,(50,95,100)))))


def paced(rows, res, origin, window, age, parallel):
    dt = .05
    hist = HistoryMap(res, window, 18., conservative_free=True)
    builds, ticks, submitted = [], [], []
    def build(f):
        row = f.payload
        t0 = monotonic()
        hist.update(row.exposure_s, row.pose, row.grid, origin, row.odom_epoch)
        t1 = monotonic()
        merged = hist.view(row.exposure_s, row.pose, row.grid.shape, origin)
        data = merged.tobytes()
        t2 = monotonic()
        builds.append(dict(cap=row.cap, odom_epoch=row.odom_epoch, update_ms=(t1-t0)*1000,
                           view_and_freeze_ms=(t2-t1)*1000, elapsed_ms=(t2-t0)*1000,
                           exposure_to_built_ms=(t2-f.stamp_s)*1000, crc32=crc32(data)))
        return data
    worker = LatestOnlyStream(build) if parallel else None
    source_errors, latest = [], []
    cancelled = Event()
    start = monotonic()+.04
    def producer():
        try:
            for row in rows:
                at = start+row.exposure_s-rows[0].exposure_s
                if cancelled.wait(max(0., at-monotonic())):
                    return
                frame = Frame(row.odom_epoch, row.cap, at, row)
                if worker:
                    worker.submit(frame)
                latest[:] = [frame]
                submitted.append((row.cap, (monotonic()-at)*1000))
        except Exception as exc:
            source_errors.append(repr(exc))
    producer_thread = Thread(target=producer, name="attue-archive-source", daemon=True)
    producer_thread.start()
    last_cap, tick, missed = None, 0, 0
    # A short tail lets the final map publish and its source-age policy expire.
    slots = math.ceil((rows[-1].exposure_s-rows[0].exposure_s+max(age+.1,.5))/dt)+1
    s = StreamState()
    try:
        while tick < slots:
            sleep(max(0., start+tick*dt-monotonic()))
            now = monotonic()
            current_slot = min(slots-1, max(tick, int((now-start)/dt)))
            missed += current_slot-tick
            before = latest[0] if latest else None
            if not worker and before is not None and last_cap != before.cap:
                pub = Published(before.generation, before.cap, before.stamp_s, 0., build(before))
                s = replace(s, generation=before.generation, enqueued_cap=before.cap, enqueued_stamp=before.stamp_s,
                            published=replace(pub, published_s=monotonic()), emitted=s.emitted+1, enqueued=s.enqueued+1)
                last_cap = before.cap
            # Nominal 20-Hz output point, after any synchronous work. A generation
            # arriving during the build invalidates the result at this very tick.
            source = latest[0] if latest else None
            generation = source.generation if source else rows[0].odom_epoch
            now = monotonic()
            read = worker.read(generation,age,now) if worker else read_state(s,generation,age,now)
            active = read.snapshot
            ticks.append(dict(slot=current_slot, control_output_s=now-start,
                              slot_to_output_ms=(now-start-current_slot*dt)*1000,
                              source_cap=source.cap if source else None, map_status=read.status,
                              published_cap=read.state.published.cap if read.state.published else None,
                              used_cap=active.cap if active else None, used_generation=active.generation if active else None,
                              used_map_age_ms=(now-active.stamp_s)*1000 if active else None))
            tick=current_slot+1
        if worker:
            s=worker.state
    finally:
        cancelled.set()
        producer_thread.join()
        if worker:
            worker.close()
    if source_errors or len(submitted) != len(rows):
        raise RuntimeError(f"incomplete replay source {len(submitted)}/{len(rows)}: {source_errors}")
    read_ages=[r["used_map_age_ms"] for r in ticks if r["used_cap"] is not None]
    gaps=[(b["control_output_s"]-a["control_output_s"])*1000 for a,b in zip(ticks,ticks[1:])]
    return dict(scheduled_slots=slots, serviced_slots=len(ticks), missed_slots=missed,
                outputs_after_next_deadline=sum(r["slot_to_output_ms"]>=dt*1000 for r in ticks),
                control_output_interval_ms=timing_ms(gaps), used_map_age_ms=timing_ms(read_ages),
                no_fresh_map_ticks=sum(r["used_cap"] is None for r in ticks),
                expired_map_ticks=sum(r["map_status"]=="expired" for r in ticks),
                source_count=len(submitted), enqueue_to_worker_count=s.enqueued if parallel else 0,
                actually_published=s.emitted, overwritten_pending=s.overwritten,
                discarded_in_flight=s.discarded_in_flight, backend_errors=s.failed, last_error=s.error,
                backend_elapsed_ms=timing_ms([r["elapsed_ms"] for r in builds]),
                source_wakeup_lateness_ms=timing_ms([x[1] for x in submitted]), builds=builds, ticks=ticks)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path); p.add_argument("snapshots",type=Path); p.add_argument("trajectory",type=Path)
    p.add_argument("--output",type=Path,required=True); p.add_argument("--first-cap",type=int,default=1500)
    p.add_argument("--last-cap",type=int,default=1923); p.add_argument("--limit",type=int,default=128)
    p.add_argument("--history-s",type=float,default=5.); p.add_argument("--fresh-s",type=float,default=.25)
    a=p.parse_args(argv)
    if not all(math.isfinite(v) and v>0 for v in (a.history_s,a.fresh_s)) or a.limit<2:
        p.error("positive history and fresh windows and at least two frames required")
    rows,res,origin,provider,unsupported=inputs(a.run,a.snapshots,a.trajectory,a.first_cap,a.last_cap,a.limit)
    out=dict(run=a.run.name, snapshots=str(a.snapshots), trajectory=str(a.trajectory), platform=platform.platform(),
             control_hz=20., history_window_s=a.history_s, snapshot_freshness_s=a.fresh_s, provider_generation=provider,
             unsupported_pose_or_unpaired_caps=unsupported,
             scope="Recorded registered depth timestamps; individual pose_source records exact VIO, "
                   "short causal VIO-slope correction, or IMU/wheel propagation. "
                   "The VIO trajectory and grids are preloaded, estimator runtime is excluded. Original exposure intervals, "
                   "no injected delay. Timed historical update and local export; no planner, camera, detector, or motor.",
             exposures=[dict(cap=r.cap,depth_us=r.device_us,color_us=r.color_us,depth_host_s=r.exposure_s,pose_source=r.pose_source,
                             camera_generation=r.camera_generation,odom_epoch=r.odom_epoch) for r in rows])
    for name,parallel in (("sync",False),("async",True)):
        result=paced(rows,res,origin,a.history_s,a.fresh_s,parallel)
        out[name]=result
        print(name,{k:v for k,v in result.items() if k not in ("ticks","builds")},flush=True)
    sync_hash={r["cap"]:r["crc32"] for r in out["sync"]["builds"]}
    async_hash={r["cap"]:r["crc32"] for r in out["async"]["builds"]}
    # Skips can change historical evidence even for a common current CAP.
    common=set(sync_hash)&set(async_hash)
    out["map_comparison"]=dict(common_caps=len(common),identical_maps=sum(sync_hash[c]==async_hash[c] for c in common))
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"benchmark.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    sync,async_result=out["sync"],out["async"]
    command=shlex.join(["python3","-B","-m","attue.history_stream_replay",str(a.run),str(a.snapshots),
                        str(a.trajectory),"--first-cap",str(a.first_cap),"--last-cap",str(a.last_cap),
                        "--limit",str(a.limit),"--history-s",str(a.history_s),"--fresh-s",str(a.fresh_s),
                        "--output",str(a.output)])
    report=[
        "# 真实归档深度曝光时间下的后台地图回放", "",
        f"在开发板上按原曝光间隔重放 CAP{rows[0].cap} 到 CAP{rows[-1].cap} 的 {len(rows)} 张地图。"
        f"设备深度和色帧各自保留时间戳，位姿采用对应深度时刻的离线重建。地图保留 {a.history_s:g} 秒历史。",
        "", "| 指标 | 同步处理 | 后台处理 |", "|---|---:|---:|"]
    def measure(label,func):
        report.append(f"| {label} | {func(sync)} | {func(async_result)} |")
    measure("实际输出／计划 50 ms 时隙",lambda m:f"{m['serviced_slots']}/{m['scheduled_slots']}")
    measure("晚于下一时隙才完成的输出",lambda m:m["outputs_after_next_deadline"])
    measure("实际发布地图数",lambda m:m["actually_published"])
    measure("控制输出间隔 P95 / 最长（ms）",
            lambda m:f"{m['control_output_interval_ms']['p95']:.1f} / {m['control_output_interval_ms']['max']:.1f}")
    measure(f"无可用地图的时隙（新鲜度期限 {a.fresh_s*1000:g} ms）",lambda m:m["no_fresh_map_ticks"])
    measure("使用时地图年龄 P95（ms）",lambda m:f"{m['used_map_age_ms'].get('p95',float('nan')):.1f}")
    report.extend(["",f"两组同 CAP 的 {len(common)} 对地图中，有 {out['map_comparison']['identical_maps']} 对 CRC32 相同。"
                   "地图年龄按原始深度曝光计算。逐拍的可用性、发布 CAP 和深度时间戳见 benchmark.json。",
                   "", "采集、VIO、深度栅格生成在这次回放前已完成。计时覆盖 HistoryMap.update、view 和导出快照。"
                   "两组均无人工延时；20 Hz 为影子消费者的时间表。本实验不执行路径规划或下发轮速。", "",
                   "从板端工程目录复算", "", "```sh",command,"```",""])
    (a.output/"REPORT.md").write_text("\n".join(report),encoding="utf-8")


if __name__=="__main__":
    main()
