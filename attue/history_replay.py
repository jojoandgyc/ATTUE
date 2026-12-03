"""Replay sensor-time VIO and registered depth into a bounded local map. No actuator interface."""
import argparse
import bisect
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .angular_check import gyro_to_color
from .field_view import csv_rows, image_at
from .history_map import HistoryMap
from .perception import _read_depth_index, to_base
from .planner import Action, Footprint, Grid, Plan, Pose, Segment
from .route_probe import observed_prefix, probe
from .source_sweep import straight_from_sources
from .vio_map_view import extrinsics, join_poses, local_frame, table


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def planar_metadata(run, trajectory_dir):
    meta = json_file(trajectory_dir/"metadata.json")
    manifest = json_file(run/"vio_recording/manifest.json")
    if meta["run"] != run.name or meta["camera_generation"] != manifest["camera_generation"]:
        raise ValueError("VIO sensor epoch and archived depth recording disagree")
    sensor = manifest["rgbd_calibration"]["device"]["serial"]
    _, _, mounts, _ = _read_depth_index(run)
    mount = mounts[(meta["camera_generation"], sensor)]
    body_from_camera = (to_base(np.eye(3), mount) - to_base(np.zeros(3), mount)).T
    rows = table(trajectory_dir/"trajectory.csv")
    segments, invalid = join_poses(rows, meta, table(run/"vio_recording/gray_index.csv"),
                                   extrinsics(mount, meta["T_cam0_from_imu0_factory"]))
    anchors = []
    for epoch, segment in enumerate(segments):
        ref = local_frame(segment[0][3])
        for cap, ns, host, matrix in segment:
            m = ref @ matrix
            anchors.append((ns//1000, cap, host, epoch,
                            (float(m[0, 3]), float(m[1, 3]), math.atan2(m[1, 0], m[0, 0]))))
    return meta, anchors, body_from_camera @ gyro_to_color(manifest), len(invalid)


class ExposurePair(NamedTuple):
    pair_host: float
    color_host: float
    color_us: int
    depth_us: int

    @property
    def depth_host(self):
        # Transport the measured device-clock difference from the color exposure.
        return self.color_host + (self.depth_us - self.color_us) * 1e-6


def recorded_inputs(run, meta, base_from_gyro):
    generation = meta["camera_generation"]
    captures, pairs, feedback = {}, {}, []
    with (run/"events.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["event"] == "capture":
                timing = row.get("camera_timing") or {}
                color_us = timing.get("color_device_us")
                if timing.get("capture_generation") != generation or type(color_us) is not int or color_us <= 0:
                    continue
                cap = int(row["capture_id"])
                if cap in captures:
                    raise ValueError("duplicate camera generation/CAP")
                captures[cap] = (timing.get("source_monotonic"), timing.get("color_capture_monotonic"), color_us)
            elif row["event"] == "camera_registered_pair" and row.get("status") == "published":
                if row.get("capture_generation") != generation:
                    continue
                key = row.get("source_monotonic")
                # Multiple different paired records at one source time make that map ambiguous.
                value = (row.get("color_device_us"), row.get("depth_device_us"), row.get("capture_id"))
                if key not in pairs:
                    pairs[key] = value
                elif pairs[key] != value:
                    pairs[key] = None
            elif row["event"] == "feedback":
                good = row.get("wheel_feedback_accepted") and row.get("forward_feedback_accepted")
                rpm = (row["left_rpm"]+row["right_rpm"])/2 if good else np.nan
                feedback.append((float(row["emitted_at"]), float(row["timestamp"]), rpm*.816814/60))

    matching = {}
    identities = Counter((h, u) for h, _, u in captures.values())
    for cap, (host, color_host, color_us) in captures.items():
        pair = pairs.get(host)
        if (not pair or identities[(host, color_us)] != 1 or pair[0] != color_us or
                type(pair[0]) is not int or type(pair[1]) is not int or pair[1] <= 0 or
                pair[2] not in (None, cap) or any(not isinstance(t, (int, float)) or not math.isfinite(t)
                                                  for t in (host, color_host))):
            continue
        matching[cap] = ExposurePair(host, color_host, color_us, pair[1])
    gyro = [(int(r["device_us"]), float(r["arrival_monotonic_s"]),
             float(base_from_gyro[2] @ [float(r[k]) for k in ("x", "y", "z")]))
            for r in table(run/"vio_recording/imu.csv")
            if r["kind"]=="gyro" and int(r["camera_generation"])==generation
            and int(r["provider_generation"])==meta["provider_generation"]]
    return matching, np.array(feedback).reshape(-1, 3), np.array(gyro).reshape(-1, 3)


class PoseLookup:
    """Look up filtered color poses or propagate an earlier state to a measured exposure."""
    def __init__(self, anchors, wheels, gyro):
        self.anchors, self.wheels, self.gyro = anchors, wheels, gyro
        self.stamps = [a[0] for a in anchors]
        self.by_cap = {a[1]: a for a in anchors}
        if len(self.by_cap) != len(anchors):
            raise ValueError("ambiguous color CAP in pose epoch")
        if (any(b <= a for a, b in zip(self.stamps, self.stamps[1:])) or
                not np.isfinite(wheels[:, :2]).all() or not np.isfinite(gyro[:, :2]).all() or
                np.any(np.diff(wheels[:, 0]) < 0) or np.any(np.diff(gyro[:, 0]) <= 0)):
            raise ValueError("non-monotonic or invalid sensor clock; split the source epoch")

    def at_depth(self, pair, snapshot_host, cap, mode):
        """Use only a registered pair matching this snapshot and no color pose after depth exposure."""
        if (pair.pair_host != snapshot_host or not math.isfinite(pair.color_host) or
                min(pair.depth_us, pair.color_us) <= 0 or abs(pair.depth_us-pair.color_us) > 5000):
            return None
        anchor = self.by_cap.get(cap)
        if anchor is not None and (anchor[0] != pair.color_us or anchor[2] != snapshot_host):
            return None
        d = bisect.bisect_left(self.stamps, pair.depth_us)
        if d < len(self.stamps) and self.stamps[d] == pair.depth_us and self.anchors[d][1] != cap:
            return None
        k = bisect.bisect_left(self.stamps, pair.color_us)
        same_cap = k < len(self.anchors) and self.stamps[k] == pair.color_us
        if same_cap and (self.anchors[k][1] != cap or self.anchors[k][2] != snapshot_host):
            return None
        if mode == "exact" and not same_cap:
            return None
        if pair.depth_us == pair.color_us:
            return self.at(pair.depth_us, snapshot_host, cap, mode)
        if same_cap and pair.depth_us > pair.color_us:
            # A sub-frame correction is valid even for the last saved color anchor.
            if k+1 < len(self.anchors) and pair.depth_us >= self.stamps[k+1]:
                return None
            moved = self._propagate(k, pair.depth_us, pair.depth_host)
            if moved is not None:
                return self.anchors[k][3], moved, "vio_same_cap_depth_corrected"
            # A rejected wheel sample cannot supply a speed. For a time offset inside the
            # same camera pair, two preceding, contiguous VIO states can supply a local slope.
            if k == 0 or self.anchors[k-1][3] != self.anchors[k][3]:
                return None
            span = pair.color_us-self.stamps[k-1]
            if span > 120000:
                return None
            previous, current = self.anchors[k-1][4], self.anchors[k][4]
            ratio = (pair.depth_us-pair.color_us)/span
            dx, dy = current[0]-previous[0], current[1]-previous[1]
            angle = math.remainder(current[2]-previous[2], 2*math.pi)
            moved = (current[0]+ratio*dx, current[1]+ratio*dy, current[2]+ratio*angle)
            return self.anchors[k][3], moved, "vio_same_cap_depth_vio_slope"
        # An earlier depth exposure cannot take motion from its future color anchor.
        if mode == "exact":
            return None
        return self.at(pair.depth_us, pair.depth_host, cap, mode)

    def at(self, device_us, host, cap, mode):
        j = bisect.bisect_right(self.stamps, device_us)-1
        if j < 0:
            return None
        t0, first_cap, host0, epoch, pose = self.anchors[j]
        if device_us == t0:
            if cap != first_cap or abs(host-host0) > .005:
                raise ValueError("inconsistent camera exposure identity")
            return epoch, pose, "vio_exact"
        if (mode == "exact" or j+1 >= len(self.anchors) or self.anchors[j+1][3] != epoch
                or device_us-t0 > 120000 or host < host0):
            return None
        moved = self._propagate(j, device_us, host)
        return (epoch, moved, "vio_plus_gyro_wheels") if moved is not None else None

    def _propagate(self, index, end_us, host):
        # Sensor-time reconstruction. Filter publication time was not recorded.
        t0, _, _, _, (x, y, yaw) = self.anchors[index]
        start_host = host-(end_us-t0)*1e-6
        wi = np.searchsorted(self.wheels[:, 0], start_host, side="right")-1
        we = np.searchsorted(self.wheels[:, 0], host, side="right")
        gi = np.searchsorted(self.gyro[:, 0], t0-20000, side="left")
        ge = np.searchsorted(self.gyro[:, 0], end_us, side="right")
        if wi < 0:
            return None
        wheels = self.wheels[wi:we]
        rates = self.gyro[gi:ge]
        rates = rates[rates[:, 1] <= host]
        initial = np.searchsorted(rates[:, 0], t0, side="right")-1
        if initial < 0:
            return None
        rates = rates[initial:]
        if (not np.isfinite(rates[:, 2]).all() or
                np.any(np.diff(np.r_[rates[:, 0], end_us]) > 25000)):
            return None
        # Use a wheel speed from its publication onward; a late speed cannot fill a previous interval.
        wheel_offsets = (wheels[:, 0]-start_host)*1e6
        gyro_offsets = rates[:, 0]-t0
        duration = end_us-t0
        knots = np.unique(np.r_[0., np.clip(wheel_offsets, 0, duration),
                                np.clip(gyro_offsets, 0, duration), duration])
        offsets = knots[:-1]
        wr = wheels[np.searchsorted(wheel_offsets, offsets, side="right")-1]
        rates_at_step = rates[np.searchsorted(gyro_offsets, offsets, side="right")-1, 2]
        ages = start_host + knots[1:]*1e-6 - wr[:, 1]
        if (not np.isfinite(wr[:, 2]).all() or np.any(wr[:, 1] > wr[:, 0])
                or np.any(ages > .25)):
            return None
        for dt, speed, omega in zip(np.diff(knots)*1e-6, wr[:, 2], rates_at_step):
            delta = omega*dt
            chord = speed*dt*np.sinc(delta/(2*math.pi))
            x += chord*math.cos(yaw+delta/2)
            y += chord*math.sin(yaw+delta/2)
            yaw += delta
        return float(x), float(y), float(yaw)


def grid_object(cells, res):
    letters = np.asarray([b"?", b".", b"#"], dtype="S1")[cells+1]
    return Grid([r.tobytes().decode("ascii") for r in letters], res)


def straight_prefix(cells, origin, res, body, length=1.):
    start = Pose(-origin[0], -origin[1], 0)
    plan = Plan("found", start, (Action("straight", (Segment(length, 0.),), 0, 0, 0),), 0)
    result, _ = observed_prefix(grid_object(cells, res), plan, body, new_area=True)
    return result


def timing_ms(values):
    return dict(zip(("p50", "p95", "max"), map(float, np.percentile(values, [50, 95, 100])))) if values else {}


def experiment(run, results, trajectory, output, focus, windows, mode):
    meta, anchors, rotation, invalid = planar_metadata(run, trajectory)
    clocks, wheels, gyro = recorded_inputs(run, meta, rotation)
    lookup = PoseLookup(anchors, wheels, gyro)
    with np.load(results/"perception/snapshots.npz", allow_pickle=False) as z:
        caps, grids, stamps, targets = (z[k] for k in ("capture_id","grid","sampled_at","target_xy"))
        origin, res = (float(z["x_min"]),float(z["y_min"])),float(z["resolution"])
        same = z["camera_generation"] == meta["camera_generation"]
    geometry = Footprint(**json_file(results/"local/summary.json")["footprint_m"])
    memory = {ttl:HistoryMap(res, ttl, 18., conservative_free=True) for ttl in windows}
    times = {ttl:[] for ttl in windows}
    mapped, counts, rows, panels, routes = [], Counter(), [], {}, {}
    for i in np.argsort(stamps, kind="stable"):
        cap, t = int(caps[i]), float(stamps[i])
        if not same[i] or not meta["first_cap"]<=cap<=meta["last_cap"]:
            continue
        pair = clocks.get(cap)
        if pair is None or pair.pair_host != t:
            counts["no_matched_registered_pair"] += 1
            continue
        state = lookup.at_depth(pair, t, cap, mode)
        t = pair.depth_host
        if state is None:
            counts["no_supported_pose"] += 1
            continue
        epoch, pose, source = state
        counts[source] += 1
        grid = grids[i]
        current = straight_prefix(grid, origin, res, geometry)
        if cap == focus:
            panels["current"] = grid.copy()
        for ttl,hist in memory.items():
            start = time.perf_counter_ns()
            hist.update(t, pose, grid, origin, epoch)
            merged = hist.view(t, pose, grid.shape, origin)
            times[ttl].append((time.perf_counter_ns()-start)/1e6)
            prefix = straight_prefix(merged, origin, res, geometry)
            hit = prefix["first_blocker"] or {}
            rows.append(dict(cap=cap, epoch=epoch, pose_source=source, window_s=ttl,
                             color_device_us=pair.color_us, depth_device_us=pair.depth_us,
                             depth_minus_color_us=pair.depth_us-pair.color_us,
                             current_free=int((grid==0).sum()), added_free=int(((grid==-1)&(merged==0)).sum()),
                             added_occupied=int(((grid==-1)&(merged==1)).sum()),
                             current_prefix_m=current["distance_m"], history_prefix_m=prefix["distance_m"],
                             history_first_reason=hit.get("kind",""), history_first_rc=hit.get("cell_rc")))
            if cap == focus:
                panels[str(ttl)] = merged.copy()
                if np.isfinite(targets[i]).all():
                    routes[str(ttl)] = probe(merged, origin, res, targets[i], geometry, 1.4, 3500)
        mapped.append((cap, epoch, t, pose, grid))
    if not panels:
        raise ValueError(f"CAP {focus} has no paired depth with a supported {mode} pose in this segment")
    output.mkdir(exist_ok=True, parents=True)
    if rows:
        with (output/"views.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(source_run=run.name, mode=mode, invalid_states=invalid, counts=dict(counts),
                   time_scope="sequential historical insertion plus local export on RK3588; planning, tracking and capture excluded",
                   study="planar replay; historical observations carry VIO uncertainty; never sends commands",
                   focus_cap=focus,focus_rows=[r for r in rows if r["cap"]==focus],windows={})
    for ttl in windows:
        sample=[r for r in rows if r["window_s"]==ttl]
        summary["windows"][str(ttl)] = dict(map_ms=timing_ms(times[ttl]),
                views=len(sample),positive_current=sum(r["current_prefix_m"]>0 for r in sample),
                positive_history=sum(r["history_prefix_m"]>0 for r in sample),
                advanced=sum(r["history_prefix_m"]>r["current_prefix_m"]+1e-7 for r in sample),
                regressed=sum(r["history_prefix_m"]+1e-7<r["current_prefix_m"] for r in sample),
                max_prefix_m=max((r["history_prefix_m"] for r in sample), default=0))
    if panels:
        j = next(i for i in range(len(caps)) if same[i] and int(caps[i])==focus)
        summary["witness"] = witnesses(focus, mapped, origin, res, geometry)
        summary["source_sweep"] = {str(ttl):straight_from_sources(mapped,focus,origin,res,geometry,ttl)
                                   for ttl in windows}
        preferred = 5.0 if 5.0 in windows else windows[-1]
        details = [straight_from_sources(mapped,r[0],origin,res,geometry,preferred) for r in mapped]
        summary["direct_comparison"] = {
            "window_s":preferred,"views":len(details),
            "positive_direct":sum(p["direct_prefix_m"]>0 for p in details),
            "max_direct_m":max(p["direct_prefix_m"] for p in details),
            "per_cap":[{"cap":r[0],"direct_prefix_m":p["direct_prefix_m"]} for r,p in zip(mapped,details)]}
        frame = next(r for r in csv_rows(results/"perception/frames.csv") if
                     int(r["capture_id"])==focus and int(r["camera_generation"])==meta["camera_generation"])
        draw(run, output, focus, meta["camera_generation"], panels, origin, res,
             targets[j], geometry, rows, frame, summary["source_sweep"][str(preferred)], str(preferred))
    (output/"routes.json").write_text(json.dumps(routes, allow_nan=False),encoding="utf-8")
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),encoding="utf-8")
    return summary


def witnesses(focus, mapped, origin, res, body):
    # Where did earlier raw cells project? The straight leading strip spans the whole chassis width.
    _, epoch, t, (x, y, yaw), _ = next(row for row in mapped if row[0]==focus)
    lateral = np.arange(-body.width/2, body.width/2+.0001, .01)
    xq = x+(body.front+.005)*math.cos(yaw)-lateral*math.sin(yaw)
    yq = y+(body.front+.005)*math.sin(yaw)+lateral*math.cos(yaw)
    evidence = []
    for cap, seg, at, (cx,cy,theta), grid in mapped:
        if seg != epoch or not 0 <= t-at <= 30:
            continue
        dx,dy = xq-cx,yq-cy
        cols = np.floor((dx*math.cos(theta)+dy*math.sin(theta)-origin[0])/res).astype(int)
        rows = np.floor((-dx*math.sin(theta)+dy*math.cos(theta)-origin[1])/res).astype(int)
        inside = (cols>=0)&(cols<grid.shape[1])&(rows>=0)&(rows<grid.shape[0])
        values = np.full(len(rows),-1); values[inside]=grid[rows[inside],cols[inside]]
        evidence.append(dict(cap=cap,age_s=float(t-at),free=int((values==0).sum()),
                             occupied=int((values==1).sum()),values=values.tolist()))
    mat = np.array([r.pop("values") for r in evidence])
    return dict(lateral_probes=len(lateral),prior_views_including_current=len(evidence),
                ever_free=int((mat==0).any(axis=0).sum()),ever_occupied=int((mat==1).any(axis=0).sum()),
                fully_unknown=int((mat==-1).all(axis=0).sum()),per_frame=evidence,
                scope="63 point probes 5 mm beyond assumed front edge; up to 30 s, no free-space interpolation")


def draw(run, output, cap, generation, panels, origin, res, target, body, rows, frame, direct, ttl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle
    for font in (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),Path("C:/Windows/Fonts/msyh.ttc")):
        if font.exists():
            font_manager.fontManager.addfont(str(font))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    fig,axes=plt.subplots(1,3,figsize=(13.8,5.3))
    fig.subplots_adjust(left=.02,right=.985,bottom=.13,top=.80,wspace=.23)
    photo=image_at(run,cap,generation)
    axes[0].imshow(photo,cmap="gray")
    if frame.get("target_bbox"):
        x1,y1,x2,y2=json.loads(frame["target_bbox"])
        h,w=photo.shape
        axes[0].add_patch(Rectangle((x1*w,y1*h),(x2-x1)*w,(y2-y1)*h,fill=False,ec="#49f2dd",lw=2))
    axes[0].set_title(f"车载原图　｜　CAP {cap}");axes[0].axis("off")
    if frame.get("wheel_left_rpm") and frame.get("wheel_right_rpm"):
        axes[0].text(0,-.11,f"曝光前 {float(frame['wheel_age_ms']):.0f} ms 的实测轮速\n"
                     f"左轮 {float(frame['wheel_left_rpm']):g} RPM　　右轮 {float(frame['wheel_right_rpm']):g} RPM",
                     transform=axes[0].transAxes,va="top",fontsize=11)
    for ax,key in zip(axes[1:],("current",ttl)):
        g=panels[key];x0,y0=origin
        ax.imshow(g[::-1].T,origin="lower",extent=(-y0-g.shape[0]*res,-y0,x0,x0+g.shape[1]*res),
                  cmap=ListedColormap(["#b9c3cb","#fffdf0","#794835"]),vmin=-1,vmax=1,interpolation="nearest")
        ax.add_patch(Rectangle((-body.width/2,-body.rear),body.width,body.front+body.rear,fill=False,ec="#15415c",lw=2))
        ax.plot([-body.width/2,body.width/2],[body.front+.005]*2,color="#d88705",lw=3)
        ax.plot(0,0,".",color="#173c54");ax.plot(-target[1],target[0],"*",color="#00685d",ms=12)
        ax.plot([0,0],[body.front,body.front+1.0],"--",color="#146b95",lw=1.8)
        if key!= "current":
            row=next(r for r in rows if r["cap"]==cap and str(r["window_s"])==key)
            if row["history_first_rc"]:
                iy,ix=row["history_first_rc"]
                ax.scatter(-(origin[1]+(iy+.5)*res),origin[0]+(ix+.5)*res,s=75,
                           marker="s",facecolors="none",edgecolors="#c02838",lw=2,zorder=5)
            if direct["direct_prefix_m"]>0:
                ax.plot([0,0],[body.front,body.front+direct["direct_prefix_m"]],color="#007159",lw=4)
        ax.set(xlim=(-1.6,1.6),ylim=(-.3,max(3.,min(4.4,float(target[0])+.15)) if np.isfinite(target[0]) else 3.0),
               xlabel="车左 ←　横向距离 (m)　→ 车右",ylabel="后轴向前 (m)")
        ax.set_title("单帧深度" if key=="current" else f"加入 {float(key):g} 秒历史深度")
    fig.suptitle(f"CAP {cap}　｜　现场画面、历史地图与直行候选\n"
                 "灰为未知，白为观测空地，棕为占据。虚线是推算路线，红框为合成图首个阻塞格，绿线为原图支持路段。",fontsize=13)
    fig.savefig(output/"comparison.png",dpi=145);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("results",type=Path);p.add_argument("trajectory",type=Path)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--cap",type=int,default=1851)
    p.add_argument("--windows",type=float,nargs="+",default=[1.,5.,12.])
    p.add_argument("--pose-mode",choices=("exact","propagate"),default="propagate")
    a=p.parse_args()
    result=experiment(a.run,a.results,a.trajectory,a.output,a.cap,a.windows,a.pose_mode)
    print(json.dumps({k:v for k,v in result.items() if k!="witness"},indent=2))


if __name__=="__main__":
    main()

