"""Offline co-registration of archived depth and targets using real OpenVINS estimates."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from attue.perception import _read_depth_index, to_base
from attue.replay import WheelReference


def table(path):
    with path.open(encoding="utf-8",newline="") as source:
        return list(csv.DictReader(source))


def rigid(rotation, translation):
    out = np.eye(4)
    out[:3,:3],out[:3,3] = rotation,translation
    return out


def jpl_g_to_i(quaternion):
    q = np.asarray(quaternion,float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1)>1e-4:
        raise ValueError("invalid unit JPL quaternion")
    x,y,z,w = q/np.linalg.norm(q)
    cross = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    # ov_core/src/utils/quat_ops.h, quat_2_Rot: negative skew term, scalar last.
    return (2*w*w-1)*np.eye(3) - 2*w*cross + 2*np.outer([x,y,z],[x,y,z])


def extrinsics(mount, cam_from_imu):
    at = to_base(np.vstack([np.zeros(3),np.eye(3)]),mount)
    base_from_cam = rigid((at[1:]-at[0]).T,at[0])
    fc = np.asarray(cam_from_imu,float)
    if fc.shape != (4,4) or not np.isfinite(fc).all() or not np.allclose(fc[3],[0,0,0,1]):
        raise ValueError("invalid factory camera-from-IMU transform")
    if np.linalg.det(fc[:3,:3])<.999 or not np.allclose(fc[:3,:3].T@fc[:3,:3],np.eye(3),atol=1e-5):
        raise ValueError("invalid factory rotation")
    return np.linalg.inv(base_from_cam @ fc)


def global_axle(pos_imu, quaternion, imu_from_base):
    if not np.isfinite(pos_imu).all():
        raise ValueError("invalid IMU position")
    return rigid(jpl_g_to_i(quaternion).T,pos_imu) @ imu_from_base


def local_frame(first):
    # Horizontal local x faces the first drive axle's forward direction; z follows VIO gravity.
    x = first[:3,0].copy()
    x[2] = 0.
    if np.linalg.norm(x)<.05:
        raise ValueError("first estimated axle is nearly vertical")
    x /= np.linalg.norm(x)
    z = np.array([0.,0.,1.])
    return np.linalg.inv(rigid(np.column_stack((x,np.cross(z,x),z)),first[:3,3]))


def apply(transform, xyz):
    return np.asarray(xyz)@transform[:3,:3].T+transform[:3,3]


def join_poses(rows, meta, gray_rows, imu_from_base, max_gap_s=.30):
    """No interpolation: split across discarded estimates, missing image rows, resets and time gaps."""
    cap_list = meta["image_caps"]
    cap_order = {int(c):n for n,c in enumerate(cap_list)}
    if len(cap_order)!=len(cap_list):
        raise ValueError("duplicate CAP in one OpenVINS input epoch")
    by_ns = {}
    for r in gray_rows:
        cap = int(r["capture_frame_id"])
        if int(float(r["camera_generation"]))==meta["camera_generation"] and cap in cap_order:
            ns = int(r["color_device_us"])*1000
            if ns in by_ns:
                raise ValueError("ambiguous device nanosecond timestamp")
            by_ns[ns] = (cap,float(r["pair_monotonic_s"]))
    last_ns = last_index = None
    segments, skipped = [], []
    for row in rows:
        ns = int(row["color_device_ns"])
        if ns not in by_ns:
            skipped.append([ns,"missing_exact_gray_timestamp"])
            last_ns = None
            continue
        cap,time = by_ns[ns]
        try:
            p = [float(row[k+"_m"]) for k in ("px","py","pz")]
            q = [float(row["JPL_q_GtoI_"+a]) for a in "xyzw"]
            world = global_axle(p,q,imu_from_base)
        except ValueError as exc:
            skipped.append([ns,str(exc)])
            last_ns = None
            continue
        index = cap_order[cap]
        if last_ns is None or not 0 < ns-last_ns <= max_gap_s*1e9 or index != last_index+1:
            segments.append([])
        segments[-1].append((cap,ns,time,world))
        last_ns,last_index = ns,index
    return segments, skipped


def compare_wheels(run, segment, local):
    feedback = []
    with (run/"events.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["event"]=="feedback":
                feedback.append(row)
    wheel = WheelReference(feedback)
    poses = [wheel.at(row[2]) for row in segment]
    travel_vio = travel_wheel = coverage = 0.
    accepted = 0
    dw = dv = 0.
    for i in range(1,len(segment)):
        a,b = poses[i-1:i+1]
        if a is None or b is None or a.segment!=b.segment:
            continue
        accepted += 1
        coverage += (segment[i][1]-segment[i-1][1])*1e-9
        travel_vio += np.linalg.norm(local[i][:2,3]-local[i-1][:2,3])
        travel_wheel += math.hypot(b.x-a.x,b.y-a.y)
        dw += b.yaw-a.yaw
        prev,curr = (math.atan2(m[1,0],m[0,0]) for m in local[i-1:i+1])
        dv += math.atan2(math.sin(curr-prev),math.cos(curr-prev))
    return dict(matched_intervals=accepted,coverage_s=coverage,
                axle_vio_xy_path_m=float(travel_vio),axle_wheel_xy_path_m=travel_wheel,
                vio_net_turn_deg=math.degrees(dv),wheel_net_turn_deg=math.degrees(dw),
                reference="accepted measured wheel odometry over common adjacent exposure intervals; no absolute truth")


def prepare(results, trajectory, dataset, selected):
    meta = json.loads((dataset/"metadata.json").read_text())
    perception = results/"perception"
    run = Path(json.loads((perception/"summary.json").read_text())["run"])
    if run.name != meta["run"]:
        raise ValueError("OpenVINS and perception inputs differ in source run")
    generation = meta["camera_generation"]
    frames = {int(r["capture_id"]):r for r in table(perception/"frames.csv")
              if r["grid_index"]!="" and int(r["camera_generation"])==generation}
    devices = {r["device_serial"] for r in frames.values()}
    if len(devices)!=1 or any(r["mount_source"]!="same_generation_device_archived_ground_filter" for r in frames.values()):
        raise ValueError("requires one device generation and its original archived mount")
    _,_,mounts,_ = _read_depth_index(run)
    mount = mounts.get((generation,next(iter(devices))))
    if not mount:
        raise ValueError("no unique archived mount")
    imu_from_base = extrinsics(mount,meta["T_cam0_from_imu0_factory"])
    traj = table(trajectory)
    segments, skipped = join_poses(traj,meta,table(run/"vio_recording/gray_index.csv"),imu_from_base)
    with np.load(perception/"snapshots.npz",allow_pickle=False) as data:
        cap_index = {}
        for i,(cap,gen) in enumerate(zip(data["capture_id"],data["camera_generation"])):
            if gen==generation:
                if int(cap) in cap_index:
                    raise ValueError("ambiguous depth CAP in one epoch")
                cap_index[int(cap)] = i
        origin = float(data["x_min"]),float(data["y_min"])
        res = float(data["resolution"])
        matches = []
        for seg in segments:
            depths,targets = [],[]
            for cap,ns,t,_ in seg:
                if cap in cap_index:
                    j = cap_index[cap]
                    if abs(data["sampled_at"][j]-t)>1e-6 or frames[cap]["gray_status"]!="exact_capture":
                        raise ValueError("device timestamp join conflicts with exposure or gray index")
                    depths.append(cap)
                    if np.isfinite(data["target_xy"][j]).all():
                        targets.append(cap)
            matches.append((depths,targets))
        if selected:
            options = [n for n,(_,targets) in enumerate(matches) if all(c in targets for c in selected)]
            if len(options)!=1 or len(set(selected))!=len(selected):
                raise ValueError("choose unique CAPs in one segment with exact target/depth/pose")
            segment_id = options[0]
        else:
            if not matches or max(len(t) for _,t in matches)==0:
                raise ValueError("no segment with target and depth matches")
            segment_id = max(range(len(matches)),key=lambda n:len(matches[n][1]))
            target_caps = matches[segment_id][1]
            selected = sorted({target_caps[0],target_caps[len(target_caps)//2],target_caps[-1]})
        seg = segments[segment_id]
        anchor = local_frame(seg[0][3])
        local = [anchor@row[3] for row in seg]
        by_cap = {r[0]:pose for r,pose in zip(seg,local)}
        views, report = [],[]
        for cap in sorted(selected):
            i,tf = cap_index[cap],by_cap[cap]
            target = json.loads(frames[cap]["target_base_xyz"])
            if not np.allclose(target[:2],data["target_xy"][i]):
                raise ValueError("3D body target disagrees with snapshot")
            world_target = apply(tf,target)
            layers = {}
            for code,key in ((0,"free"),(1,"occupied")):
                r,c = np.nonzero(data["grid"][i]==code)
                # These are floor-plane projections of grid columns, not measured obstacle heights.
                centers = np.column_stack((origin[0]+(c+.5)*res,origin[1]+(r+.5)*res,np.zeros(len(c))))
                layers[key] = apply(tf,centers)
            views.append((cap,tf,world_target,layers))
            report.append(dict(cap=cap,axle_local_xyz_m=tf[:3,3].tolist(),
                               target_local_xyz_m=world_target.tolist(),free_cells=len(layers["free"]),
                               occupied_cells=len(layers["occupied"])))
    p = np.array([pose[:3,3] for pose in local])
    stats = dict(mode="research_only_offline", use_for_planning=False, run=run.name,
                 reference="horizontal plane and upward axis of OpenVINS; origin at first estimated axle; x initial projected forward",
                 pose_convention="T_G_B = [R_JPL(GtoI).T, p_I_in_G] @ inverse(T_B_C @ T_C_I)",
                 T_imu_from_axle=imu_from_base.tolist(),mount=mount,
                 input_images=meta["images"],filter_rows=len(traj),exact_gray_pose=sum(map(len,segments)),
                 valid_pose_segments=len(segments),invalid_filter_rows=skipped,
                 segments=[dict(first=s[0][0],last=s[-1][0],poses=len(s),depth=len(d),target=len(t))
                           for s,(d,t) in zip(segments,matches)],
                 exact_depth_pose=sum(len(d) for d,_ in matches),exact_target_depth_pose=sum(len(t) for _,t in matches),
                 selected_segment=segment_id,shown=report,
                 axle_z_end_m=float(p[-1,2]),axle_z_range_m=float(np.ptp(p[:,2])),
                 segment_planar_path_m=float(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).sum()),
                 wheel_comparison=compare_wheels(run,seg,local),
                 limits="target observations include human movement; projected occupancy has no heights; relative discrepancy and level-floor vertical variation are not absolute drift truth")
    return stats,views,p


def draw(stats,views,p,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    for font in (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),Path("C:/Windows/Fonts/msyh.ttc")):
        if font.is_file():
            font_manager.fontManager.addfont(str(font))
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
            break
    plt.rcParams["axes.unicode_minus"]=False
    colors=["#007c85","#a55c16","#7c42a3"]
    fig,(ax,info)=plt.subplots(1,2,figsize=(10.5,6.3),gridspec_kw={"width_ratios":[1.35,1]},
                              constrained_layout=True)
    fig.suptitle("同一局部坐标中的车、目标与深度观测",fontsize=18,fontweight="bold")
    caps=[]
    for n,(cap,tf,person,layers) in enumerate(views):
        c=colors[n%len(colors)]
        for k,alpha,sz in (("free",.14,5),("occupied",.68,7)):
            points=layers[k]
            ax.scatter(-points[:,1],points[:,0],s=sz,color=c,alpha=alpha,marker="s",lw=0)
        ax.scatter(-person[1],person[0],s=160,color=c,edgecolors="white",lw=.9,marker="*",zorder=6)
        ax.quiver(-tf[1,3],tf[0,3],-tf[1,0],tf[0,0],color=c,angles="xy",scale_units="xy",scale=2,width=.008,zorder=7)
        caps.append(Line2D([],[],c=c,marker="s",ls="",label=f"CAP {cap}"))
    ax.plot(-p[:,1],p[:,0],c="#2f3946",lw=1.3,zorder=5)
    ax.scatter(-p[0,1],p[0,0],c="black",s=22,marker="o",zorder=5)
    ax.set(xlabel="初始后轴坐标　左 ← 横向 (m) → 右",ylabel="初始前向距离 (m)",aspect="equal")
    ax.grid(alpha=.17)
    info.axis("off")
    info.set_title(f"{len(views)} 次独立观测叠加　｜　离线研究",loc="left",fontsize=13,fontweight="bold")
    info.legend(handles=caps,loc="upper left",ncol=len(caps),frameon=False,handlelength=1,fontsize=8.5,columnspacing=1)
    s=stats["segments"][stats["selected_segment"]]; w=stats["wheel_comparison"]
    lines=["淡色为当帧可见空地，深色为占据格。","星标为该时刻的人体测点，箭头为估计车头朝向。","深灰线为 OpenVINS 推算的后轴轨迹。",
           "",f"连续位姿段　CAP {s['first']}–{s['last']}，共 {s['poses']} 帧",
           f"同段精确关联　深度 {s['depth']} 帧，其中目标 {s['target']} 帧","",
           f"轮速与 VIO 同时覆盖 {w['coverage_s']:.2f} s",
           f"后轴平面行程　VIO {w['axle_vio_xy_path_m']:.2f} m　轮速 {w['axle_wheel_xy_path_m']:.2f} m",
           f"净转角　VIO {w['vio_net_turn_deg']:.1f}°　轮速 {w['wheel_net_turn_deg']:.1f}°",
           f"整段估计车轴高度波动范围　{stats['axle_z_range_m']:.2f} m","",
           "空白处没有绘制观测。深度格按地面投影叠加，",
           "目标可能在移动，车位姿含估计误差。","图中轨迹仅用于研究；未接入规划或运控。"]
    info.text(0,.88,"\n".join(lines),transform=info.transAxes,va="top",fontsize=9.7,linespacing=1.55)
    fig.savefig(output,dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("--trajectory",type=Path,required=True)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--caps",type=int,nargs="+",help="up to three exact target/depth/pose CAPs within one segment")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.caps and len(args.caps)>3:
        parser.error("use one to three CAPs")
    stats,views,p=prepare(args.results,args.trajectory,args.dataset,args.caps)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"vio-map.json").write_text(json.dumps(stats,indent=2,allow_nan=False),encoding="utf-8")
    draw(stats,views,p,args.output/"vio-map.png")
    print(json.dumps({k:stats[k] for k in ("exact_gray_pose","exact_depth_pose","exact_target_depth_pose",
                     "segments","shown","wheel_comparison","axle_z_range_m")},indent=2))


if __name__=="__main__":
    main()
