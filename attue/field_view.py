"""Draw a same-capture field comparison from existing ATTUE replay products."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

from attue.replay import Pose, register_window, transform


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def only(rows, label):
    if len(rows) != 1:
        raise ValueError(f"{label}: expected one match, got {len(rows)}")
    return rows[0]


def image_at(run, cap, generation):
    """Original decimated gray frame bound to camera generation + exposure CAP."""
    folder = run / "vio_recording"
    entry = only([r for r in csv_rows(folder/"gray_index.csv")
                  if int(r["capture_frame_id"]) == cap and int(float(r["camera_generation"])) == generation],
                 f"CAP{cap} exact archived gray frame")
    h, w = int(entry["height"]), int(entry["width"])
    with (folder/"gray8.bin").open("rb") as raw:
        raw.seek(int(entry["offset"]))
        pixels = raw.read(int(entry["bytes"]))
    if len(pixels) != w*h:
        raise ValueError("archived gray frame has inconsistent length")
    return np.frombuffer(pixels, dtype=np.uint8).reshape(h,w)


def aligned_maps(result, cap, window):
    views = csv_rows(result/"local/views.csv")
    with np.load(result/"perception/snapshots.npz", allow_pickle=False) as data:
        caps = data["capture_id"].tolist()
        if len(set(caps)) != len(caps):
            raise ValueError("multiple generations reuse CAP IDs; this replay CSV cannot distinguish them")
        lookup = {v: i for i, v in enumerate(caps)}
        indices = [lookup[int(v["capture_id"])] for v in views]
        grids = data["grid"][indices]
        generations = data["camera_generation"][indices]
        origin = (float(data["x_min"]), float(data["y_min"]))
        res = float(data["resolution"])
        stamps = data["sampled_at"][indices]
    obs = []
    for view, stamp in zip(views, stamps):
        t = float(view["exposure_s"])
        if abs(t - stamp) > 1e-6:
            raise ValueError("depth and replay timestamps disagree")
        pose = None
        if view["odom_segment"] != "":
            pose = Pose(int(view["odom_segment"]), *(float(view[k]) for k in ("axle_x_m","axle_y_m","yaw_rad")))
        obs.append((t, pose))
    i = only([j for j,v in enumerate(views) if int(v["capture_id"]) == cap], "local map CAP")
    merged, used = register_window(grids, obs, i, window, res, origin)
    view = views[i]
    if used != int(view["views_used"]) or np.count_nonzero(merged != -1) != int(view["registered_known_cells"]):
        raise ValueError("recomputed local window disagrees with replay")
    trail = []
    current = obs[i][1]
    if current is not None:
        for _, previous in obs[i-used+1:i+1]:
            x,y = transform(current, previous.x, previous.y, inverse=True)
            trail.append((-y,x))
    return grids[i], merged, origin, res, view, int(generations[i]), trail


def wheel_samples(run, time):
    samples = []
    with (run/"events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("event") != "feedback" or not event.get("wheel_feedback_accepted"):
                continue
            t = event["timestamp"] - time
            if abs(t) <= 2 and all(isinstance(event.get(k),(int,float)) and math.isfinite(event[k])
                                  for k in ("left_rpm","right_rpm")):
                samples.append((t,event["left_rpm"],event["right_rpm"]))
    return np.array(samples, dtype=float).reshape(-1,3)


def draw(result, cap, output, run=None):
    local = result / "local"
    meta = json.loads((local/"summary.json").read_text(encoding="utf-8"))
    perception = json.loads((result/"perception/summary.json").read_text(encoding="utf-8"))
    run = run or Path(perception["run"])
    if run.name != meta["source_run"] or run.name != Path(perception["run"]).name:
        raise ValueError("source run differs across inputs")
    current, merged, origin, res, view, gen, trail = aligned_maps(result, cap, meta["window_s"])
    path = only([r for r in json.loads((local/"routes.json").read_text()) if r["cap"] == cap],
                "recorded planner decision")
    frame = only([r for r in csv_rows(result/"perception/frames.csv")
                  if int(r["capture_id"]) == cap and int(r["camera_generation"]) == gen], "perception frame")
    if frame["gray_status"] != "exact_capture":
        raise ValueError(f"CAP{cap} has no exact archived gray exposure for this comparison")
    photo = image_at(run, cap, gen)
    box = json.loads(frame["target_bbox"])
    time = float(view["exposure_s"])
    speed = wheel_samples(run, time)
    assess = path["start_assessment"]
    for key, expected in (("unknown_inside",-1),("unknown_boundary",-1),("occupied",1)):
        if any(merged[r,c] != expected for r,c in assess[key]):
            raise ValueError(f"map disagrees with planner evidence: {key}")
    footprint = meta["footprint_m"]
    front, rear, width = (footprint[k] for k in ("front","rear","width"))
    # Positive base-frame y is left. Display right is negative y, display up is forward x.
    def plot_xy(row, col):
        return -(origin[1]+(row+.5)*res), origin[0]+(col+.5)*res

    fonts = [p for p in (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                           Path("C:/Windows/Fonts/msyh.ttc")) if p.exists()]
    if not fonts:
        raise ValueError("a Chinese font is required (Noto Sans CJK or Microsoft YaHei)")
    font_manager.fontManager.addfont(str(fonts[0]))
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=str(fonts[0])).get_name(),
                         "font.size":11, "axes.unicode_minus":False, "axes.spines.top":False,
                         "axes.spines.right":False})
    fig, panels = plt.subplots(2,2,figsize=(13,8.3), gridspec_kw={"height_ratios":[2.2,1]},
                               constrained_layout=True)
    cam, ax, wheels, notes = panels.ravel()
    fig.suptitle(f"CAP {cap}　｜　同次曝光、现场轮速与离线路线", fontsize=19, fontweight="bold")
    cam.imshow(photo, cmap="gray", vmin=0, vmax=255)
    h,w = photo.shape
    x1,y1,x2,y2 = box
    cam.add_patch(Rectangle((w*x1,h*y1),w*(x2-x1),h*(y2-y1),fill=False,edgecolor="#39ead7",lw=2))
    cam.set_title(f"车载灰度实拍　｜　青框为同 CAP 的目标检测", loc="left", fontweight="bold")
    cam.axis("off")
    states = np.zeros_like(merged)
    states[(current == -1) & (merged == 0)] = 1
    states[current == 0] = 2
    states[(current == -1) & (merged == 1)] = 3
    states[current == 1] = 4
    palette = ["#b9c0c7","#e3ebec","#f8faf8","#b9876a","#793d27"]
    ymax = origin[1]+merged.shape[0]*res
    xmax = origin[0]+merged.shape[1]*res
    ax.imshow(states[::-1].T,origin="lower",extent=(-ymax,-origin[1],origin[0],xmax),
              cmap=ListedColormap(palette),interpolation="nearest",vmin=0,vmax=4,aspect="equal")
    for key,color in (("unknown_boundary","#cc860b"),("occupied","#c8312d")):
        hits = np.asarray(assess[key])
        if len(hits):
            xx,yy = plot_xy(hits[:,0], hits[:,1])
            ax.scatter(xx,yy,marker="s",s=7,c=color,zorder=3,linewidths=0)
    ax.add_patch(Rectangle((-width/2,-rear),width,rear+front,fill=False,edgecolor="#1e4d68",lw=1.7,zorder=4))
    ax.annotate("", xy=(0,front*.75), xytext=(0,0),arrowprops={"arrowstyle":"->","color":"#1e4d68","lw":2})
    ax.plot(0,0,"o",color="#1e4d68",ms=4)
    target = path["target_m"]
    ax.scatter(-target[1],target[0],marker="*",s=130,color="#008b76",edgecolors="white",zorder=5)
    nr, nc = np.nonzero(current == 1)
    nearest = "本帧未记录占据格"
    if len(nr):
        xx,yy = plot_xy(nr,nc)
        # Minimum distance between the current rectangular chassis and a square cell.
        dx = np.maximum(np.maximum(-rear-yy,yy-front)-res/2, 0.)
        dy = np.maximum(np.abs(xx)-width/2-res/2, 0.)
        clearance = np.hypot(dx,dy)
        pick = np.lexsort((np.hypot(xx,yy),clearance))[0]
        ax.scatter(xx[pick],yy[pick],s=90,marker="o",facecolor="none",edgecolor="#ef4d38",lw=1.8,zorder=6)
        nearest = f"最近当帧占据格到车身矩形约 {clearance[pick]:.2f} m"
    if len(trail)>1:
        tr = np.asarray(trail)
        ax.plot(tr[:,0],tr[:,1],":",color="#6856aa",lw=2,zorder=5)
    predicted = np.asarray(path["poses"])
    if len(predicted):
        ax.plot(-predicted[:,1],predicted[:,0],"--",lw=2,color="#006fb5")
    ax.set_title(f"后轴坐标俯视　｜　{view['views_used']} 帧配准",loc="left",fontweight="bold")
    ax.set(xlabel="← 车左　　　横向距离 (m)　　　车右 →",ylabel="前向距离 (m)")
    legend = [Patch(color=palette[0],label="未知"),Patch(color=palette[2],ec="#92989e",label="当帧可见空地"),
              Patch(color=palette[4],label="当帧占据"),Patch(color=palette[1],label="历史空地"),
              Patch(color=palette[3],label="历史占据"),Patch(color="#cc860b",label="边界未知"),
              Line2D([],[],marker="*",ls="",color="#008b76",label="目标"),
              Line2D([],[],marker="o",ls="",mfc="none",mec="#ef4d38",label="最近占据格")]
    if len(trail)>1:
        legend.append(Line2D([],[],ls=":",color="#6856aa",label="轮速里程推算"))
    if len(predicted):
        legend.append(Line2D([],[],ls="--",color="#006fb5",label="预测路线"))
    ax.legend(handles=legend,loc="upper left",bbox_to_anchor=(1.01,1),fontsize=8.5,frameon=False)
    wheels.set_title("左右轮实测反馈　｜　采样点",loc="left",fontweight="bold")
    if len(speed):
        for column,label,marker,color in ((1,"左轮","o","#057f8b"),(2,"右轮","x","#b35a30")):
            wheels.scatter(speed[:,0],speed[:,column],s=18,marker=marker,color=color,label=label)
        if np.max(np.abs(speed[:,1:])) < 1:
            wheels.set_ylim(-1.1,1.1)
            wheels.set_yticks([-1,0,1])
        wheels.legend(frameon=False,loc="upper left",ncol=2)
    wheels.axvline(0,c="#303e48",ls="--",lw=.9)
    wheels.set(xlim=(-2,2),xlabel="相对本帧曝光时间 (s)",ylabel="转速 (RPM)")
    wheels.grid(axis="y",alpha=.2)
    notes.axis("off")
    state = {"start_blocked":"起点受限","found":"已找到候选路线","unreachable":"搜索无路",
             "search_limit":"达到搜索上限"}.get(path["status"],path["status"])
    notes.set_title(f"离线判定　｜　{state}",loc="left",fontweight="bold")
    speed_text = "曝光前无可用轮速"
    if frame["wheel_age_ms"] and frame["wheel_left_rpm"] and frame["wheel_right_rpm"]:
        speed_text = (f"曝光前 {float(frame['wheel_age_ms']):.0f} ms 轮速反馈　"
                      f"左 {float(frame['wheel_left_rpm']):g} / 右 {float(frame['wheel_right_rpm']):g} RPM")
    lines = [speed_text, nearest+"（占据格可含人物）",
             f"起点接触　占据 {len(assess['occupied'])} 格　边界未知 {len(assess['unknown_boundary'])} 格　"
             f"车身内未知 {len(assess['unknown_inside'])} 格",
             f"车宽 {width:.2f} m　后轴至前 / 后缘 {front:.2f} / {rear:.2f} m（回放参数）",
             "局部图按轮速里程计配准。候选路线仅供离线分析，本次未下发。"]
    notes.text(.00,.93,"\n".join(lines),transform=notes.transAxes,ha="left",va="top",linespacing=1.65,fontsize=10.2)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=145,facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path,help="run result folder containing perception/ and local/")
    parser.add_argument("--cap",type=int,required=True)
    parser.add_argument("--run",type=Path,help="optional relocated original run, with the same directory name")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    draw(args.results,args.cap,args.output,args.run)


if __name__ == "__main__":
    main()
