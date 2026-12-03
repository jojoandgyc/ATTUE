"""Single-CAP shadow route diagnosis. Offline only; no motor command interface."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from attue.planner import Footprint, Grid, Pose, body_box, path_is_valid, plan_follow


def overlaps(box, rect):
    """Positive-area intersection of an oriented body and an axis-aligned rectangle."""
    cx,cy,yaw,hl,hw = box
    left,right,bottom,top = rect
    tol = 1e-11
    if right-left <= tol or top-bottom <= tol:
        return False
    hx,hy = (right-left)/2, (top-bottom)/2
    dx,dy = (left+right)/2-cx,(bottom+top)/2-cy
    c,s = math.cos(yaw),math.sin(yaw)
    ac,as_ = abs(c),abs(s)
    return (abs(dx) < hx+ac*hl+as_*hw-tol and abs(dy) < hy+as_*hl+ac*hw-tol and
            abs(dx*c+dy*s) < hl+ac*hx+as_*hy-tol and abs(-dx*s+dy*c) < hw+as_*hx+ac*hy-tol)


def cell_outside_initial(col, row, res, start, body):
    """Four exterior half-plane clips of one cell, for the exposure's x-forward axle frame."""
    if start.yaw != 0:
        raise ValueError("incremental sweep requires an axle-aligned local grid")
    x0,x1 = col*res,(col+1)*res
    y0,y1 = row*res,(row+1)*res
    return ((x0,min(x1,start.x-body.rear),y0,y1),
            (max(x0,start.x+body.front),x1,y0,y1),
            (x0,x1,y0,min(y1,start.y-body.width/2)),
            (x0,x1,max(y0,start.y+body.width/2),y1))


def first_contact(grid, box, start, body, new_area):
    for kind,row,col in grid.box_contacts(*box):
        if kind.startswith("unknown") and new_area:
            outside = cell_outside_initial(col,row,grid.resolution,start,body)
            if not any(overlaps(box, part) for part in outside):
                continue
        return {"kind":"unknown" if kind.startswith("unknown") else kind, "cell_rc":[row,col]
                if row is not None else None}
    return None


def observed_prefix(grid, plan, body, *, new_area):
    """Conservative continuous swept-envelope check. Translation and yaw are separate units."""
    pose = plan.start
    seed = first_contact(grid,body_box(pose,body),pose,body,new_area)
    distance = absolute_angle = 0.
    states = [pose]
    obstruction = seed
    for action in plan.actions:
        if obstruction:
            break
        for seg in action.segments:
            n = max(1,math.ceil((seg.distance+body.radius*abs(seg.angle))/.01))
            for j in range(n):
                mid = seg.advance(pose,(j+.5)/n)
                end = seg.advance(pose,(j+1)/n)
                pad = (seg.distance+body.radius*abs(seg.angle))/(2*n)
                if seg.angle == 0:
                    x, y, yaw, hl, hw = body_box(mid,body)
                    envelope = (x,y,yaw,hl+seg.distance/(2*n),hw)
                else:
                    envelope = body_box(mid,body,pad)
                obstruction = first_contact(grid,envelope,plan.start,body,new_area)
                if obstruction:
                    # Differentiate a measured overlap from an unresolved sub-centimetre bound.
                    end_contact = first_contact(grid,body_box(end,body),plan.start,body,new_area)
                    obstruction["at_step_end"] = end_contact
                    obstruction["action"] = action.kind
                    obstruction["step_distance_m"] = seg.distance/n
                    obstruction["step_angle_deg"] = math.degrees(abs(seg.angle)/n)
                    break
                states.append(end)
                distance += seg.distance/n
                absolute_angle += abs(seg.angle)/n
            if obstruction:
                break
            pose = seg.advance(pose)
    return {"distance_m":distance, "absolute_turn_deg":math.degrees(absolute_angle),
            "complete":obstruction is None, "first_blocker":obstruction}, states


def probe(cells, origin, resolution, target, body, follow_distance, budget):
    rows = ["".join(np.choose(row+1,["?",".","#"])) for row in cells]
    strict = Grid(rows,resolution)
    # A separate map for the hypothetical search. Original three-state evidence stays intact.
    candidate_grid = Grid(tuple(row.replace("?",".") for row in rows),resolution)
    start = Pose(-origin[0],-origin[1],0.)
    local_target = target[0]-origin[0],target[1]-origin[1]
    original = plan_follow(strict,start,local_target,body,standoff=follow_distance,max_expansions=budget)
    candidate = plan_follow(candidate_grid,start,local_target,body,standoff=follow_distance,max_expansions=budget)
    def metric(poses):
        return [[p.x+origin[0],p.y+origin[1],p.yaw] for p in poses]
    result = {"mode":"offline_shadow", "execution_authorized":False,
              "coordinates":"axle midpoint at (0,0), x forward, y left, yaw CCW; poses store [x_m,y_m,yaw_rad]",
              "grid_origin_xy_m":list(origin),"grid_resolution_m":resolution,
              "search_model":"unknown traversable in shadow search, no additional unknown cost; measured occupied hard",
              "visibility_model":"line of sight checked against measured occupied; unknown transmittance assumed",
              "prefix_model":"strict includes whole chassis; incremental excludes only the exact starting chassis area, fixed in this frame",
              "conservative_step_limit_m":.01,
              "strict_status":original.status,"shadow_status":candidate.status,"search_expansions":candidate.expanded,
              "max_expansions":budget,"follow_distance_m":follow_distance,"shadow_poses_m_rad":[],
              "incremental_prefix_poses_m_rad":[],"target_m":list(target),
              "footprint_m":{"width":body.width,"front":body.front,"rear":body.rear}}
    if candidate.status != "found":
        return result
    if not path_is_valid(candidate_grid,candidate,body,local_target):
        raise ValueError("candidate collides with measured map or target")
    full, _ = observed_prefix(strict,candidate,body,new_area=False)
    incremental, safe = observed_prefix(strict,candidate,body,new_area=True)
    for checks in (full,incremental):
        hit = checks["first_blocker"]
        if hit and hit["cell_rc"] is not None:
            row,col = hit["cell_rc"]
            hit["cell_center_xy_m"] = [origin[0]+(col+.5)*resolution,origin[1]+(row+.5)*resolution]
    samples = metric(candidate.sample())
    result.update(shadow_poses_m_rad=samples,strict_prefix=full,incremental_prefix=incremental,
                  incremental_prefix_poses_m_rad=metric(safe),actions=[a.kind for a in candidate.actions],
                  endpoint_target_distance_m=math.dist(samples[-1][:2], target),
                  arc_length_m=sum(a.length for a in candidate.actions),
                  absolute_turn_deg=sum(math.degrees(abs(s.angle)) for a in candidate.actions for s in a.segments))
    return result


def render(result, cells, origin, res, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    from matplotlib import font_manager

    for font in (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),Path("C:/Windows/Fonts/msyh.ttc")):
        if font.is_file():
            font_manager.fontManager.addfont(str(font))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    fig,(ax,info) = plt.subplots(1,2,figsize=(9.6,5.5),gridspec_kw={"width_ratios":[1.2,1]},
                                constrained_layout=True)
    fig.suptitle(f"CAP {result['cap']}　｜　未知区域内的假设绕行 / 跟随路线",fontsize=17,fontweight="bold")
    ymax = origin[1]+cells.shape[0]*res
    xmax = origin[0]+cells.shape[1]*res
    ax.imshow(cells[::-1].T,origin="lower",extent=(-ymax,-origin[1],origin[0],xmax),
              cmap=ListedColormap(["#c9cfd6","#f9fbf8","#784532"]),vmin=-1,vmax=1,interpolation="nearest")
    body = result["footprint_m"]
    ax.add_patch(Rectangle((-body["width"]/2,-body["rear"]),body["width"],body["front"]+body["rear"],
                           edgecolor="#194f63",facecolor="none",lw=2))
    ax.plot(0,0,"o",color="#194f63",ms=4)
    tx,ty = result["target_m"]
    ax.scatter(-ty,tx,marker="*",s=160,color="#007b68",edgecolors="white",zorder=6)
    poses = np.asarray(result["shadow_poses_m_rad"])
    if len(poses):
        ax.plot(-poses[:,1],poses[:,0],"--",lw=2.4,color="#6a46a1")
        ax.plot(-poses[-1,1],poses[-1,0],"o",color="#6a46a1",mfc="white")
        safe = np.asarray(result["incremental_prefix_poses_m_rad"])
        if len(safe)>1:
            ax.plot(-safe[:,1],safe[:,0],color="#13856f",lw=3)
        blocker = result["incremental_prefix"]["first_blocker"]
        if blocker and blocker["cell_rc"] is not None:
            row,col = blocker["cell_rc"]
            ax.plot(-(origin[1]+(row+.5)*res),origin[0]+(col+.5)*res,"s",ms=7,
                    color="#c77f12",mfc="none",mew=1.5)
    ax.set(xlabel="← 车左　　　横向距离 (m)　　　车右 →",ylabel="前向距离 (m)")
    info.axis("off")
    info.set_title("严格规划与影子搜索对照",loc="left",fontsize=14,fontweight="bold")
    legend = [Patch(color="#c9cfd6",label="深度未知"),Patch(color="#784532",label="已测占据"),
              Patch(fc="#f9fbf8",ec="#ccc",label="观测空地"),Line2D([],[],marker="*",color="#007b68",ls="",label="目标点"),
              Line2D([],[],color="#6a46a1",ls="--",marker="o",mfc="white",label="假设路线 / 终点"),
              Line2D([],[],color="#13856f",label="有观测的新增扫掠前缀"),
              Line2D([],[],color="#c77f12",ls="",marker="s",mfc="none",label="首个受限网格（若有）")]
    info.legend(handles=legend,loc="upper left",bbox_to_anchor=(-.015,.99),ncol=2,
                fontsize=8.5,frameon=False,columnspacing=.9,handlelength=1.8)
    detail = [f"严格规划　{result['strict_status']}",f"影子搜索　{result['shadow_status']}"]
    if len(poses):
        a,b = result["strict_prefix"],result["incremental_prefix"]
        detail += [f"假设路线长度　{result['arc_length_m']:.2f} m",f"跟随距离设定　{result['follow_distance_m']:.2f} m",
                   f"全车身已观测前缀　{a['distance_m']:.2f} m",
                   f"新增扫掠已观测前缀　{b['distance_m']:.2f} m / {b['absolute_turn_deg']:.1f}°"]
        if b["first_blocker"]:
            detail.append(f"首先遇到　{b['first_blocker']['kind']}")
    info.text(0,.70,"\n".join(detail),va="top",transform=info.transAxes,linespacing=1.5,fontsize=10.7)
    info.text(0,.15,"虚线按未知可通行的假设搜索。\n全程检查已测占据和车身扫掠。\n图中路线仅为离线估计，未发送给小车。",
              va="top",transform=info.transAxes,fontsize=9,color="#4b5362")
    fig.savefig(output,dpi=145)
    plt.close(fig)


def main():
    from attue.field_view import aligned_maps
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("--cap",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--max-expansions",type=int,default=3500)
    parser.add_argument("--follow-distance",type=float,default=1.4)
    args = parser.parse_args()
    local = args.results/"local"
    meta = json.loads((local/"summary.json").read_text(encoding="utf-8"))
    records = [r for r in json.loads((local/"routes.json").read_text(encoding="utf-8")) if r["cap"] == args.cap]
    if len(records) != 1:
        parser.error("this CAP must have one archived, valid depth-bound target")
    _,grid,origin,res,view,_,_ = aligned_maps(args.results,args.cap,meta["window_s"])
    result = probe(grid,origin,res,records[0]["target_m"],Footprint(**meta["footprint_m"]),
                   args.follow_distance,args.max_expansions)
    result.update(cap=args.cap,source_run=meta["source_run"],view_count=int(view["views_used"]),
                  saved_strict_status=records[0]["status"], saved_start_assessment=records[0]["start_assessment"])
    args.output.mkdir(parents=True,exist_ok=True)
    base = args.output/f"shadow-cap{args.cap}"
    base.with_suffix(".json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    render(result,grid,origin,res,base.with_suffix(".png"))
    print(json.dumps({k:result.get(k) for k in ("cap","strict_status","shadow_status","arc_length_m",
                     "absolute_turn_deg","strict_prefix","incremental_prefix","search_expansions")},indent=2))


if __name__ == "__main__":
    main()
