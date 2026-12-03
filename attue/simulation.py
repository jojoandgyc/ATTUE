"""Run the ATTUE synthetic local-planning examples. No input comes from a device."""
import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
import json
import math
from pathlib import Path

from .planner import Footprint, Grid, Pose, path_is_valid, plan_follow


@dataclass(frozen=True)
class Scene:
    key: str
    title: str
    grid: Grid
    start: Pose
    target: tuple


def scenes():
    res = .10
    w, h = 55, 32
    start = Pose(.9,1.55,0.)
    target = (4.90,1.55)
    for key, title in (("open","Open floor"), ("partition","Partition / upper detour"),
                       ("door","0.80 m observed door"), ("sealed","Sealed corridor"),
                       ("turn","Facing away at start")):
        cells = [["." for _ in range(w)] for _ in range(h)]
        for iy in range(h):
            is_wall = (key == "sealed" or (key == "partition" and iy < 18)
                       or (key == "door" and not 11 <= iy < 19))
            if is_wall:
                cells[iy][25] = "#"
        # The back-right corner is unobserved in all examples.
        for iy in range(27,32):
            for ix in range(50,55):
                cells[iy][ix] = "?"
        pose = Pose(.78,1.55,math.pi) if key=="turn" else start
        yield Scene(key, title, Grid(["".join(row) for row in cells],res),pose,target)


def outline(pose, body):
    c,s=math.cos(pose.yaw),math.sin(pose.yaw)
    return [(pose.x+a*c-b*s,pose.y+a*s+b*c) for a,b in
            [(body.front,body.width/2),(body.front,-body.width/2),
             (-body.rear,-body.width/2),(-body.rear,body.width/2)]]


def render_svg(panels, body):
    width, panel_h = 640, 312
    height = 102 + panel_h * len(panels)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="#fafcff"/>',
           '<g font-family="Arial,sans-serif" fill="#172d43">',
           '<text x="28" y="31" font-size="21" font-weight="bold">ATTUE · Synthetic route replay</text>',
           '<text x="28" y="55" font-size="14">Predicted routes only. No vehicle motion or camera measurements.</text>',
           '<text x="28" y="76" font-size="13">Green: path / body · Blue: start · Orange: target + following distance</text>',
           '<text x="28" y="93" font-size="13">White: known free · Dark: occupied · Grey: unknown · Top: +y, right: +x</text>']
    scale = 76
    for n,(scene,plan) in enumerate(panels):
        top = 108+n*panel_h
        left, bottom = 32, top+259
        pixel=lambda x,y:(left+x*scale,bottom-y*scale)
        g=scene.grid
        svg.append(f'<text x="32" y="{top+13}" font-size="17" font-weight="bold">{scene.title} · {plan.status}</text>')
        svg.append(f'<rect x="{left}" y="{bottom-g.height*g.resolution*scale+4}" width="{g.width*g.resolution*scale}" height="{g.height*g.resolution*scale-4}" fill="white" stroke="#9aa8b6"/>')
        for iy,row in enumerate(g.rows):
            ix=0
            for symbol,group in groupby(row):
                length=len(list(group))
                if symbol!=".":
                    x,y=pixel(ix*g.resolution,(iy+1)*g.resolution)
                    fill="#26394b" if symbol=="#" else "#bdc8d0"
                    svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{length*g.resolution*scale:.2f}" height="{g.resolution*scale+.05:.2f}" fill="{fill}"/>')
                ix+=length
        tx,ty=pixel(*scene.target)
        svg.append(f'<circle cx="{tx:.2f}" cy="{ty:.2f}" r="{1.4*scale:.1f}" fill="none" stroke="#e09a5c" stroke-dasharray="5 4"/>')
        svg.append(f'<circle cx="{tx:.2f}" cy="{ty:.2f}" r="6" fill="#ce5b14"/>')
        poses=list(plan.sample())
        if plan.status=="found":
            points=" ".join("%.2f,%.2f"%pixel(p.x,p.y) for p in poses)
            svg.append(f'<polyline points="{points}" fill="none" stroke="#007f64" stroke-width="2.6"/>')
            for p in poses[::max(1,len(poses)//6)]+[poses[-1]]:
                corners=" ".join("%.2f,%.2f"%pixel(*v) for v in outline(p,body))
                svg.append(f'<polygon points="{corners}" fill="#2e977b" fill-opacity=".09" stroke="#438571" stroke-width="1"/>')
            ex,ey=pixel(poses[-1].x, poses[-1].y)
            svg.append(f'<circle cx="{ex:.2f}" cy="{ey:.2f}" r="4" fill="#007f64"/>')
        p=scene.start
        x,y=pixel(p.x,p.y)
        x1,y1=pixel(p.x+.24*math.cos(p.yaw),p.y+.24*math.sin(p.yaw))
        svg.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#246fb2" stroke-width="4"/>')
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#246fb2"/>')
        svg.append(f'<text x="32" y="{bottom+20}" font-size="13">{len(plan.actions)} actions · {sum(a.length for a in plan.actions):.2f} m planned travel</text>')
    return "\n".join(svg+["</g></svg>"])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(argv)
    body=Footprint(front=.46,rear=.19,width=.62)
    panels=[]
    results=[]
    for scene in scenes():
        plan=plan_follow(scene.grid,scene.start,scene.target,body)
        if plan.status=="found" and not path_is_valid(scene.grid,plan,body,scene.target):
            raise RuntimeError("reconstructed trajectory failed collision check")
        poses=list(plan.sample()) if plan.status=="found" else []
        panels.append((scene,plan))
        results.append(dict(scene=scene.key,status=plan.status,expanded=plan.expanded,
                            map_rows_y_increasing=scene.grid.rows,resolution_m=scene.grid.resolution,
                            origin_xy_m=[0,0],start=[scene.start.x,scene.start.y,scene.start.yaw],
                            target_xy_m=scene.target,actions=[a.kind for a in plan.actions],
                            action_counts=dict(Counter(a.kind for a in plan.actions)),
                            path_length_m=sum(a.length for a in plan.actions),
                            predicted_pose_xy_m_yaw_rad=[[p.x,p.y,p.yaw] for p in poses]))
    report=dict(source="synthetic_offline_simulation",vehicle_motion_executed=False,
                footprint_from_drive_axle_m=dict(width=.62,front=.46,rear=.19),
                dimensions_note="Width is user-measured; front and rear are simulation assumptions.",
                follow_distance_m=1.4,follow_tolerance_m=.12,target_person_radius_m=.22,
                cells={".":"observed free","#":"occupied","?":"unknown"},
                cases=results)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"routes.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    (args.output/"routes.svg").write_text(render_svg(panels,body),encoding="utf-8")
    for result in results:
        print(f"{result['scene']}: {result['status']} ({result['path_length_m']:.2f} m predicted)")


if __name__=="__main__":
    main()

