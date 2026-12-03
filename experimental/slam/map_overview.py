"""Compare three saved keyframe maps and their original local OpenVINS paths."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .graph import load_map


def draw(root, trajectories, output):
    fig,axes=plt.subplots(1,3,figsize=(14.2,5.3))
    fig.subplots_adjust(left=.065,right=.98,bottom=.16,top=.80,wspace=.29)
    for ax,segment in zip(axes,("cap1-987","cap1008-1923","cap2025-3062")):
        result=json.loads((root/segment/"report.json").read_text())
        frames,_,_=load_map(root/segment/"map.npz")
        with (trajectories/segment/"camera_exposure.csv").open() as f:
            odom={int(row["capture_id"]):[float(row[f"T_world_from_color_{i}3"]) for i in (0,1,2)]
                  for row in csv.DictReader(f)}
        points=[f.points@f.pose[:3,:3].T+f.pose[:3,3] for f in frames]
        proj=np.vstack(points)[::4,:2]
        ax.scatter(proj[:,0],proj[:,1],s=.7,c="#91acb9",alpha=.4,rasterized=True,label="depth landmarks")
        prior=np.array([odom[f.cap] for f in frames])
        opt=np.array([f.pose[:3,3] for f in frames])
        ax.plot(prior[:,0],prior[:,1],"--",lw=1.8,color="#33577b",label="OpenVINS")
        ax.plot(opt[:,0],opt[:,1],".-",ms=3,lw=1.1,color="#cf6523",label="graph result")
        xy={f.cap:f.pose[:2,3] for f in frames}
        for i,e in enumerate(result["visual_edges"]):
            edge=np.stack([xy[e["reference"]],xy[e["query"]]])
            ax.plot(edge[:,0],edge[:,1],color="#975faf",alpha=.5,lw=1,label="visual constraint" if i==0 else None)
        ax.set_box_aspect(.8);ax.set_aspect("equal",adjustable="datalim");ax.set_xlabel("segment world x (m)");ax.set_ylabel("segment world y (m)")
        ax.set_title(f"{segment.upper().replace('CAP','CAP ')}\n{len(frames)} keyframes, {len(result['visual_edges'])} visual factors")
        ax.grid(alpha=.16)
    axes[0].legend(frameon=True,fontsize=8)
    fig.suptitle("Gemini 335 | three independent sparse maps and local trajectories",fontsize=14)
    fig.savefig(output,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("results","trajectories","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    draw(a.results,a.trajectories,a.output)

