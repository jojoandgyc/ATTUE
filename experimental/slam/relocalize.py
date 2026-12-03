"""Reload a saved RGB-D keyframe map and localize new recorded captures without query odometry."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from attue.archive import read_images, registered_depth
from .graph import archive_features, candidates, geometry, load_map, pose_delta


def locate(atlas, query, eligible, K):
    # Require two agreeing independent keyframe observations to report a map pose.
    votes=[]
    for i in candidates(atlas,query,eligible):
        m=geometry(atlas[i],query,K)
        if m:
            rel,metrics=m
            votes.append((i,atlas[i].pose@rel,metrics))
    if len(votes)<2:
        return dict(status="insufficient_map_references", geometries=len(votes))
    groups=[]
    for k,(i,pose,metrics) in enumerate(votes):
        group=[]
        for j,(other,other_pose,_) in enumerate(votes):
            dp,dr=pose_delta(pose,other_pose)
            if dp<=.30 and dr<=6.:
                group.append(j)
        if len(group)>=2:
            groups.append((len(group),metrics["inliers"],k,group))
    if not groups:
        return dict(status="reference_poses_disagree", geometries=len(votes))
    top=max(groups)
    group=top[3]
    for n,_,_,other in groups:
        if n >= len(group)-1 and set(other).isdisjoint(group):
            return dict(status="ambiguous_map_regions", geometries=len(votes))
    i,pose,metrics=votes[top[2]]
    return dict(status="localized",pose=pose.tolist(),reference=atlas[i].cap,
                supporting_reference_caps=[atlas[votes[j][0]].cap for j in group],
                geometries=len(votes),**metrics)


def replay(run,map_path,first_cap,last_cap):
    cv2.setNumThreads(2); cv2.setRNGSeed(17)
    atlas,K,source_run=load_map(map_path)
    manifest=json.loads((run/"vio_recording/manifest.json").read_text())
    gen=manifest["camera_generation"]
    imgs,_=read_images(run/"vio_recording")
    bycap={im.cap:im for im in imgs if im.gen==gen}
    refs=registered_depth(run,imgs)["matches"]
    atlas_caps={f.cap for f in atlas} if source_run==run.name else set()
    selected=[(bycap[r["capture_id"]],run/r["file"]) for r in refs if r["camera_generation"]==gen and
              first_cap<=r["capture_id"]<=last_cap and r["capture_id"] not in atlas_caps]
    frames,K2=archive_features(run,manifest,selected,gen)
    if not np.allclose(K,K2,rtol=1e-9,atol=1e-9):
        raise ValueError("this reciprocal-PnP reader requires the archived camera intrinsics")
    rows=[]
    for q in frames:
        # Eliminate near-duplicate observations when the query and map are from the same session.
        permitted=[i for i,f in enumerate(atlas) if source_run!=run.name or abs(q.device_us-f.device_us)>=1e6]
        t=time.perf_counter()
        result=locate(atlas,q,permitted,K)
        result.update(cap=q.cap,retrieval_and_geometry_ms=(time.perf_counter()-t)*1000)
        rows.append(result)
    n=sum(r["status"]=="localized" for r in rows)
    return dict(map_source=source_run,query_run=run.name,keyframes=len(atlas),query_count=len(rows),
                localized=n,query_first_cap=first_cap,query_last_cap=last_cap,rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("map",type=Path)
    p.add_argument("--caps",type=int,nargs=2,required=True,metavar=("FIRST","LAST"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=replay(a.run,a.map,*a.caps)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}))


if __name__=="__main__":
    main()

