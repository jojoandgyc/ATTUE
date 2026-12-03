"""Compare original ATTUE publications with a sparse, no-device body-frame preview."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from attue.follow_shadow import preview_follow
from attue.latest_raw import PreparedGrid
from attue.legacy_runtime import selected_root
from attue.live_mapping import MappingInput
from attue.perception import camera_geometry, target_observation


def _jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _window(events, first, last):
    captures = sorted((r for r in events["capture"] if first<=r["capture_id"]<=last),
                      key=lambda r:r["captured_at"])
    if not captures:
        raise ValueError("no recorded captures in specified window")
    return captures[0]["captured_at"], captures[-1]["captured_at"]


def _scene_evidence(run, scenes, events):
    rgbd = {(r["capture_generation"],r["source_monotonic"]):r for r in events["camera_registered_pair"]
            if r.get("status")=="published"}
    views = {}
    for r in events["attue_control_view"]:
        stamp = r.get("grid_finished")
        if not (stamp is not None and r["exposure"]<=stamp<=r["emitted_at"]):
            continue
        key = r["cap"],r["exposure"]
        views[key] = min(stamp,views.get(key,stamp))
    evidence = {}
    for scene in scenes:
        cap, gen = scene["cap"],scene["camera_generation"]
        rgb, dep = scene["color_exposure_s"],scene["depth_exposure_s"]
        pair = rgbd.get((gen,rgb))
        produced = views.get((cap,dep))
        if pair is None or produced is None or pair["emitted_at"]>produced:
            continue
        name = run/"scenes"/scene["key"]
        depth = cv2.imread(str(name.with_name(name.name+"-depth-mm.png")),cv2.IMREAD_UNCHANGED)
        if depth is None or depth.dtype!=np.uint16 or depth.ndim!=2:
            raise ValueError(f"invalid registered depth in scene {cap}")
        with np.load(name.with_name(name.name+"-cells.npz"),allow_pickle=False) as archive:
            grid,dynamic = archive["current"],archive["dynamic"]
        # Use no global/local-odometry free-space claims. The archive does not
        # contain the producer's retained-contact or interlock state.
        packet=MappingInput(cap,gen,pair["color_device_us"],pair["depth_device_us"],rgb,dep,
            None,depth,scene["binding"],prepared_layers=(grid,grid,dynamic,None),
            grid_finished_s=produced,capture_source_s=pair["source_monotonic"])
        evidence[gen,cap]=PreparedGrid(packet,tuple(scene["origin"]),scene["resolution"])
    return evidence


def _owner(t):
    return tuple(t.get(k) for k in ("session_id","binding","track_id"))


def replay(run, first, last, *, wheel_model):
    """Use original source clocks; report missing input instead of fabricating it."""
    if first<1 or last<first or last-first>1000:
        raise ValueError("select a nonempty range of at most 1001 CAPs")
    grouped=defaultdict(list)
    for r in _jsonl(run/"events.jsonl"):
        grouped[r["event"]].append(r)
    start,end=_window(grouped,first,last)
    config=grouped["attue_session_config"][0]["config"]
    mount=config["mount"]
    deceleration=grouped["startup"][0]["controller"]["deceleration_rpm_s"]
    scenes=[r for r in _jsonl(run/"scenes/index.jsonl") if first<=r["cap"]<=last]
    grids=_scene_evidence(run,scenes,grouped)
    ordered_grids=sorted(grids.values(),key=lambda p:p.packet.grid_finished_s)
    grid_times=[p.packet.grid_finished_s for p in ordered_grids]
    captures={r["capture_id"]:r for r in grouped["capture"] if first<=r["capture_id"]<=last}
    ranges=defaultdict(list)
    for row in grouped["range"]:
        if first<=row["range"]["capture_id"]<=last:
            ranges[row["range"]["capture_id"]].append(row)
    feedback=sorted(grouped["attue_feedback"],key=lambda r:r["emitted_at"])
    feedback_times=[r["emitted_at"] for r in feedback]
    view_times=sorted((r["emitted_at"],r["cap"],r["exposure"],r["epoch"][0])
                      for r in grouped["attue_control_view"])
    results=[]
    for row in grouped["target"]:
        t=row["target"]
        cap=t["capture_id"]
        if cap not in captures:
            continue
        camera_timing=captures[cap].get("camera_timing") or {}
        generation=camera_timing.get("capture_generation")
        ready=grids.get((generation,cap))
        if ready is None:
            results.append(dict(target_cap=cap,status="target_depth_not_archived"))
            continue
        packet=ready.packet
        if t["captured_at"]!=packet.capture_source_s:
            results.append(dict(target_cap=cap,status="target_depth_clock_unmatched"))
            continue
        ref=next((r for r in ranges[cap] if (r["range"].get("session_id"),r["range"].get("binding"),
                r["range"].get("roi_timestamp"))==(t.get("session_id"),t.get("binding"),t["captured_at"])),None)
        geom=camera_geometry(packet.binding,packet.depth_mm.shape)
        measured=target_observation(packet.depth_mm,geom,mount,row,ref["range"] if ref else None)
        if not measured["target_xy"] or measured["target_edge_direction"]:
            results.append(dict(target_cap=cap,status=measured["target_status"] if not measured["target_xy"]
                                else "edge_target_requires_normal_controller",metric_status=measured["target_status"],
                                metric_confidence=measured["target_confidence"]))
            continue
        now=max(row["emitted_at"],packet.grid_finished_s,ref["emitted_at"] if ref else 0.)
        latest_index=bisect_right(grid_times,now)-1
        latest=max((p for p in ordered_grids[:latest_index+1]
                    if p.packet.camera_generation==generation),
                    key=lambda p:p.packet.depth_exposure_s,default=None)
        # Reconstruct only recorded feedback available by this observation.
        i=bisect_right(feedback_times,now)
        wheels=tuple((r["sampled_at"],r["left_rpm"],r["right_rpm"],True) for r in feedback[max(i-24,0):i])
        from attue.live_sensor import Person
        person=Person(cap,generation,packet.depth_exposure_s,now,_owner(t),tuple(measured["target_xy"]),
                      measured["target_status"],(),row["emitted_at"],ref["emitted_at"] if ref else None)
        # Counterfactual geometry only. Old logs cannot prove a live IR sample,
        # retained contacts or a current identity/gesture interlock was clear.
        params=dict(authority=(generation,_owner(t)),camera_xy=(mount["camera_x_m"],mount["camera_y_m"]),
                    deceleration_rpm_s=deceleration)
        geometry=preview_follow(latest,person,wheels,wheel_model,now,interlock=False,**params)
        official=preview_follow(latest,person,wheels,wheel_model,now,interlock=None,**params)
        newer=next(((available,depth_cap,exposed) for available,depth_cap,exposed,gen in view_times
                    if gen==generation and now<=available<person.exposure_s+.35 and latest.packet.depth_exposure_s<exposed
                    and 0<=available-exposed<.25),None)
        later_view=(None if newer is None else dict(cap=newer[1],wait_ms=(newer[0]-now)*1000,
            view_age_ms=(newer[0]-newer[2])*1000,
            target_age_ms=(newer[0]-person.exposure_s)*1000,
            archived_cells=(generation,newer[1]) in grids))
        results.append(dict(asdict(geometry),decision_at=now,guarded_status=official.status,
                            geometry_only=True,metric_status=measured["target_status"],
                            metric_confidence=measured["target_confidence"],torso_z_m=measured["torso_z_m"],
                            target_age_ms=(now-person.exposure_s)*1000,
                            grid_age_ms=(now-latest.packet.depth_exposure_s)*1000,
                            next_fresh_control_view=later_view))
    plans=[r for r in grouped["attue_plan"] if first<=r["cap"]<=last]
    window=[r for r in grouped["attue_control_view"] if first<=r["cap"]<=last]
    in_window=lambda r:start<=r["emitted_at"]<=max(end,max((x["emitted_at"] for x in window),default=end))
    return dict(first_cap=first,last_cap=last,hardware_opened=False,motor_writes=0,
        scope="sparse saved depth; geometry counterfactual only; no physical safe-motion claim",
        recorded=dict(images=len(captures),registered_scene_count=len(scenes),causal_scene_count=len(grids),
            control_views=len(window),valid_visual_results=sum(r["quality"]=="tracking" and in_window(r)
                for r in grouped["attue_map"]),
            qualified_range_sources=sum(r["range"].get("longitudinal_qualified") is True
                for rows in ranges.values() for r in rows),
            plan_caps=[r["cap"] for r in plans],plan_reasons=dict(Counter(r["reason"] for r in plans))),
        preview_outcomes=dict(Counter(r["status"] for r in results)),preview_details=results)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--first-cap",type=int,required=True)
    parser.add_argument("--last-cap",type=int,required=True)
    args=parser.parse_args(argv)
    try:
        root=selected_root(Path(__file__).resolve().parents[1])
        sys.path.insert(0,str(root))
        from continuous_follow.navigation_runtime import WheelModel
        settings=next(r["config"]["wheel_model"] for r in _jsonl(args.run/"events.jsonl")
                      if r["event"]=="attue_session_config")
        result=replay(args.run,args.first_cap,args.last_cap,wheel_model=WheelModel(**settings))
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    except (OSError,ValueError,KeyError,ImportError,StopIteration) as exc:
        parser.exit(2,f"cannot replay: {exc}\n")
    return 0


if __name__=="__main__":
    raise SystemExit(main())