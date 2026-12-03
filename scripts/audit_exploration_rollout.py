#!/usr/bin/env python3
"""Closed-loop GEOMETRY audit, never a physical vehicle or timing validation.

An explicit synthetic world supplies a partial global occupancy fixture and
exact fresh local cell-overlap renders of the same evidence. Measured perimeter
walls remain known; only the interior observation strip is unknown. The real selector, asynchronous
ExplorationWorker.waypoint and LivePlanner sign each next segment. Only that
local segment advances the axle; every full body sweep is independently checked
against the physical fixture. No camera, inference, serial or wheel API runs.
"""
from dataclasses import replace
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from attue.exploration_route import select_route
from attue.exploration_runtime import ExplorationWorker
from attue.live_planner import LivePlanner, MEASURED_BODY
from attue.live_sensor import LossSearch
from attue.map_snapshot import MapSnapshot
from attue.planner import Grid, Pose, Segment, body_box, swept_clear
from attue.source_sweep import patch_evidence


RESOLUTION=.2
BODY=MEASURED_BODY
IDENTITY=(1,1,1)
EPOCH=(1,1)
LOCAL_ORIGIN=(-8.,-8.)
LOCAL_SHAPE=(80,80)


class Clock:
    now=10.
    def __call__(self):
        return self.now


def floor():
    cells=np.zeros((39,48),np.int8)
    cells[[0,-1],:]=1
    cells[:,[0,-1]]=1
    return cells


def partition():
    cells=floor();cells[:24,21]=1
    return cells


def budget_audit(*,fine_grid=False):
    results=[]
    cells=partition()
    scale=4 if fine_grid else 1
    cells=np.repeat(np.repeat(cells,scale,axis=0),scale,axis=1)
    for limit in (192,3000):
        started=time.thread_time()
        route=select_route(cells,(0.,0.),RESOLUTION/scale,(2.1,2.7,0.),(7.9,2.7),
                           BODY,max_expansions=limit)
        results.append(dict(limit=limit,status=route.status,kind=route.kind,
            resolution=RESOLUTION/scale,expanded=route.expanded,poses=len(route.poses),
            cpu_ms=(time.thread_time()-started)*1000))
    return results


def snapshot():
    return MapSnapshot("synthetic-geometry", "sub1", "sub1",1,EPOCH,1,1,10.,10.,
                       np.eye(4),np.empty((0,3)),1,0,"odometry_only")


def render(cells, pose, *, resolution=RESOLUTION, origin=LOCAL_ORIGIN, shape=LOCAL_SHAPE):
    """Whole-cell overlap render of this explicitly synthetic observed world."""
    rows,cols=np.indices(shape)
    x=origin[0]+(cols+.5)*resolution
    y=origin[1]+(rows+.5)*resolution
    return patch_evidence(cells,(0.,0.),resolution,(pose.x,pose.y,pose.yaw),
                          (0.,0.,0.),x,y,resolution/2,resolution/2)


class Rollout:
    def __init__(self, truth, observed, start, target, *, global_budget=192,
                 resolution=RESOLUTION,local_origin=LOCAL_ORIGIN,local_shape=LOCAL_SHAPE,
                 use_global_fixture=True):
        self.truth,self.observed=np.asarray(truth),np.asarray(observed)
        self.resolution=float(resolution)
        self.local_origin,self.local_shape=tuple(local_origin),tuple(local_shape)
        self.use_global_fixture=bool(use_global_fixture)
        self.world=Grid.from_cells(truth,self.resolution)
        self.pose=Pose(*start)
        self.target=tuple(target)
        self.clock=Clock()
        self.snapshot=snapshot()
        self.cap=1
        self.trace=[]
        self.selections=[]
        self.visits=[]
        def selector(cells,origin,resolution,start,target,body,**kwargs):
            # This audit deliberately uses the specified complete global test
            # fixture, not a stubbed path and not inferred free space. Atlas
            # raster reconstruction is verified by separate component tests.
            if kwargs.get("max_expansions")!=global_budget:
                raise AssertionError("runtime global search budget differs from the checked fixture budget")
            route=select_route(self.observed,(0.,0.),self.resolution,start,target,body,**kwargs) if self.use_global_fixture else select_route(
                cells,origin,resolution,start,target,body,**kwargs)
            self.selections.append(dict(cap=self.cap,stamp=self.clock(),
                start=tuple(start),target=tuple(target),prefer_last_seen=kwargs.get("prefer_last_seen"),
                visited=tuple(kwargs.get("visited",())),status=route.status,
                kind=route.kind,goal=route.goal_xy,expanded=route.expanded,
                poses=route.poses))
            return route
        self.worker=ExplorationWorker(selector,BODY,clock=self.clock,
            resolution=self.resolution,size_m=12. if self.resolution<=.05 else 24.,max_episode_s=30.).start()
        self.worker.sight(IDENTITY,EPOCH,1,10.,target,self.snapshot)
        self.local=LivePlanner(body=BODY)
        if not self.world.box_clear(*body_box(self.pose,BODY)):
            raise AssertionError("synthetic start footprint is not physically free")

    def close(self):
        if not self.worker.close():
            raise AssertionError("synthetic background worker did not close")

    def observation(self):
        self.cap+=1
        self.clock.now=10.+(self.cap-1)*.05
        cells=render(self.observed,self.pose,resolution=self.resolution,
                     origin=self.local_origin,shape=self.local_shape)
        return SimpleNamespace(cap=self.cap,camera_generation=1,epoch=1,
            depth_exposure_s=self.clock(),pose=(self.pose.x,self.pose.y,self.pose.yaw),
            origin=self.local_origin,resolution=self.resolution,grid=cells,static=cells,
            dynamic=np.zeros(cells.shape,bool),quality="tracking")

    def loss(self, obs):
        return LossSearch(1,IDENTITY,1,10.,1,obs.cap,obs.depth_exposure_s,obs.depth_exposure_s)

    def refresh(self, obs, loss):
        previous=len(self.worker.visited)
        previous_result=self.worker.latest()
        if not self.worker.submit(obs,self.snapshot,loss):
            raise AssertionError("new geometry observation was not accepted")
        until=time.monotonic()+8.
        while time.monotonic()<until:
            result=self.worker.latest()
            if result is not None and result.source_cap==obs.cap:
                break
            if self.worker.error:
                raise AssertionError(self.worker.error)
            time.sleep(.001)
        else:
            raise AssertionError("geometry result timeout")
        for xy in self.worker.visited[previous:]:
            self.visits.append(dict(cap=obs.cap,stamp=obs.depth_exposure_s,
                pose=(self.pose.x,self.pose.y,self.pose.yaw),goal=tuple(xy),
                prior_kind=None if previous_result is None else previous_result.kind))
        return result

    def advance(self, *, refresh=True):
        obs=self.observation();loss=self.loss(obs)
        visits_before=len(self.visits)
        result=self.refresh(obs,loss) if refresh else self.worker.latest()
        if any(v["prior_kind"]=="frontier" for v in self.visits[visits_before:]):
            # Stop this audit once its acceptance condition is observed. This
            # is not a simulated motor STOP or an assertion about the next goal.
            row=dict(cap=obs.cap,stamp=obs.depth_exposure_s,pose=obs.pose,
                next_pose=obs.pose,status=result.status,kind="frontier",
                action="audit_completed",reason="new_grid_after_frontier_arrival",
                distance=0.,angle=0.,visited_count=len(self.worker.visited))
            self.trace.append(row)
            return row
        waypoint=self.worker.waypoint(obs,self.snapshot,loss,self.clock())
        if waypoint is None:
            row=dict(cap=obs.cap,stamp=obs.depth_exposure_s,pose=obs.pose,status=result.status if result else None,
                kind=result.kind if result else None,reason="no_waypoint",distance=0.,angle=0.)
            self.trace.append(row)
            return row
        plan=self.local.plan(obs.static,obs.dynamic,origin=obs.origin,
            resolution=obs.resolution,pose_odom=obs.pose,cap=obs.cap,epoch=EPOCH,
            map_stamp=obs.depth_exposure_s,target_odom=waypoint.xy_odom,
            target_id=IDENTITY,target_stamp=waypoint.anchor_stamp,now=self.clock(),
            target_epoch=EPOCH,current_grid=obs.grid,navigation=waypoint)
        before=self.pose
        if plan.action!="hold":
            segment=Segment(plan.distance_m,plan.angle_rad)
            if not swept_clear(self.world,before,segment,BODY,(-1.,-1.),0.):
                raise AssertionError(f"local checked segment collides in fixture: {plan}")
            self.pose=segment.advance(before)
            if not self.world.box_clear(*body_box(self.pose,BODY)):
                raise AssertionError("executed end footprint leaves physical free space")
        row=dict(cap=obs.cap,stamp=obs.depth_exposure_s,pose=obs.pose,next_pose=(self.pose.x,self.pose.y,self.pose.yaw),
            status=result.status if result else None,kind=result.kind if result else None,
            action=plan.action,reason=plan.reason,distance=plan.distance_m,angle=plan.angle_rad,
            waypoint=waypoint.xy_odom,waypoint_yaw=getattr(waypoint,"yaw_odom",None),
            visited_count=len(self.worker.visited))
        self.trace.append(row)
        return row


def partition_rollout(*,max_steps=160, fine_grid=False, global_budget=192,use_global_fixture=True,
                      evidence_dir=None):
    truth=partition();observed=truth.copy();observed[1:-1,45:-1]=-1
    options=dict(global_budget=global_budget,use_global_fixture=use_global_fixture)
    if fine_grid:
        truth=np.repeat(np.repeat(truth,4,axis=0),4,axis=1)
        observed=np.repeat(np.repeat(observed,4,axis=0),4,axis=1)
        options.update(resolution=.05,local_origin=(-.5,-4.),local_shape=(160,150))
    rollout=Rollout(truth,observed,(2.1,2.7,0.),(7.9,2.7),**options)
    reached=False
    try:
        for step in range(max_steps):
            row=rollout.advance(refresh=step%4==0 or reached)
            reached |= math.dist((rollout.pose.x,rollout.pose.y),rollout.target)<.25
            if reached and any(v["prior_kind"]=="frontier" for v in rollout.visits):
                break
            if len(rollout.trace)>8 and all(abs(r["distance"])+abs(r["angle"])<1e-8
                                               for r in rollout.trace[-8:]):
                break
        result=dict(scope="synthetic geometry closed loop, no wheel dynamics/hardware",
            resolution=rollout.resolution,global_budget=global_budget,
            selector_map="fixed_global_fixture" if use_global_fixture else "actual_worker_atlas",
            reached_last_seen=reached,
            switched_to_frontiers=any(s["prefer_last_seen"] is False for s in rollout.selections),
            observed_frontier=any(v["prior_kind"]=="frontier" for v in rollout.visits),
            max_y=max(r["pose"][1] for r in rollout.trace),
            final_pose=(rollout.pose.x,rollout.pose.y,rollout.pose.yaw),
            selections=rollout.selections,visits=rollout.visits,trace=rollout.trace)
        anchor=rollout.worker.anchor
        result["original_anchor"]=dict(identity=IDENTITY,epoch=EPOCH,cap=1,stamp=10.,xy_odom=rollout.target)
        result["final_anchor"]=(None if anchor is None else dict(identity=anchor.identity,epoch=anchor.epoch,
            cap=anchor.cap,stamp=anchor.stamp,xy_odom=anchor.xy_odom))
        if evidence_dir is not None:
            folder=Path(evidence_dir);folder.mkdir(parents=True,exist_ok=True)
            latest=rollout.worker.latest()
            if latest is not None and latest.map_cells is not None:
                output=folder/("fine-final-map.npz" if fine_grid else "coarse-final-map.npz")
                cells=rollout.observed if use_global_fixture else latest.map_cells
                origin=(0.,0.) if use_global_fixture else latest.map_origin
                resolution=rollout.resolution if use_global_fixture else latest.map_resolution
                np.savez_compressed(output,cells=cells,
                    origin=np.asarray(origin),resolution=np.asarray(resolution),
                    start=np.asarray((rollout.pose.x,rollout.pose.y,rollout.pose.yaw)),
                    target=np.asarray(rollout.target),body=np.asarray((BODY.front,BODY.rear,BODY.width)),
                    prefer_last_seen=np.asarray(not rollout.worker._last_seen_reached),
                    source_cap=np.asarray(latest.source_cap),source_stamp=np.asarray(latest.source_stamp),
                    status=np.asarray(latest.status),global_status=np.asarray(latest.global_status))
                result["final_map_npz"]=str(output)
        return result
    finally:
        rollout.close()


def inplace_frontier_rollout(*,max_steps=32):
    truth=floor();observed=truth.copy();observed[30:-1,1:-1]=-1
    exact=select_route(observed,(0.,0.),RESOLUTION,(7.9,4.3,0.),(7.9,7.1),BODY,
                       prefer_last_seen=False)
    rollout=Rollout(truth,observed,(7.9,4.3,0.),(7.9,7.1))
    try:
        for _ in range(max_steps):
            rollout.advance(refresh=True)
            if rollout.visits:
                break
            if len(rollout.trace)>=8 and all(abs(r["distance"])+abs(r["angle"])<1e-8
                                            for r in rollout.trace[-8:]):
                break
        return dict(scope="synthetic same-XY frontier geometry, no hardware",
            original_status=exact.status,original_kind=exact.kind,original_poses=len(exact.poses),
            original_goal=exact.goal_xy,original_goal_yaw=exact.poses[-1][2],
            total_translation=sum(abs(r["distance"]) for r in rollout.trace),
            total_angle=sum(r["angle"] for r in rollout.trace),
            final_pose=(rollout.pose.x,rollout.pose.y,rollout.pose.yaw),
            visits=rollout.visits,trace=rollout.trace,selections=rollout.selections)
    finally:
        rollout.close()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    names=("attue/exploration_route.py","attue/exploration_runtime.py","attue/live_planner.py",
           "scripts/audit_exploration_rollout.py")
    base=Path(__file__).resolve().parents[1]
    hashes={name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in names}
    result=dict(source_hashes=hashes,budget=budget_audit(),fine_budget=budget_audit(fine_grid=True),
        partition=partition_rollout(),frontier=inplace_frontier_rollout(),
        fine_partition=partition_rollout(fine_grid=True),
        actual_fine_partition=partition_rollout(fine_grid=True,use_global_fixture=False,
            evidence_dir=args.output.parent/"prefix-atlas"))
    result["source_hashes_after"]={name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in names}
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(output=str(args.output),partition={k:v for k,v in result["partition"].items()
        if k not in ("trace","selections","visits")},frontier={k:v for k,v in result["frontier"].items()
        if k not in ("trace","selections","visits")},fine_partition={k:v for k,v in result["fine_partition"].items()
        if k not in ("trace","selections","visits")})))


if __name__=="__main__":main()
