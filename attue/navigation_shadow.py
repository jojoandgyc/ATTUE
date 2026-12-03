"""Replay registered depth, selected people and local routes with no actuator interface.

A provider factory(run: Path) returns a callable(frame: MapFrame) -> Layers or
(static, dynamic). Arrays use the current drive-axle frame: rows +y left,
columns +x forward; static -1/0/1 and dynamic bool (True means occupied).
The caller schedules precomputed sensor evidence by its recorded availability.
"""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from importlib import import_module
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .history_map import HistoryMap
from .planner import Action, Footprint, Grid, Plan, Pose, Segment, plan_follow
from .route_probe import observed_prefix


BODY = Footprint(1.12,.15,.62)
MAP_AGE = .25
TARGET_AGE = .35
ROUTE_AGE = .65


@dataclass(frozen=True)
class MapFrame:
    cap: int
    camera_generation: int
    epoch: int
    depth_host_s: float
    pose: tuple
    grid: np.ndarray
    origin: tuple
    resolution: float
    pair_host_s: float
    color_device_us: int
    depth_device_us: int


@dataclass(frozen=True)
class Layers:
    static: np.ndarray
    dynamic: np.ndarray


def compose(layers,frame):
    if not isinstance(layers,Layers):
        layers=Layers(*layers)
    static,dynamic=np.asarray(layers.static),np.asarray(layers.dynamic)
    if (static.shape!=frame.grid.shape or dynamic.shape!=static.shape or dynamic.dtype!=np.bool_
            or not np.issubdtype(static.dtype,np.signedinteger) or not np.isin(static,(-1,0,1)).all()):
        raise ValueError("invalid static/dynamic map layout")
    return np.where(dynamic,1,static).astype(np.int8), int(dynamic.sum())


def history_provider(res):
    memory=HistoryMap(res,5.,18.)
    def consume(f):
        memory.update(f.depth_host_s,f.pose,f.grid,f.origin,f.epoch)
        local=memory.view(f.depth_host_s,f.pose,f.grid.shape,f.origin)
        return Layers(local,np.zeros_like(local,dtype=bool))
    return consume


def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))


def in_world(vehicle,p):
    x,y,a=vehicle
    c,s=math.cos(a),math.sin(a)
    return Pose(x+c*p.x-s*p.y,y+s*p.x+c*p.y,wrap(a+p.yaw))


def in_body(vehicle,p):
    x,y,a=vehicle
    c,s=math.cos(a),math.sin(a)
    dx,dy=p.x-x,p.y-y
    return Pose(c*dx+s*dy,-s*dx+c*dy,wrap(p.yaw-a))


@dataclass(frozen=True)
class Target:
    identity: tuple
    cap: int
    stamp: float
    available: float
    epoch: int
    xy_world: tuple


@dataclass(frozen=True)
class StoredRoute:
    generation: int
    epoch: int
    cap: int
    stamp: float
    identity: tuple
    target_world: tuple
    points_world: tuple
    checked: bool


def limits(f,target,now):
    if now<f.depth_host_s or now-f.depth_host_s>MAP_AGE:
        return "map_expired"
    if target is None:
        return "no_bound_target"
    if target.epoch!=f.epoch:
        return "target_epoch_changed"
    if now<target.available or now<target.stamp or now-target.stamp>TARGET_AGE:
        return "target_expired_or_unpublished"
    return None


def collision_grid(cells,f,target):
    """Observed map plus a moving target disk; cell edges touching the disk are occupied."""
    x,y=target
    rows,cols=np.ogrid[:cells.shape[0],:cells.shape[1]]
    r=f.resolution
    dx=np.maximum(0.,np.abs(f.origin[0]+(cols+.5)*r-x)-r/2)
    dy=np.maximum(0.,np.abs(f.origin[1]+(rows+.5)*r-y)-r/2)
    filled=np.where(dx*dx+dy*dy<=.22**2,1,cells)
    return Grid.from_cells(filled,r)


def from_samples(points):
    pieces=[]
    for p,q in zip(points,points[1:]):
        angle=wrap(q.yaw-p.yaw)
        c,s=math.cos(p.yaw+angle/2),math.sin(p.yaw+angle/2)
        dx,dy=q.x-p.x,q.y-p.y
        chord=c*dx+s*dy
        if abs(-s*dx+c*dy)>1e-5 or chord < -1e-7:
            raise ValueError("non-differential-drive archived path segment")
        pieces.append(Segment(max(0.,chord)/np.sinc(angle/(2*math.pi)),angle))
    return pieces


def connector(p):
    """Exact forward arc to a former route pose, followed by a bounded heading correction."""
    chord=math.hypot(p.x,p.y)
    if chord<1e-7:
        return [Segment(0.,p.yaw)] if abs(p.yaw)<=math.radians(15) else None
    turn=2*math.atan2(p.y,p.x)
    correction=wrap(p.yaw-turn)
    if p.x<=0 or chord>.25 or abs(turn)>math.radians(60) or abs(correction)>math.radians(20):
        return None
    return [Segment(chord/np.sinc(turn/(2*math.pi)),turn),Segment(0.,correction)]


def prefix_parts(parts,length=.16):
    picked=[]
    for seg in parts:
        distance=seg.distance+BODY.radius*abs(seg.angle)
        if distance<1e-8: continue
        frac=min(1.,length/distance)
        picked.append(Segment(seg.distance*frac,seg.angle*frac))
        length-=distance*frac
        if length<1e-8: break
    return picked


def inspect_path(grid,f,parts):
    start=Pose(-f.origin[0],-f.origin[1],0.)
    plan=Plan("found",start,(Action("recheck",tuple(parts),0,0,0),),0)
    result,states=observed_prefix(grid,plan,BODY,new_area=True)
    hit=result["first_blocker"]
    return dict(clear=hit is None,reason=hit["kind"] if hit else "swept_prefix_clear",
                blocking_cell=hit.get("cell_rc") if hit else None,
                checked_m=result["distance_m"],checked_deg=result["absolute_turn_deg"],
                checked_body_path=[[p.x+f.origin[0],p.y+f.origin[1],p.yaw] for p in states])


def recheck(route,f,target,now,grid,*,geometry_only=False):
    if not route: return dict(clear=False,reason="no_prior_route")
    out=dict(clear=False,prior_cap=route.cap,prior_checked=route.checked)
    if (route.generation,route.epoch)!=(f.camera_generation,f.epoch):
        return dict(out,reason="route_epoch_changed")
    points=[in_body(f.pose,p) for p in route.points_world]
    out.update(transformed_start_xy_yaw=[points[0].x,points[0].y,points[0].yaw],
               transformed_end_xy_yaw=[points[-1].x,points[-1].y,points[-1].yaw],
               car_yaw_change_deg=-math.degrees(points[0].yaw),
               old_path_contains_bend=any(abs(wrap(b.yaw-a.yaw))>1e-6 and math.hypot(b.x-a.x,b.y-a.y)>1e-6
                                          for a,b in zip(points,points[1:])))
    failure=("no_bound_target" if target is None else None) if geometry_only else limits(f,target,now)
    if failure: return dict(out,reason=failure)
    if route.identity!=target.identity: return dict(out,reason="identity_changed")
    if not geometry_only and now-route.stamp>ROUTE_AGE: return dict(out,reason="route_expired")
    if math.dist(route.target_world,target.xy_world)>.35: return dict(out,reason="target_moved")
    close=min(range(len(points)),key=lambda i:math.hypot(points[i].x,points[i].y)+.15*abs(points[i].yaw))
    if math.hypot(points[close].x,points[close].y)>.25: return dict(out,reason="off_previous_path")
    first_hit=None
    candidates=0
    for i in range(close,len(points)-1):
        lead=connector(points[i])
        if lead is None: continue
        suffix=prefix_parts(from_samples(points[i:]))
        if not suffix: continue
        result=inspect_path(grid,f,lead+suffix)
        candidates+=1
        attempt=dict(out,**{k:v for k,v in result.items() if k!="clear"},clear=result["clear"],
                     suffix_index=i,connector_m=sum(x.distance for x in lead))
        if result["clear"]:
            return dict(attempt,rejoin_candidates_checked=candidates)
        if first_hit is None:
            first_hit=attempt
    if first_hit is not None:
        return dict(first_hit,rejoin_candidates_checked=candidates)
    return dict(out,reason="no_feasible_rejoin")


def search(f,cells,local_target,target,now,budget,*,contact_grid=None):
    """A speculative whole path may provide only a strictly observed short prefix."""
    start=Pose(-f.origin[0],-f.origin[1],0.)
    tgt=(local_target[0]-f.origin[0],local_target[1]-f.origin[1])
    observed=Grid.from_cells(cells,f.resolution)
    strict=plan_follow(observed,start,tgt,BODY,max_expansions=budget)
    chosen=strict
    if strict.status!="found":
        chosen=plan_follow(Grid.from_cells(np.maximum(cells,0),f.resolution),start,tgt,BODY,max_expansions=budget)
    state=dict(strict=strict.status,candidate=chosen.status,expanded=chosen.expanded)
    if chosen.status!="found" or not chosen.actions:
        return None,dict(state,reason="no_path" if chosen.status!="found" else "at_standoff")
    parts=[seg for action in chosen.actions for seg in action.segments]
    if contact_grid is None:
        contact_grid=collision_grid(cells,f,local_target)
    check=inspect_path(contact_grid,f,prefix_parts(parts))
    points=[in_world(f.pose,Pose(p.x+f.origin[0],p.y+f.origin[1],p.yaw)) for p in chosen.sample(.04)]
    stored=StoredRoute(f.camera_generation,f.epoch,f.cap,f.depth_host_s,target.identity,
                       target.xy_world,tuple(points),check["clear"])
    state.update(check)
    state.update(actions=[a.kind for a in chosen.actions],world_path=[[p.x,p.y,p.yaw] for p in points])
    return stored,state


def unique(table,key,value):
    if key in table and table[key]!=value: table[key]=None
    else: table[key]=value


def raw_clocks(run):
    registration, targets, ranges={}, {}, {}
    identity_log=[]
    with (run/"events.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            e=json.loads(line); kind=e.get("event")
            if kind=="camera_registered_pair" and e.get("status")=="published":
                unique(registration,(e.get("capture_generation"),e.get("source_monotonic"),
                       e.get("color_device_us"),e.get("depth_device_us")),e.get("registered_published_monotonic"))
            if kind=="target":
                t=e["target"]; seq=(t.get("capture_id"),t.get("captured_at"))
                stamps=e.get("target_published_at")
                ident=tuple(str(t.get(k)) for k in ("session_id","binding","track_id"))
                good=(t.get("detected") is True and t.get("provisional") is False
                      and t.get("status")=="following" and not t.get("ambiguous") and not t.get("occluded")
                      and not (e.get("correction") or {}).get("pending"))
                unique(targets,seq,(stamps,ident,good))
                if stamps is not None: identity_log.append((stamps,int(t["capture_id"]),ident,good))
            if kind=="range":
                r=e["range"]
                unique(ranges,(r.get("capture_id"),r.get("roi_timestamp")),e.get("emitted_at"))
    return registration,targets,ranges,sorted(identity_log)


def frame_rows(path):
    with path.open(encoding="utf8",newline="") as f:
        table={}
        for r in csv.DictReader(f):
            key=int(r["capture_id"])
            if key in table: raise ValueError("repeated CAP; select one camera generation before replay")
            table[key]=r
        return table


def select_warmup(rows,first,last,start_s,warmup_s):
    """History only before the evaluation boundary, in the first evaluation frame's epoch."""
    eval_rows=[r for r in rows if first<=r.cap<=last]
    if not eval_rows: raise ValueError("no supported depth/pose frames in evaluated CAP interval")
    first_epoch=eval_rows[0].camera_generation,eval_rows[0].odom_epoch
    warm=[r for r in rows if r.cap<first and start_s-warmup_s<=r.exposure_s<start_s
          and (r.camera_generation,r.odom_epoch)==first_epoch]
    return warm,eval_rows


def run_shadow(run,products,trajectory,first,last,identity,provider_name,budget,warmup_s=5.):
    from .history_stream_replay import inputs,timing_ms
    framelog=frame_rows(products/"perception/frames.csv")
    all_rows=[r for c,r in framelog.items() if first<=c<=last]
    if len(all_rows)<2: raise ValueError("need at least two camera captures in the evaluated interval")
    start_s=min(float(x["sampled_at"]) for x in all_rows)
    loaded,res,origin,_,unsupported=inputs(run,products/"perception/snapshots.npz",trajectory,
                                          min(framelog),last,last-min(framelog)+1)
    warm,rows=select_warmup(loaded,first,last,start_s,warmup_s)
    registration,targets,ranges,identity_log=raw_clocks(run)
    if provider_name=="history": provider=history_provider(res)
    else:
        mod,func=provider_name.split(":")
        provider=getattr(import_module(mod),func)(run)
    decisions=[]
    last_target=previous=None
    free_at=map_free=-math.inf
    prior_geometry=None
    for r in warm+rows:
        v=framelog[r.cap]; pair=float(v["sampled_at"])
        f=MapFrame(r.cap,r.camera_generation,r.odom_epoch,r.exposure_s,r.pose,r.grid,origin,res,
                   pair,r.color_us,r.device_us)
        reg=registration.get((f.camera_generation,pair,f.color_device_us,f.depth_device_us))
        tev=targets.get((f.cap,pair)); pub=tev[0] if tev else None
        row=dict(cap=f.cap,camera_generation=f.camera_generation,epoch=f.epoch,pose=f.pose,pose_source=r.pose_source,
                 depth_host_s=f.depth_host_s,color_device_us=f.color_device_us,depth_device_us=f.depth_device_us,
                 pair_host_s=pair,registered_published_s=reg,target_published_s=pub,target_status=v["target_status"],
                 registered_latency_ms=(reg-f.depth_host_s)*1000 if reg is not None else None,
                 target_publish_from_color_ms=(pub-pair)*1000 if pub is not None else None)
        if r.cap>=first: decisions.append(row)
        if reg is None or reg<f.depth_host_s:
            row["reason"]="missing_registration_clock"; previous=last_target=None; continue
        ready=max(reg,pub if pub is not None else reg)
        qualified=(v["target_status"]=="valid" and tev is not None and pub is not None and tev[2]
                   and identity==tev[1] and identity==tuple(v[k] for k in ("target_session_id","target_binding","target_track_id")))
        if qualified and v["range_reference_m"]:
            range_pub=ranges.get((f.cap,pair))
            row["range_event_s"]=range_pub
            qualified=range_pub is not None
            if qualified: ready=max(ready,range_pub)
        if qualified:
            point=in_world(f.pose,Pose(float(v["target_x_m"]),float(v["target_y_m"]),0))
            last_target=Target(identity,f.cap,f.depth_host_s,ready,f.epoch,(point.x,point.y))
        # Separate observation/map and navigation workers. The default evidence
        # provider joins dynamic boxes as of RGB-D registration. The archived
        # baseline grid may already contain same-CAP human classification.
        map_input=reg if provider_name=="attue.evidence_map:factory" else max(reg,pub or reg)
        work_start=max(map_input,map_free)
        started=perf_counter()
        cells,ndynamic=compose(provider(f),f)
        map_ms=(perf_counter()-started)*1000
        map_free=work_start+map_ms*.001
        now=max(map_free,ready,free_at)
        # A recorded loss/rebinding takes effect at its actual publication even
        # if its CAP had no saved metric depth. Ignore future exposures here.
        if last_target and any(last_target.available<=ts<=now and last_target.cap<=cap<=f.cap
                               and (ident!=identity or not good) for ts,cap,ident,good in identity_log):
            last_target=None
            previous=None
        row.update(target_used_cap=last_target.cap if last_target else None,known_cells=int((cells!=-1).sum()),
                   dynamic_cells=ndynamic,map_compute_ms=map_ms,input_available_s=ready,
                   simulated_map_ready_s=map_free,map_input_s=map_input,plan_input_s=now,
                   target_metric_available_s=last_target.available if last_target else None,
                   input_queue_ms=(work_start-map_input)*1000)
        if hasattr(provider,"last_evidence"): row["map_evidence"]=dict(provider.last_evidence)
        fail=limits(f,last_target,now)
        if fail:
            row.update(reason=fail,continuation={"clear":False,"reason":fail if previous else "no_prior_route"},
                       planner_compute_ms=0.,shadow_output_s=now,exposure_to_shadow_output_ms=(now-f.depth_host_s)*1000)
            free_at=now
            if not qualified or last_target is None: continue
        # Even a stale same-CAP map/person can diagnose the geometry. Keep this
        # counterfactual's execution time out of the time-valid worker schedule.
        local=in_body(f.pose,Pose(*last_target.xy_world,0))
        started=perf_counter()
        grid=collision_grid(cells,f,(local.x,local.y))
        check=recheck(previous,f,last_target,now,grid)
        row["continuation"]=check
        if check["clear"] and previous.checked:
            result={"reason":"prior_route_revalidated"}
        else:
            stored,result=search(f,cells,(local.x,local.y),last_target,now,budget,contact_grid=grid)
        elapsed=perf_counter()-started
        if prior_geometry is not None:
            row["prior_geometry_diagnostic"]=recheck(prior_geometry,f,last_target,now,grid,geometry_only=True)
        if result["reason"]!="prior_route_revalidated":
            prior_geometry=stored
            if not fail: previous=stored
        if fail:
            row.update(diagnostic_search=result,diagnostic_compute_ms=elapsed*1000)
            continue
        free_at=now+elapsed
        late=limits(f,last_target,free_at)
        if result["reason"]=="prior_route_revalidated" and free_at-previous.stamp>ROUTE_AGE:
            late="route_expired_during_recheck"
        if last_target and any(now<ts<=free_at and last_target.cap<=cap<=f.cap and (ident!=identity or not good)
                               for ts,cap,ident,good in identity_log):
            late="identity_withdrawn_during_planning"
            previous=None
        if late and previous:
            previous=StoredRoute(previous.generation,previous.epoch,previous.cap,previous.stamp,
                                 previous.identity,previous.target_world,previous.points_world,False)
        reason=late or result["reason"]
        row.update(search=result,reason=reason,planner_compute_ms=elapsed*1000,shadow_output_s=free_at,
                   exposure_to_shadow_output_ms=(free_at-f.depth_host_s)*1000,
                   eligible_shadow_prefix=(not late and result["reason"] in ("swept_prefix_clear","prior_route_revalidated")))
    span=max(float(x["sampled_at"]) for x in all_rows)-min(float(x["sampled_at"]) for x in all_rows)
    depth_count=sum(bool(x["grid_index"]) for x in all_rows)
    for row in decisions:
        row["eligible_plan_shadow_publication_s"]=row.get("shadow_output_s") if row.get("eligible_shadow_prefix") else None
    searches=[r for r in decisions if "search" in r or "diagnostic_search" in r]
    geometry=[r.get("search") or r.get("diagnostic_search") for r in searches]
    probes=[r["prior_geometry_diagnostic"] for r in decisions if "prior_geometry_diagnostic" in r]
    return dict(run=run.name,trajectory=str(trajectory),first_requested=first,last_requested=last,
                geometry_m=dict(width=BODY.width,front=BODY.front,rear=BODY.rear),identity=identity,
                map_provider=provider_name,raw_capture_count=len(all_rows),raw_capture_hz=(len(all_rows)-1)/span,
                saved_depth_count=depth_count,saved_depth_density_hz=depth_count/span,matched_depth_pose_count=len(rows),
                unsupported=[cap for cap in unsupported if first<=cap<=last],
                warmup=dict(window_s=warmup_s,evaluation_start_host_s=start_s,
                            source_caps=[w.cap for w in warm],source_depth_host_s=[w.exposure_s for w in warm],
                            first_evaluation_epoch=rows[0].odom_epoch),
                observed_span_s=span,cohort="all archived depth grids in requested CAP range, with earlier same-epoch warm-up",
                timing="registered/target/range times recorded. Ready/output = recorded availability plus "
                       "board replay compute with parallel map and target availability and serialized navigation jobs. "
                       "Geometric-only diagnostics do not occupy the navigation worker. Live VIO publication and grid construction latency unavailable. "
                       "Precomputed grids are already paired; YOLO timings come from the historical tracker.",
                routes_actuated=False,eligibility="0.25 s map, 0.35 s target, 0.65 s old route; 0.16 m of "
                "combined translation plus chassis-radius times angle, followed-world arc with swept reconnect",
                strict_whole_routes=sum(g.get("strict")=="found" and bool(g.get("world_path")) for g in geometry),
                geometry_prefixes_completing_check=sum(g.get("clear") is True for g in geometry),
                geometry_prefixes_with_any_progress=sum(g.get("checked_m",0)>0 or g.get("checked_deg",0)>0 for g in geometry),
                geometry_searches=len(searches),same_cap_target_depth=sum(
                    r["target_status"]=="valid" and r["target_published_s"] is not None for r in decisions),
                diagnostic_only_searches=sum("diagnostic_search" in r for r in decisions),
                old_curve_geometry_rechecks=sum(p.get("old_path_contains_bend",False) for p in probes),
                old_curve_geometry_reasons=dict(Counter(p["reason"] for p in probes if p.get("old_path_contains_bend"))),
                map_to_shadow_end_from_called_planner_ms=timing_ms(
                    [r["planner_compute_ms"] for r in decisions if r.get("planner_compute_ms",0)>0]),
                reasons=dict(Counter(r["reason"] for r in decisions)),actual_revalidations=sum(
                    r.get("reason")=="prior_route_revalidated" for r in decisions),
                eligible_shadow_prefixes=sum(bool(r.get("eligible_shadow_prefix")) for r in decisions),
                latency_ms={k:timing_ms([r[k] for r in decisions if r.get(k) is not None]) for k in
                            ("registered_latency_ms","target_publish_from_color_ms","map_compute_ms",
                             "planner_compute_ms","exposure_to_shadow_output_ms")},decisions=decisions)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","products","trajectory"): p.add_argument(name,type=Path)
    p.add_argument("--caps",nargs=2,type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--identity",nargs=3,default=["1","1","1"])
    p.add_argument("--map-provider",default="attue.evidence_map:factory")
    p.add_argument("--budget",type=int,default=350)
    p.add_argument("--warmup-s",type=float,default=5.,help="prior same-epoch seconds processed before reported CAP range")
    a=p.parse_args(argv)
    if a.budget<1 or a.caps[1]<a.caps[0] or not math.isfinite(a.warmup_s) or a.warmup_s<0:
        p.error("invalid search budget, warm-up or CAP range")
    report=run_shadow(a.run,a.products,a.trajectory,*a.caps,tuple(a.identity),a.map_provider,a.budget,a.warmup_s)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("decisions","timing","eligibility")}))


if __name__=="__main__":
    main()
