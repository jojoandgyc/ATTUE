"""Bounded receding-horizon differential-drive worker; no hardware interfaces.

Local depth grids are sampled in the exposure-time axle frame (+x forward,
+y left). Returned paths are in the same continuous odometry epoch as the
bound person's position. Only the first constant-curvature segment is for
execution; subsequent verified poses inform route selection and replanning.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import math

import numpy as np

from .planner import Pose, Segment
from .spatial_frames import apply_planar, inverse_planar
from .swept_geometry import MEASURED_BODY, _intersects, arc_hulls, outside_start


EXPLORATION_ARRIVAL_M = .20
EXPLORATION_YAW_TOL = math.radians(8.)
_EXPLORATION_COST_RING_M = .10
ALIGN_ACTION = "align_visible"
ALIGN_CENTER = .08


@dataclass(frozen=True)
class LocalPlan:
    action: str
    distance_m: float         # signed centreline travel; negative for reverse
    angle_rad: float          # positive turns left
    path_odom: tuple          # checked poses (x metres, y metres, yaw radians)
    cap: int
    epoch: object
    map_stamp: float
    target_stamp: float
    target_id: object
    valid_until: float       # source freshness at handoff; not the execution lease
    pose_odom: tuple
    reason: str
    blocker: object = None    # (kind, map row, map column), when applicable
    decision_stamp: float = 0.  # host monotonic time supplied for this decision
    frame_id: str = "odom"     # path_odom; origin continuity requires matching epoch
    search_anchor: object = None  # (CAP, exposure) of the last independently bound sighting
    authority_stamp: object = None  # real negative observation authorizing search or exploration
    exploration_token: object = None
    search_recovery_at: float | None = None  # recovery boundary crossed only by a stationary scan
    search_deadline_s: float | None = None  # fixed episode deadline, independent of plan freshness
    wheel_search_recovery: bool = False
    bearing_error: float | None = None  # visible RGB centre error, positive right
    bearing_angle_rad: float | None = None  # calibrated RGB centre angle, positive right
    bearing: object = None  # original, bound visible observation
    direct_target_turn: bool = False  # steers toward the target without a known obstruction ahead
    direct_target_translation: bool = False  # ordinary progress toward the following-distance band


def _wrap(a):
    return np.arctan2(np.sin(a),np.cos(a))


def _profiles():
    yield "straight", ((1.20,0.),)
    yield "reverse", ((-.50,0.),)
    for side, sign in (("left",1),("right",-1)):
        for curvature in (.55,1.2,2.25):
            length=min(1.2,math.radians(75)/curvature)
            yield "arc_"+side, ((length,sign*curvature*length),)
        for angle in (22.5,45.,75.,105.):
            yield "pivot_"+side, ((0.,sign*math.radians(angle)),(.72,0.))


@dataclass
class _Template:
    action: str
    points: np.ndarray
    distance: np.ndarray
    angle: np.ndarray
    first_count: int
    full: np.ndarray
    newly_swept: np.ndarray


def _build_template(action,parts,body,x0,x1,y0,y1):
    # Each patch's earliest possible contact with a measured obstacle and
    # earliest entry into space outside the fixed starting chassis are distinct.
    never=np.iinfo(np.int16).max
    full=np.full(x0.size,never,np.int16); swept=full.copy()
    points=[(0.,0.,0.)]; distances=[0.]; angles=[0.]
    start=Pose(*points[0]); first_count=0
    for phase,(distance,angle) in enumerate(parts):
        seg=Segment(distance,angle)
        steps=max(1,math.ceil(abs(distance)/.035),math.ceil(abs(angle)/math.radians(3)))
        for j,(p,hull,pad) in enumerate(arc_hulls(start,seg,steps,body),1):
            step=len(points)
            bounds=(x1>=hull[:,0].min()-pad-1e-10)&(x0<=hull[:,0].max()+pad+1e-10)
            bounds&=(y1>=hull[:,1].min()-pad-1e-10)&(y0<=hull[:,1].max()+pad+1e-10)
            idx=np.flatnonzero(bounds & (full==never))
            full[idx[_intersects(hull,pad,x0[idx],x1[idx],y0[idx],y1[idx],True)]]=step
            idx=np.flatnonzero(bounds & (swept==never))
            hit=outside_start(hull,pad,x0[idx],x1[idx],y0[idx],y1[idx],body)
            swept[idx[hit]]=step
            points.append((p.x,p.y,p.yaw))
            distances.append(distances[-1]+distance/steps); angles.append(angles[-1]+angle/steps)
        if phase==0:
            first_count=steps
        start=p
    return _Template(action,np.array(points),np.array(distances),np.array(angles),first_count,full,swept)


@lru_cache(maxsize=3)
def _library(origin,res,body):
    # A local envelope bounds every template independent of the incoming map size.
    extent=body.radius+1.25+res
    min_c=math.floor((-extent-origin[0])/res); max_c=math.ceil((extent-origin[0])/res)
    min_r=math.floor((-extent-origin[1])/res); max_r=math.ceil((extent-origin[1])/res)
    r,c=np.mgrid[min_r:max_r+1,min_c:max_c+1];r=r.ravel();c=c.ravel()
    x0=origin[0]+c*res; y0=origin[1]+r*res
    templates=tuple(_build_template(name,segs,body,x0,x0+res,y0,y0+res) for name,segs in _profiles())
    # Trim cells unreachable by any template so each frame only fetches the local patch.
    never=np.iinfo(np.int16).max
    used=np.logical_or.reduce([t.full!=never for t in templates])
    for t in templates:
        t.full=t.full[used];t.newly_swept=t.newly_swept[used]
    return r[used],c[used],templates


@lru_cache(maxsize=3)
def _route_geometry(origin,res,body,camera_xy):
    """Cache camera endpoints and collision steps for the installed geometry."""
    _,_,templates=_library(origin,res,body)
    camera_x,camera_y=camera_xy
    offsets=np.r_[0,np.cumsum([len(t.points)-1 for t in templates])]
    points=np.concatenate([t.points[1:] for t in templates])
    x,y,yaw=points.T
    camera_points=np.column_stack((x+np.cos(yaw)*camera_x-np.sin(yaw)*camera_y,
                                  y+np.sin(yaw)*camera_x+np.cos(yaw)*camera_y))
    angle=np.concatenate([t.angle[1:] for t in templates])
    full=np.stack([t.full for t in templates])
    newly_swept=full.copy()
    for index,t in enumerate(templates):
        if t.action=="reverse":
            newly_swept[index]=t.newly_swept
    return offsets,camera_points,yaw,angle,full,newly_swept


class LivePlanner:
    """Single-writer local worker. Warm the static geometric templates at startup."""
    def __init__(self,follow_distance=1.4,*,camera_xy=(1.,0.),body=MEASURED_BODY,map_age=.25,
                 target_age=.35,person_radius=.22):
        # The app's follow range is relative to the camera. In the 2-D map we
        # use horizontal optical-centre-to-target range, independent of the
        # physical collision footprint, the person disk and wheel commands.
        self.follow_distance=float(follow_distance)
        self.camera_xy=tuple(map(float,camera_xy))
        if len(self.camera_xy)!=2 or not all(map(math.isfinite,self.camera_xy)):
            raise ValueError("expected camera horizontal coordinates in the drive-axle frame")
        self.body,self.map_age,self.target_age,self.person_radius=body,map_age,target_age,person_radius
        if (not all(map(math.isfinite,(follow_distance,map_age,target_age,person_radius))) or
                min(map_age,target_age)<=0 or person_radius<=0 or follow_distance<=person_radius):
            raise ValueError("invalid metric or time limits")
        self._last=None
        self._epoch=None
        self._latest=float("-inf")

    def warmup(self,origin,resolution):
        origin=tuple(map(float,origin)); res=float(resolution)
        if len(origin)!=2 or not all(map(math.isfinite,origin)) or not math.isfinite(res) or res<.015:
            raise ValueError("use a finite grid origin and resolution >= .015 m")
        result=_library(origin,res,self.body)
        _route_geometry(origin,res,self.body,self.camera_xy)
        return result

    def plan(self,static,dynamic,*,origin,resolution,pose_odom,cap,epoch,map_stamp,target_odom,
             target_id,target_stamp,now,target_epoch=None,current_grid=None,search=None,turn_remaining=None,
             navigation=None, preview_map_age=None):
        """One map exposure and a proven bound target; times are host monotonic seconds."""
        pose=tuple(map(float,pose_odom)); now=float(now); map_stamp=float(map_stamp)
        target_stamp=float(target_stamp) if target_stamp is not None else float("-inf")
        if len(pose)!=3 or not all(map(math.isfinite,(*pose,now,map_stamp))):
            raise ValueError("invalid exposure time or odometry pose")
        map_age = self.map_age
        if preview_map_age is not None:
            if (search is not None or navigation is not None
                    or not self.map_age <= preview_map_age <= self.target_age):
                raise ValueError("invalid visible follow preview window")
            map_age = preview_map_age
        deadline=min(map_stamp+map_age,target_stamp+self.target_age) if math.isfinite(target_stamp) else now
        if navigation is not None:
            if (search is not None or navigation.identity != target_id
                    or navigation.anchor_stamp != target_stamp
                    or not all(map(math.isfinite,(navigation.loss_stamp,navigation.expires_at)))
                    or not target_stamp < navigation.loss_stamp <= now < navigation.expires_at):
                raise ValueError("invalid exploration episode evidence")
            deadline=min(map_stamp+self.map_age,navigation.loss_stamp+self.target_age,navigation.expires_at)
            goal_yaw=getattr(navigation,"yaw_odom",None)
            if goal_yaw is not None:
                goal_yaw=float(goal_yaw)
                if not math.isfinite(goal_yaw):
                    raise ValueError("invalid exploration goal heading")
        if search is not None:
            if (search.identity!=target_id or search.direction not in (-1,0,1) or search.anchor_s!=target_stamp
                    or not math.isfinite(search.loss_s) or not target_stamp < search.loss_s <= now
                    or turn_remaining is None or not math.isfinite(turn_remaining)):
                raise ValueError("invalid loss search evidence")
            deadline = min(map_stamp+self.map_age, search.loss_s+self.target_age,
                           target_stamp+search.duration_s)
        def result(action="hold",dist=0.,angle=0.,path=(),reason="no_viable_sweep",blocker=None):
            return LocalPlan(action,float(dist),float(angle),tuple(path),cap,epoch,map_stamp,target_stamp,target_id,
                             deadline,pose,reason,blocker,now,
                             search_anchor=search.anchor if search else navigation.anchor if navigation else None,
                             authority_stamp=(navigation.loss_stamp if navigation else
                                              search.loss_s if search and getattr(search, "edge_only", False) else None),
                             exploration_token=navigation.token if navigation else None,
                             search_deadline_s=search.anchor_s+search.duration_s if search else None)
        if target_id is None or (target_odom is None and search is None):
            self._last=None
            return result(reason="no_bound_target")
        if epoch is None or (target_epoch is not None and target_epoch!=epoch):
            self._last=None
            return result(reason="epoch_mismatch")
        if self._epoch==epoch and map_stamp<self._latest:
            return result(reason="older_map")
        if not math.isfinite(target_stamp) or now<max(map_stamp,target_stamp) or now>=deadline:
            return result(reason="stale_or_future_observation")
        self._epoch,self._latest=epoch,map_stamp
        static=np.asarray(static); dynamic=np.asarray(dynamic)
        if (static.ndim!=2 or not static.size or static.dtype.kind!="i" or static.min() < -1 or
                static.max()>1 or dynamic.shape!=static.shape or dynamic.dtype!=np.bool_):
            raise ValueError("expected coincident static int -1/0/1 and dynamic bool grids")
        # The current exposure is independent of operator clearance or transferred history.
        if current_grid is None:
            current = static
            has_observation = (current >= 0).any() or dynamic.any()
        else:
            current = np.asarray(current_grid)
            if (current.shape != static.shape or current.dtype.kind != "i"
                    or current.min() < -1 or current.max() > 1):
                raise ValueError("expected a coincident current depth grid with codes -1/0/1")
            has_observation = (current >= 0).any()
        if not has_observation:
            self._last=None
            return result(reason="no_current_depth_evidence")
        rr,cc,templates=self.warmup(origin,resolution)
        inside=(rr>=0)&(rr<static.shape[0])&(cc>=0)&(cc<static.shape[1])
        r,c=rr.clip(0,static.shape[0]-1),cc.clip(0,static.shape[1]-1)
        contacts=((static[r,c]==1)|(current[r,c]==1))&inside
        people=dynamic[r,c]&inside
        measured=contacts|people|~inside
        # A depth hole contributes neither clearance nor a collision endpoint.
        def turn_blockers(t):
            return np.where(measured,t.full,32767)
        if search is not None:
            # Compare full in-place sweeps when a centred disappearance had no
            # directional evidence. Yield only the next short segment. Equal
            # clearances choose left; Navigation latches the first chosen side.
            available = min(search.max_turn,max(0.,turn_remaining))
            if available < math.radians(3.)-1e-9:
                return result(reason="search_angle_complete")
            best = None
            for direction in ((search.direction,) if search.direction else (1,-1)):
                name = "left" if direction>0 else "right"
                t = next(t for t in templates if t.action=="pivot_"+name
                         and abs(t.angle[t.first_count])>=search.max_turn)
                stop = min(t.first_count,int(turn_blockers(t).min())-1)
                angles = abs(t.angle[:t.first_count+1])
                reach = min(stop,int(np.searchsorted(angles,available+1e-9,side="right"))-1)
                if reach>0 and (best is None or angles[reach]>best[0]+1e-9):
                    n=min(reach,int(np.searchsorted(angles,math.radians(22.5),side="right"))-1)
                    best=(angles[reach],name,t,n)
            if best is None:
                return result(reason="search_sweep_blocked")
            _,name,t,n=best
            angle=float(t.angle[n])
            path=tuple((pose[0],pose[1],pose[2]+float(a)) for a in t.angle[:n+1])
            return result("search_"+name,0.,angle,path,"target_loss_search")
        xy=np.asarray(target_odom,float)
        if xy.shape!=(2,) or not np.isfinite(xy).all():
            raise ValueError("invalid bound target coordinates")
        co,si=math.cos(pose[2]),math.sin(pose[2])
        tx,ty=apply_planar(inverse_planar(pose),xy)
        camera_xy = (0.,0.) if navigation is not None else self.camera_xy
        camera_x,camera_y=camera_xy
        follow_distance = _EXPLORATION_COST_RING_M if navigation is not None else self.follow_distance
        separation=math.hypot(tx-camera_x,ty-camera_y)
        initial_bearing=math.atan2(ty-camera_y,tx-camera_x)
        if navigation is not None and separation <= EXPLORATION_ARRIVAL_M:
            heading_error=0. if goal_yaw is None else math.remainder(goal_yaw-pose[2],2*math.pi)
            if abs(heading_error)<=EXPLORATION_YAW_TOL:
                self._last=None
                return result(reason="exploration_waypoint_reached")
            # Reaching an observation position does not complete a frontier
            # pose until its view heading is reached. Admit only a short pure
            # pivot, checking the whole long chassis against every real hit.
            name="left" if heading_error>0 else "right"
            t=next(t for t in templates if t.action=="pivot_"+name)
            maximum=min(abs(heading_error),math.radians(22.5))
            n=min(t.first_count,int(np.searchsorted(abs(t.angle[:t.first_count+1]),
                      maximum+1e-9,side="right"))-1)
            blocked=turn_blockers(t)
            k=int(np.argmin(blocked))
            n=min(n,int(blocked[k])-1)
            obstacle=None
            if blocked[k]<=1:
                kind=("outside_map" if not inside[k] else "dynamic" if people[k] else "occupied")
                obstacle=(kind,int(rr[k]),int(cc[k]))
            if n<=0:
                self._last=None
                return result(reason="exploration_observation_turn_blocked",blocker=obstacle)
            angle=float(t.angle[n])
            path=tuple((pose[0],pose[1],pose[2]+float(a)) for a in t.angle[:n+1])
            plan=result(t.action,0.,angle,path,"exploration_observation_turn")
            self._last=plan
            return plan
        if (navigation is None and abs(separation-follow_distance)<=.07
                and abs(initial_bearing)<math.radians(12)):
            return result(reason="following_distance")
        res=float(resolution)
        cx=origin[0]+(cc+.5)*res;cy=origin[1]+(rr+.5)*res
        person=(np.maximum(abs(cx-tx)-res/2,0)**2+np.maximum(abs(cy-ty)-res/2,0)**2<=self.person_radius**2)
        if navigation is not None:
            # The waypoint is not a newly detected person. Actual people stay
            # in the independent dynamic layer and current measured contacts.
            person[:]=False
        offsets,camera_points,yaw,angle,full,newly_swept=_route_geometry(
            tuple(map(float,origin)),res,self.body,camera_xy)
        camera_dx=tx-camera_points[:,0]
        camera_dy=ty-camera_points[:,1]
        all_remaining=np.hypot(camera_dx,camera_dy)
        all_heading=abs(_wrap(np.arctan2(camera_dy,camera_dx)-yaw))
        all_loss=abs(all_remaining-follow_distance)+.30*all_heading+.06*abs(angle)
        person_steps=newly_swept if tx>=self.body.front else full
        touches=np.minimum(np.where(measured,full,32767),np.where(person,person_steps,32767))
        first_contacts=np.argmin(touches,axis=1)
        last=self._last
        continuing=(last is not None and (last.epoch,last.target_id)==(epoch,target_id)
                    and last.map_stamp<=map_stamp and now<last.valid_until)
        best=None
        pivot_fallback=None
        failed=[]
        for index,t in enumerate(templates):
            # Reversing straight away from a person ahead increases nose
            # separation. The modelled person disk can already touch the nose;
            # retain all genuine measured contacts and check every new rear cell.
            k=int(first_contacts[index])
            end=min(len(t.points)-1,int(touches[index,k])-1)
            if end<=0:
                kind="outside_map" if not inside[k] else "dynamic" if people[k] or person[k] else "occupied"
                failed.append((t.action,(kind,int(rr[k]),int(cc[k]))))
                continue
            if t.action=="reverse" and separation>=follow_distance-.07:
                continue
            if separation<follow_distance-.07 and t.action not in ("reverse","pivot_left","pivot_right"):
                continue
            dd=t.distance[1:end+1]; aa=t.angle[1:end+1]
            selected=slice(offsets[index],offsets[index]+end)
            remaining=all_remaining[selected]
            heading=all_heading[selected]
            # Optimise observed progress toward the follow ring, then heading.
            # Pivots can see a clear outgoing lane in phase two. Bias against a
            # short straight prefix ending at a collision when a bypass exists.
            loss=all_loss[selected]
            if end<len(t.points)-1 and (contacts[k] or people[k] or person[k]):
                # Choose a route with usable onward travel over a short approach
                # that ends against a known obstacle. This is a ranking cost;
                # it adds no thickness to the vehicle or collision layer.
                available=abs(t.distance[end]-dd)+self.body.radius*abs(t.angle[end]-aa)
                loss+=np.maximum(0.,.32-available)
            if t.action.startswith("pivot"):
                loss+=.07
            if continuing and t.action==last.action:
                loss-=.025
                if t.action.startswith("arc") and abs(last.distance_m)>1e-6:
                    loss+=.018*abs(t.angle[t.first_count]/t.distance[t.first_count]-
                                  last.angle_rad/last.distance_m)
            pick=int(np.argmin(loss))+1
            progress=abs(separation-follow_distance)-abs(remaining[pick-1]-follow_distance)
            if (t.action.startswith("pivot") and separation<follow_distance-.07 and
                    heading[min(pick,t.first_count)-1]>=abs(initial_bearing)-.02):
                continue
            if t.action.startswith("pivot") and pick<=t.first_count and progress<1e-6:
                # Retain an observed turn to gain new evidence if all
                # target-progressing translations and directed pivots fail.
                if abs(t.angle[pick])<math.radians(9):
                    n=min(end,t.first_count)
                    n=min(n,int(np.searchsorted(abs(t.angle[:n+1]),math.radians(22.5))))
                    if n and abs(t.angle[n])>=math.radians(9):
                        rank=(round(abs(t.angle[n]),7),int(continuing and last.action==t.action),
                              -heading[n-1])
                        if pivot_fallback is None or rank>pivot_fallback[0]:
                            pivot_fallback=(rank,t,n)
                    continue
            if abs(t.distance[pick])>.001 and progress<-.02:
                continue
            value=float(loss[pick-1])
            if best is None or value<best[0]:
                best=(value,t,pick)
        observation_turn = best is None
        if observation_turn and pivot_fallback is not None:
            best=pivot_fallback
        if best is None:
            self._last=None
            straight=next((v for name,v in failed if name=="straight"),None)
            return result(blocker=straight)
        _,t,count=best
        first=min(t.first_count,count)
        path=tuple((pose[0]+co*x-si*y,pose[1]+si*x+co*y,pose[2]+a)
                   for x,y,a in t.points[:count+1])
        plan=result(t.action,t.distance[first],t.angle[first],path,"collision_checked_route")
        if navigation is None and not observation_turn:
            facing_target=plan.angle_rad*initial_bearing>0
            clearance=t if t.action=="reverse" else templates[0]
            # A short rear map already bounds the approved reverse segment.
            # Only measured contacts distinguish a reverse from ordinary follow.
            occupied=contacts|people if t.action=="reverse" else measured
            hit=clearance.full[occupied]
            gap=follow_distance-separation if t.action=="reverse" else separation-follow_distance
            lookahead=min(.50 if t.action=="reverse" else .80,max(0.,gap)+.22)
            first_hit=(abs(clearance.distance[min(int(hit.min()),len(clearance.distance)-1)])
                       if len(hit) else math.inf)
            if first_hit>lookahead:
                straight_to_target=t.action=="straight" and abs(initial_bearing)<math.radians(12.)
                direct_translation=bool(plan.distance_m) and (
                    straight_to_target or t.action=="reverse" or facing_target)
                if direct_translation and t.action!="reverse":
                    # A clear straight corridor alone does not distinguish a
                    # goal arc from a wider arc chosen to bypass a side hit.
                    observed=contacts|people
                    direct_translation=not any(
                        np.any(other.full[observed]<np.searchsorted(other.distance,lookahead,side="right"))
                        for other in templates if other.action.startswith("arc_")
                        and other.angle[-1]*initial_bearing>0)
                plan=replace(plan,direct_target_turn=facing_target,
                             direct_target_translation=direct_translation)
        self._last=plan
        return plan
