"""Read-only body-frame follow preview. Cannot create a Route or write motors."""
from dataclasses import dataclass
import math
from types import SimpleNamespace

import numpy as np

from .action_execution import motion_from_feedback
from .latest_raw import _sweep
from .live_planner import MEASURED_BODY


@dataclass(frozen=True)
class FollowPreview:
    status: str
    depth_cap: int | None = None
    target_cap: int | None = None
    distance_m: float | None = None
    bearing_rad: float | None = None
    # Hypothetical, bounded pair. This is not a command or an execution lease.
    preview_rpm: tuple[int, int] = (0, 0)


def _observed_sweep_view(ready):
    grid=ready.packet.prepared_layers[0]
    res=ready.resolution
    x=ready.origin[0]+np.arange(grid.shape[1])*res
    y=ready.origin[1]+np.arange(grid.shape[0])*res
    body=MEASURED_BODY
    # An unknown cell is exempt only when entirely under the chassis at the
    # depth exposure. It never becomes persistent free-space evidence.
    inside=((x>=-body.rear)&(x+res<=body.front))[None,:] & (
            (y>=-body.width/2)&(y+res<=body.width/2))[:,None]
    occupied=ready.occupied | ((grid<0)&~inside)
    integral=np.pad(occupied.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32),((1,0),(1,0)))
    return SimpleNamespace(occupied=occupied,integral=integral,origin=ready.origin,resolution=res)


def preview_follow(ready, person, wheel_rows, model, now, *, authority, interlock,
                   camera_xy, follow_distance=1.4, deceleration_rpm_s=60.):
    """Try one short forward preview, without a map pose or an exploration result.

    The caller must supply its real current authority and interlock (or a
    conservative historical verdict). An absent interlock verdict is blocked.
    Only a registered torso measurement is accepted; RGB/range-only cannot
    authorize translation. Unknown newly swept cells are never treated as free.
    """
    packet=ready.packet if ready is not None else None
    cap=getattr(packet,"cap",None)
    target_cap=getattr(person,"cap",None)
    def result(status, distance=None, bearing=None, pair=(0,0)):
        return FollowPreview(status,cap,target_cap,distance,bearing,pair)

    if interlock is not False:
        return result(interlock if isinstance(interlock,str) and interlock else "interlock_unverified")
    if packet is None or not ready.has_observations:
        return result("no_current_depth_evidence")
    if ready.unresolved_contact:
        return result("measured_contact_alignment_unavailable")
    if (person is None or person.xy is None or person.status!="valid"
            or getattr(person,"authority_s",None) is not None):
        return result("waiting_for_registered_target")
    if person.identity is None or authority!=(packet.camera_generation,person.identity) or (
            packet.camera_generation!=person.camera_generation):
        return result("owner_or_camera_changed")
    stamp, target_stamp=packet.depth_exposure_s,person.exposure_s
    if (not all(map(math.isfinite,(now,stamp,target_stamp,person.published_s,*person.xy,
                                   *camera_xy,follow_distance,deceleration_rpm_s)))
            or deceleration_rpm_s<=0 or follow_distance<=0):
        return result("invalid_follow_geometry")
    if not (0<=now-stamp<.25 and target_stamp<=person.published_s<=now
            and 0<=now-target_stamp<.35):
        return result("stale_or_future_observation")
    wheels=tuple(wheel_rows)
    if not wheels or not 0<=now-wheels[-1][0]<=.15 or wheels[-1][3] is not True:
        return result("wheel_history_gap")
    try:
        pose,_=motion_from_feedback(wheels,stamp,now,model)
        (dx,dy,yaw),_=motion_from_feedback(wheels,target_stamp,now,model)
    except (ValueError,TypeError):
        return result("wheel_history_gap")
    x,y=person.xy[0]-dx,person.xy[1]-dy
    c,s=math.cos(yaw),math.sin(yaw)
    x,y=c*x+s*y-camera_xy[0],-s*x+c*y-camera_xy[1]
    distance,bearing=math.hypot(x,y),math.atan2(y,x)
    if x<=0 or abs(bearing)>math.radians(12):
        return result("outside_direct_follow_cone",distance,bearing)
    gap=distance-(follow_distance+.07)
    if gap<=0:
        return result("following_distance",distance,bearing)
    previous=tuple(wheels[-1][1:3])
    if min(previous)<0 or max(previous)>24:
        return result("requires_normal_controller",distance,bearing)
    # Only low-speed forward corrections. Avoid generating a spin or reverse
    # when matching the target angle, regardless of how clear the map looks.
    peak=min(12,math.floor(model.max_rpm))
    if peak<=0:
        return result("invalid_follow_geometry",distance,bearing)
    delta=min(3,round(peak*abs(bearing)/math.radians(12)))
    proposed=(peak-delta,peak) if bearing>=0 else (peak,peak-delta)
    motions=[]
    for pair in (previous,proposed,(proposed[0],previous[1]),(previous[0],proposed[1])):
        v,w=model.motion(*pair)
        # Includes the production pre-pair preview and braking reaction.
        horizon=.075+.11+max(pair)/(2*deceleration_rpm_s)
        if (abs(v)+math.hypot(*camera_xy)*abs(w))*horizon>gap:
            return result("following_brake_budget",distance,bearing)
        if v or w:
            motions.append((v,w,horizon))
    # Also verify one nonzero, explicitly bounded observation prefix. No
    # candidate is exposed to the production writer, even after all checks.
    v,w=model.motion(*proposed)
    motions.append((v,w,min(.12,gap)/v))
    for v,w,horizon in motions:
        obstacle=_sweep(ready,pose,v,w,horizon)
        if obstacle:
            return result(obstacle,distance,bearing)
    certified=_observed_sweep_view(ready)
    for v,w,horizon in motions:
        if _sweep(certified,pose,v,w,horizon):
            return result("unknown_swept_space",distance,bearing)
    return result("preview_only",distance,bearing,proposed)