"""Producer-prepared depth checks for the single motor owner.

The integral image is built once with each real depth packet. The write guard
reads that immutable summary and checks only the small actual braking sweep.
"""
from dataclasses import dataclass
import math

import numpy as np

from .live_mapping import ORIGIN, _validate_clock
from .perception import RESOLUTION
from .planner import Pose, Segment
from .swept_geometry import MEASURED_BODY, braking_horizon, first_contact, result_for_hit


def _immutable_mask(mask):
    occupied=np.frombuffer(mask.tobytes(),dtype=np.bool_).reshape(mask.shape)
    summed=np.pad(mask.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32),((1,0),(1,0)))
    integral=np.frombuffer(summed.tobytes(),dtype=np.int32).reshape(summed.shape)
    return occupied,integral


@dataclass(frozen=True, init=False)
class PreparedGrid:
    packet: object
    occupied: np.ndarray
    integral: np.ndarray
    has_observations: bool
    has_contacts: bool
    unresolved_contact: bool
    unresolved_contact_at: float | None
    contact_reference_at: float | None
    contact_waiting: bool
    retained_sources: object
    retention_reference_at: float | None
    origin: tuple
    resolution: float

    def __init__(self, packet, origin=ORIGIN, resolution=RESOLUTION, *, occupied=None,
                 unresolved_contact=False,unresolved_contact_at=None,contact_reference_at=None,
                 contact_waiting=None,retained_sources=None,retention_reference_at=None):
        _validate_clock(packet)
        origin = tuple(origin)
        if (len(origin) != 2 or not all(map(math.isfinite, origin))
                or not math.isfinite(resolution) or resolution <= 0
                or packet.prepared_layers is None):
            raise ValueError("expected finite current-depth geometry and prepared layers")
        grid, static, dynamic, _ = packet.prepared_layers
        if (not isinstance(grid, np.ndarray) or grid.ndim != 2 or not grid.size
                or grid.dtype.kind not in 'iu' or grid.min() < -1 or grid.max() > 1
                or not isinstance(static, np.ndarray) or static.shape != grid.shape
                or static.dtype.kind not in 'iu' or static.min() < -1 or static.max() > 1
                or not isinstance(dynamic, np.ndarray) or dynamic.shape != grid.shape
                or dynamic.dtype != np.bool_):
            raise ValueError("expected coincident occupancy and person layers")
        measured = (grid == 1) | (static == 1) | dynamic
        if unresolved_contact:
            # Compatibility for callers with a single event snapshot. The
            # real producer supplies its frozen event time across later holes.
            if unresolved_contact_at is None:
                unresolved_contact_at=packet.depth_exposure_s
            if (not math.isfinite(unresolved_contact_at)
                    or unresolved_contact_at>packet.depth_exposure_s):
                raise ValueError("invalid original unresolved-contact event time")
        else:
            unresolved_contact_at=None
        if contact_waiting is None:
            contact_waiting=unresolved_contact and contact_reference_at is None
        if contact_reference_at is not None and (unresolved_contact_at is None or
                not math.isfinite(contact_reference_at) or contact_reference_at>packet.depth_exposure_s
                or not contact_waiting and contact_reference_at<unresolved_contact_at):
            raise ValueError("invalid post-gap contact reference")
        if contact_waiting and not unresolved_contact:
            raise ValueError("contact wait needs an unresolved event")
        if occupied is None:
            occupied = measured
        elif (not isinstance(occupied,np.ndarray) or occupied.shape!=grid.shape
                or occupied.dtype!=np.bool_ or (measured & ~occupied).any()):
            raise ValueError("retained evidence cannot remove current measured contacts")
        # The motor owner must not see in-place edits made by a producer or test.
        occupied,summed=_immutable_mask(occupied)
        for key, value in dict(packet=packet, occupied=occupied, integral=summed,
                has_observations=bool((grid >= 0).any()),has_contacts=bool(occupied.any()),
                unresolved_contact=bool(unresolved_contact),
                unresolved_contact_at=unresolved_contact_at,contact_reference_at=contact_reference_at,
                contact_waiting=bool(contact_waiting),
                retained_sources=retained_sources,origin=origin,
                retention_reference_at=retention_reference_at,
                resolution=float(resolution)).items():
            object.__setattr__(self,key,value)


def evidence_for_packet(packet, origin, resolution):
    """Never associate another CAP or another coordinate lattice with a route."""
    ready=getattr(packet,'control_evidence',None)
    if (ready is not None and ready.packet.cap==packet.cap
            and ready.packet.camera_generation==packet.camera_generation
            and ready.packet.depth_exposure_s==packet.depth_exposure_s
            and ready.origin==tuple(origin) and ready.resolution==resolution
            and ready.packet.prepared_layers is packet.prepared_layers):
        return ready
    return None


def matched_depth_snapshot(old,new):
    """Only the same intact contact-memory reference may replace its overlay."""
    return (old is not None and new is not None and not old.contact_waiting and not new.contact_waiting
            and old.packet.camera_generation==new.packet.camera_generation
            and old.origin==new.origin and old.resolution==new.resolution
            and old.retention_reference_at is not None
            and old.retention_reference_at==new.retention_reference_at)


def contact_source(ready,row,col):
    """Return point provenance; a missing history record is not current evidence."""
    packet=ready.packet
    grid,static,dynamic,_=packet.prepared_layers
    if dynamic[row,col] or grid[row,col]==1 or static[row,col]==1:
        return ('current_person' if dynamic[row,col] else 'current_depth',
                packet.cap,packet.depth_exposure_s)
    sources=getattr(ready,'retained_sources',None)
    cap,stamp=sources.at(row,col) if sources is not None else (None,None)
    return 'retained',cap,stamp


def contact_world_patch(ready,row,col):
    """Diagnostic representative of the retained hit, not all contributing cells."""
    sources=getattr(ready,'retained_sources',None)
    center=sources.world_at(row,col) if sources is not None else None
    if center is None or ready.retention_reference_at is None:
        return None
    return dict(reference_at=ready.retention_reference_at,center_m=center,width_m=ready.resolution)


def _sweep(ready, pose, speed, angular, seconds, *, sweep='command_braking'):
    """Check only the axle-local envelope, using the producer's integral grid."""
    sat=ready.integral
    def patch(r0,r1,c0,c1):
        if int(sat[r1,c1])-int(sat[r0,c1])-int(sat[r1,c0])+int(sat[r0,c0]):
            return ready.occupied[r0:r1,c0:c1]
        return None
    hit=first_contact(patch,ready.occupied.shape,ready.origin,ready.resolution,
                      pose,speed,angular,seconds)
    if hit is None or isinstance(hit,str):
        return hit
    packet=getattr(ready,'packet',None)
    layer,cap,stamp=contact_source(ready,*hit[:2]) if packet is not None else (None,None,None)
    layers={'occupied':ready.occupied}
    if packet is not None:
        layers.update(zip(('current','static','person'),packet.prepared_layers[:3]))
    return result_for_hit(hit,ready.origin,ready.resolution,pose,speed,angular,seconds,
        reason='measured_contact',
        layer=layer,grid_role='latest_depth',sweep=sweep,source_cap=cap,source_exposure=stamp,
        camera_generation=getattr(packet,'camera_generation',None),
        view_cap=getattr(packet,'cap',None),view_exposure=getattr(packet,'depth_exposure_s',None),layers=layers,
        retained_world_patch=contact_world_patch(ready,*hit[:2]) if layer=='retained' else None)


def validate_latest(route, ready, wheels, model, motion_since, now, pair, *, deceleration_rpm_s=900.):
    """Check a newer raw exposure before using the already-issued route.

    This function never renews a route or a target timestamp. Identity,
    authorization revision and epoch are checked by the caller before this
    spatial check. Physical wheel readings are the only motion source.
    """
    if ready is None or route is None:
        return None
    packet = ready.packet
    plan = route.plan
    if packet.depth_exposure_s <= plan.map_stamp:
        return None
    if packet.camera_generation != route.observation.camera_generation:
        return 'owner_or_camera_changed'
    stamp = packet.depth_exposure_s
    if (not all(map(math.isfinite, (now, stamp, *pair, deceleration_rpm_s)))
            or deceleration_rpm_s <= 0 or not 0 <= now-stamp < .25):
        return 'latest_depth_stale'
    if not ready.has_observations:
        return 'no_current_depth_evidence'
    if ready.origin != tuple(route.observation.origin) or ready.resolution != route.observation.resolution:
        return 'latest_depth_geometry_changed'
    try:
        movement, _ = motion_since(wheels, plan.map_stamp, stamp, model, max_interval_sec=.60)
        current, observed_motion = motion_since(wheels, stamp, now, model, max_interval_sec=.60)
    except (TypeError, ValueError):
        return 'wheel_history_gap'
    dx, dy, yaw = movement
    # A changed orientation cannot be checked using an old straight or curved
    # route. The full planner must establish a matching route for that pose.
    if abs(plan.distance_m) > 1e-9:
        curvature = plan.angle_rad/plan.distance_m
        travelled = (math.atan2(curvature*dx, 1-curvature*dy)/curvature
                     if abs(curvature) > 1e-8 else dx)
        expected = Segment(travelled, travelled*curvature).advance(Pose(0., 0., 0.))
        error = math.hypot(dx-expected.x, dy-expected.y)+MEASURED_BODY.radius*abs(
            math.remainder(yaw-expected.yaw, 2*math.pi))
    else:
        error = math.hypot(dx, dy)
    if error > ready.resolution+1e-9:
        return 'new_observation_requires_route'
    # The car may still have the previous wheel response while the new pair is
    # being sent, so check the independent actual-motion stopping sweep first.
    previous = next((r for r in reversed(wheels) if r[0] <= now), None)
    if previous is not None and max(abs(previous[1]), abs(previous[2])) > 1:
        horizon = braking_horizon(max(abs(previous[1]), abs(previous[2])),deceleration_rpm_s)
        obstacle=_sweep(ready,current,*observed_motion,horizon,sweep='actual_braking')
        if obstacle:
            return obstacle
    return _sweep(ready,current,*model.motion(*pair),braking_horizon(max(map(abs,pair)),deceleration_rpm_s))


def validate_execution_view(route, ready, wheels, model, now, pair, *, deceleration_rpm_s=900.,
                            require_current_depth=False):
    """New measured contacts can interrupt an accepted action.

    No new image, a stale image or holes are not obstacle measurements. They do
    not replenish the action's checked distance or its independent time budget.
    The original action-frame sweep is checked by its executor separately.
    Local commands can require a fresh depth exposure independently of the
    one-time history cut. Unknown cells never enter the collision mask.
    """
    if route is None:
        return None
    if ready is None:
        return 'no_current_depth_evidence' if require_current_depth else None
    packet = ready.packet
    if packet.camera_generation != route.observation.camera_generation:
        return 'owner_or_camera_changed'
    if ready.origin != tuple(route.observation.origin) or ready.resolution != route.observation.resolution:
        return 'latest_depth_geometry_changed'
    stamp = packet.depth_exposure_s
    if stamp < route.plan.map_stamp:
        return 'alignment_depth_stale' if require_current_depth else None
    if (ready.unresolved_contact
            and getattr(ready,'unresolved_contact_at',stamp)>route.plan.map_stamp):
        # This event cancels the old action, not every future action. A new
        # explicit route sourced after it is checked spatially below, including
        # any currently measured/alignable retained contacts in its sweep.
        return 'measured_contact_alignment_unavailable'
    if (not all(map(math.isfinite,(now,stamp,*pair,deceleration_rpm_s)))
            or deceleration_rpm_s<=0):
        return 'invalid_execution_geometry'
    if stamp>now:
        return 'alignment_depth_stale' if require_current_depth else None
    if require_current_depth and now-stamp>=.25:
        return 'alignment_depth_stale'
    if require_current_depth and not ready.has_observations:
        return 'no_current_depth_evidence'
    # Known contacts remain evidence until clear measurements replace them.
    # Their source clock is not renewed, and they cannot admit a new action.
    if not ready.has_contacts and (now-stamp>=.25 or not ready.has_observations):
        return None
    from .action_execution import motion_from_feedback
    try:
        current, observed_motion = motion_from_feedback(wheels,stamp,now,model)
    except ValueError:
        return 'wheel_history_gap'
    previous = next((r for r in reversed(wheels) if r[0]<=now),None)
    if previous is not None and max(abs(previous[1]),abs(previous[2]))>1:
        horizon=braking_horizon(max(abs(previous[1]),abs(previous[2])),deceleration_rpm_s)
        reason=_sweep(ready,current,*observed_motion,horizon,sweep='actual_braking')
        if reason:
            return reason
    return _sweep(ready,current,*model.motion(*pair),braking_horizon(max(map(abs,pair)),deceleration_rpm_s))
