"""Short body-frame alignment candidates from current contact and RGB evidence."""
from dataclasses import dataclass
import math

from .action_execution import motion_from_feedback
from .latest_raw import _sweep
from .live_control import Route
from .live_planner import ALIGN_ACTION, ALIGN_CENTER, LocalPlan
from .perception import camera_geometry


MOVING_CENTER = .04
BODY_ALIGNMENT_FRAME = "body_at_depth_alignment"


@dataclass(frozen=True)
class AlignmentView:
    camera_generation: int
    grid: object
    origin: tuple
    resolution: float
    contact_reference_at: float | None = None


@dataclass(frozen=True)
class AlignmentPublication:
    route: Route
    clear_straight: bool


def build_alignment(ready, bearing, wheel_rows, model, now):
    """Produce a checked rotation prefix. No target range or odometry enters it."""
    if ready is None or not ready.has_observations:
        return None,"no_current_depth_evidence"
    cut=getattr(ready,"contact_reference_at",None)
    if ready.unresolved_contact and (cut is None or getattr(ready,"contact_waiting",True)):
        return None,"measured_contact_alignment_unavailable"
    packet=ready.packet
    stamp=packet.depth_exposure_s
    expires=min(stamp+.25,bearing.exposure_s+.35)
    if packet.camera_generation!=bearing.camera_generation:
        return None,"owner_or_camera_changed"
    if not max(stamp,bearing.exposure_s,bearing.received_s)<=now<expires:
        return None,"alignment_depth_stale"
    if cut is not None and bearing.exposure_s<cut:
        return None,"measured_contact_alignment_unavailable"
    try:
        optical=camera_geometry(packet.binding,packet.depth_mm.shape)
    except (AttributeError,TypeError,ValueError):
        return None,"alignment_geometry_unavailable"
    try:
        pose,_=motion_from_feedback(wheel_rows,stamp,now,model)
        motion_from_feedback(wheel_rows,bearing.exposure_s,now,model)
    except (TypeError,ValueError):
        return None,"wheel_history_gap"
    # Match V5's image-centre fraction while retaining the actual calibrated
    # pixel scale. The stop band itself is left to the writer's hysteresis.
    angle=math.atan2(bearing.error_ratio*optical.width,optical.fx)
    prefix=math.copysign(min(abs(angle),math.radians(12.)),-angle)
    def check(v,w):
        return _sweep(ready,pose,v,w,1.,sweep='alignment_prefix')
    obstacle=check(0.,prefix)
    if obstacle and abs(prefix)>math.radians(3.):
        prefix=math.copysign(math.radians(3.),prefix)
        obstacle=check(0.,prefix)
    if obstacle:
        return None,obstacle
    origin=(0.,0.,0.)
    # The executor accounts for rotation measured since the depth exposure.
    # Store the already applied magnitude only as part of this checked prefix;
    # the writer retains the separate per-owner episode limit across frames.
    budget=math.copysign(abs(pose[2])+abs(prefix),prefix) if prefix else 0.
    view=AlignmentView(packet.camera_generation,packet.prepared_layers[0],ready.origin,ready.resolution,
                       contact_reference_at=cut)
    plan=LocalPlan(ALIGN_ACTION,0.,budget,(),packet.cap,(packet.camera_generation,BODY_ALIGNMENT_FRAME),
        stamp,bearing.exposure_s,bearing.identity,expires,origin,"visible_bearing_only",decision_stamp=now,
        frame_id=BODY_ALIGNMENT_FRAME,bearing_error=bearing.error_ratio,bearing_angle_rad=angle,bearing=bearing)
    clear=check(.22,0.) is None
    return AlignmentPublication(Route(plan,view,ready.occupied,accepted_at=now,depth_evidence=ready),clear),None
