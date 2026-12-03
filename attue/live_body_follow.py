"""One bounded follow action from registered depth in its own axle frame."""

from dataclasses import dataclass, replace
import math

import numpy as np

from .action_execution import motion_between_exposures, motion_from_feedback
from .live_control import Route
from .spatial_frames import apply_planar, inverse_planar


BODY_FOLLOW_FRAME = "body_at_depth_follow"
_BODY_ORIGIN = (0.0, 0.0, 0.0)
_VISIBLE_ACTIONS = frozenset(("straight", "arc_left", "arc_right", "reverse", "pivot_left", "pivot_right"))
_MAX_PREFIX_M = .45
_MAX_PIVOT_RAD = math.radians(12.)


@dataclass(frozen=True)
class BodyFollowView:
    camera_generation: int
    cap: int
    depth_exposure_s: float
    target_cap: int
    target_identity: object
    target_exposure_s: float
    grid: np.ndarray
    dynamic: np.ndarray
    origin: tuple
    resolution: float
    contact_reference_at: float | None
    needs_new_depth: bool = False


def is_body_follow(route):
    """Recognize only a route bound to the grid that authorized it."""
    plan = getattr(route, "plan", None)
    view = getattr(route, "observation", None)
    ready = getattr(route, "depth_evidence", None)
    if (getattr(plan, "frame_id", None) != BODY_FOLLOW_FRAME
            or not isinstance(view, BodyFollowView) or ready is None):
        return False
    packet = ready.packet
    return (
        plan.epoch == (view.camera_generation, BODY_FOLLOW_FRAME)
        and plan.pose_odom == _BODY_ORIGIN
        and packet.camera_generation == view.camera_generation
        and plan.cap == view.cap == packet.cap
        and plan.map_stamp == view.depth_exposure_s == packet.depth_exposure_s
        and plan.target_id == view.target_identity
        and plan.target_stamp == view.target_exposure_s
        and view.grid is packet.prepared_layers[0]
        and view.dynamic is packet.prepared_layers[2]
        and view.origin == ready.origin and view.resolution == ready.resolution
        and view.contact_reference_at == ready.contact_reference_at
    )


def _checked_prefix(plan):
    if plan.action in ("pivot_left", "pivot_right"):
        # The planner scores a turn followed by forward travel. Only the
        # stationary part of that path belongs to this wheel command.
        count = 0
        for x, y, yaw in plan.path_odom[1:]:
            if x != 0. or y != 0. or abs(yaw) > _MAX_PIVOT_RAD + 1e-9:
                break
            count += 1
        path = plan.path_odom[:count + 1]
        return replace(plan, angle_rad=path[-1][2], path_odom=path)
    distance = abs(plan.distance_m)
    if distance <= _MAX_PREFIX_M:
        return plan
    # These templates are single, equal-length-step segments. Reuse their
    # checked poses instead of interpolating a new steering curve.
    steps = len(plan.path_odom) - 1
    count = math.floor(_MAX_PREFIX_M * steps / distance)
    fraction = count / steps
    return replace(plan, distance_m=plan.distance_m * fraction,
                   angle_rad=plan.angle_rad * fraction, path_odom=plan.path_odom[:count + 1])


def build_body_follow(planner, ready, person, wheels, model, now, *, preview=False):
    """Offer one ordinary follow candidate without any visual odometry.

    The caller owns current target authorization and the actual handoff time.
    The result keeps the original depth/target clocks and uses the stamped
    axle frame for local sweeps. The only cross-exposure motion is measured
    wheel travel; neither odometry nor a target prediction is substituted.
    """
    if ready is None or not ready.has_observations:
        return None, "no_current_depth_evidence"
    packet = ready.packet
    if (person is None or person.xy is None or person.status != "valid"
            or person.identity is None or getattr(person, "authority_s", None) is not None):
        return None, "waiting_for_registered_target"
    if person.camera_generation != packet.camera_generation:
        return None, "owner_or_camera_changed"
    stamp, target_stamp = packet.depth_exposure_s, person.exposure_s
    try:
        xy = tuple(person.xy)
        if len(xy) != 2 or not all(map(math.isfinite, (now, stamp, target_stamp, person.published_s, *xy))):
            return None, "invalid_follow_geometry"
    except (TypeError, ValueError):
        return None, "invalid_follow_geometry"
    map_age = planner.target_age if preview else planner.map_age
    if not (0 <= now - stamp < map_age and 0 <= now - target_stamp < planner.target_age
            and target_stamp <= person.published_s <= now):
        return None, "stale_or_future_observation"
    cut = ready.contact_reference_at
    if ready.unresolved_contact and (ready.contact_waiting or cut is None or min(stamp, target_stamp) < cut):
        return None, "measured_contact_alignment_unavailable"
    try:
        first, last = sorted((stamp, target_stamp))
        # Admission needs wheel coverage from the action source through now,
        # even when both observations share the same exposure.
        motion_from_feedback(wheels, first, now, model)
        if first != last:
            motion, _ = motion_between_exposures(wheels, first, last, model)
            xy = apply_planar(inverse_planar(motion) if target_stamp < stamp else motion, xy)
    except (IndexError, TypeError, ValueError):
        return None, "wheel_history_gap"

    current, static, dynamic, _ = packet.prepared_layers
    # Keep the producer's unknown/free/open states. Carry positive retained
    # and people evidence into the validator's route-frame occupancy as well.
    cells = np.where(ready.occupied, 1, static).astype(np.int8)
    cells.setflags(write=False)
    epoch = (packet.camera_generation, BODY_FOLLOW_FRAME)
    plan = planner.plan(
        cells, dynamic, origin=ready.origin, resolution=ready.resolution,
        pose_odom=_BODY_ORIGIN, cap=packet.cap, epoch=epoch, map_stamp=stamp,
        target_odom=xy, target_id=person.identity, target_stamp=target_stamp,
        target_epoch=epoch, current_grid=current, now=now,
        preview_map_age=map_age if preview else None,
    )
    if plan.action not in _VISIBLE_ACTIONS:
        if plan.action != "hold":
            return None, "requires_normal_controller"
        if plan.reason != "following_distance":
            return None, plan.reason
    plan = replace(_checked_prefix(plan), frame_id=BODY_FOLLOW_FRAME)
    view = BodyFollowView(packet.camera_generation, packet.cap, stamp, person.cap,
                          person.identity, target_stamp, current, dynamic, ready.origin,
                          ready.resolution, cut, needs_new_depth=preview)
    return Route(plan, view, cells, depth_evidence=ready), None

