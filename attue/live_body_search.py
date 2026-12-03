"""A bounded turn from a real loss episode and registered depth at the axle."""

from dataclasses import replace

import numpy as np

from .action_execution import _integrate_feedback, motion_from_feedback
from .live_body_follow import BODY_FOLLOW_FRAME, BodyFollowView
from .live_control import Route


def build_body_search(planner, ready, search, wheels, model, now):
    """Use the original sighting and absolute measured rotation for every segment."""
    if ready is None or not ready.has_observations:
        return None, "no_current_depth_evidence"
    if search is None or not search.observed or search.direction not in (-1, 0, 1):
        return None, "waiting_for_observed_loss"
    packet = ready.packet
    stamp = packet.depth_exposure_s
    if packet.camera_generation != search.generation:
        return None, "owner_or_camera_changed"
    if not (search.anchor_s < search.loss_s <= search.loss_received_s <= now
            and search.anchor_cap < search.loss_cap
            and search.anchor_s <= stamp <= now < stamp + planner.map_age
            and now < min(search.anchor_s + search.duration_s, search.loss_s + planner.target_age)):
        return None, "stale_or_future_observation"
    cut = ready.contact_reference_at
    if ready.unresolved_contact and (ready.contact_waiting or cut is None or min(stamp, search.anchor_s) < cut):
        return None, "measured_contact_alignment_unavailable"

    try:
        # The executor separately consumes motion from this depth exposure to the
        # present. Reversals before the exposure must not refund the episode.
        _, _, _, spent = _integrate_feedback(wheels, search.anchor_s, stamp, model, exposure=True)
        motion_from_feedback(wheels, stamp, now, model)
    except (IndexError, TypeError, ValueError):
        return None, "wheel_history_gap"

    current, static, dynamic, _ = packet.prepared_layers
    cells = np.where(ready.occupied, 1, static).astype(np.int8)
    cells.setflags(write=False)
    epoch = (packet.camera_generation, BODY_FOLLOW_FRAME)
    plan = planner.plan(cells, dynamic, origin=ready.origin, resolution=ready.resolution,
                        pose_odom=(0., 0., 0.), cap=packet.cap, epoch=epoch, map_stamp=stamp,
                        target_odom=None, target_id=search.identity, target_stamp=search.anchor_s,
                        target_epoch=epoch, current_grid=current, search=search,
                        turn_remaining=search.max_turn-spent, now=now)
    if plan.action not in ("search_left", "search_right"):
        return None, plan.reason
    view = BodyFollowView(packet.camera_generation, packet.cap, stamp, search.anchor_cap,
                          search.identity, search.anchor_s, current, dynamic, ready.origin,
                          ready.resolution, cut)
    # Use the real negative detection for ordering against the preceding
    # registered person range. The original sighting still fences admission.
    plan = replace(plan, frame_id=BODY_FOLLOW_FRAME, authority_stamp=search.loss_s)
    return Route(plan, view, cells, depth_evidence=ready), None
