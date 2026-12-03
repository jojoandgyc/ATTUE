"""Authorize the unconsumed first arc with fresh observations in the same odometry epoch."""
from dataclasses import replace
import math

import numpy as np

from .action_execution import stationary_feedback
from .handoff_cells import _contacts, _layers, _near_cells
from .latest_raw import evidence_for_packet, matched_depth_snapshot
from .live_control import Route, local_sweep
from .live_handoff import pose_at
from .live_mapping import ExposureClockError, MappingResult, _validate_clock
from .live_planner import LivePlanner, MEASURED_BODY
from .planner import Pose, Segment
from .spatial_frames import apply_planar, compose_planar, inverse_planar


def following_distance_hold(plan):
    return (plan.action == "hold" and plan.reason == "following_distance"
            and plan.search_anchor is None and plan.exploration_token is None)


def refresh_route(oldroute, packet, person, wheels, model, motion_since, now,
                  follow_distance=1.4, *, camera_xy=(1., 0.)):
    """Refresh only the remaining FOLLOW segment, retaining real exposure times.

    The caller must establish that its current localization epoch is still
    oldroute.plan.epoch. Raw camera packets do not themselves carry that epoch.
    No wheel, camera, detector, planner worker or background state is modified.
    """
    if oldroute is None or packet is None:
        return None
    old = oldroute.plan
    previous = oldroute.observation
    stopped = following_distance_hold(old)
    if ((not stopped and (old.action not in ("straight", "arc_left", "arc_right", "reverse")
                         or old.search_anchor is not None or not old.distance_m))
            or old.epoch != (previous.camera_generation, previous.epoch)
            or old.map_stamp != previous.depth_exposure_s
            or previous.pose is None or tuple(previous.pose) != tuple(old.pose_odom)
            or packet.camera_generation != previous.camera_generation):
        return None
    if person is not None and (person.camera_generation != packet.camera_generation
            or person.identity != old.target_id or person.xy is None
            or not math.isfinite(person.published_s) or person.published_s > now):
        return None
    stamp = packet.depth_exposure_s
    target_stamp = person.exposure_s if person is not None else old.target_stamp
    same_view = stamp == old.map_stamp
    if (not all(math.isfinite(v) for v in (now, stamp, target_stamp,
                                         old.distance_m, old.angle_rad, follow_distance, *camera_xy))
            or follow_distance <= 0 or len(camera_xy) != 2
            or not old.map_stamp <= stamp <= now
            or not 0 <= now-stamp < .25 or not 0 <= now-target_stamp < .35
            or packet.cap < old.cap or packet.prepared_layers is None
            or (packet.cap == old.cap) != same_view
            or same_view and (person is None or target_stamp <= old.target_stamp)):
        return None
    if stopped and (not same_view or now >= old.valid_until
                    or not stationary_feedback(wheels, stamp, now, model)):
        return None
    try:
        _validate_clock(packet)
        if same_view:
            movement = (0., 0., 0.)
        else:
            movement, _ = motion_since(wheels, old.map_stamp, stamp, model, max_interval_sec=.60)
        person_pose = (pose_at(target_stamp, old.map_stamp, old.pose_odom, wheels, model, motion_since)
                       if person is not None else None)
        grid, semantic, dynamic, _ = packet.prepared_layers
    except (ExposureClockError, TypeError, ValueError):
        return None
    if (person is not None and person_pose is None) or grid.shape != previous.grid.shape:
        return None
    dx, dy, da = movement
    if not all(map(math.isfinite, movement)):
        return None
    pose = compose_planar(old.pose_odom,movement)
    depth_evidence=evidence_for_packet(packet,previous.origin,previous.resolution)
    if same_view:
        # This is a newer range for an already checked camera exposure. Keep
        # the original pose, contacts and expiry, including occupied history.
        view, cells = previous, oldroute.cells
        depth_evidence=oldroute.depth_evidence
        continuity_cells=oldroute.continuity_cells
    else:
        view, cells, continuity_cells = _updated_view(oldroute, packet, grid, semantic, dynamic,
                                                      movement, pose, now,depth_evidence)

    tf=getattr(oldroute,'tf',None)
    if tf is not None and not same_view:
        sensors=getattr(packet,'sensor_tf',None)
        if sensors is None or sensors.generation!=packet.camera_generation:
            return None
        tf=sensors.at_odometry(tf.session_id,old.epoch,packet.cap,stamp,pose)

    if stopped:
        if not (grid >= 0).any() or not (view.grid >= 0).any():
            return None
        return _restart_stopped_follow(oldroute, person, person_pose, now, follow_distance, camera_xy)

    def finish(distance=0., angle=0., reason="following_distance", action="hold", path=()):
        plan = replace(old, action=action, distance_m=float(distance), angle_rad=float(angle),
            path_odom=path, cap=packet.cap, map_stamp=stamp, target_stamp=target_stamp,
            authority_stamp=old.authority_stamp if person is None else getattr(person, "authority_s", None),
            valid_until=min(stamp+.25, target_stamp+.35), pose_odom=pose,
            reason=reason, blocker=None, decision_stamp=now)
        route=Route(plan,view,cells,depth_evidence=depth_evidence,continuity_cells=continuity_cells,tf=tf)
        if depth_evidence is not None and action!='hold' and local_sweep(
                route,(0.,0.,0.),distance,angle,1.,sweep='continuation_prefix'):
            # A continuation can refresh a clear prefix, not choose a bypass.
            # Leave other directions to the normal planner rather than publish
            # a synthetic STOP or retry the obstructed prefix at the writer.
            return None
        return route

    if not (grid >= 0).any():
        return finish(reason="no_current_depth_evidence")
    distance = float(old.distance_m)
    angle = float(old.angle_rad)
    forward = math.copysign(1., distance)
    curvature = angle/distance
    travelled = math.atan2(curvature*dx, 1-curvature*dy)/curvature if abs(curvature) > 1e-8 else dx
    expected = Segment(travelled, travelled*curvature).advance(Pose(0., 0., 0.))
    deviation = math.hypot(dx-expected.x, dy-expected.y) + MEASURED_BODY.radius*abs(
        math.remainder(da-expected.yaw, 2*math.pi))
    if deviation > previous.resolution+1e-9 or forward*travelled < -previous.resolution:
        return None
    remaining = abs(distance)-max(0., forward*travelled)
    if remaining <= .001:
        return finish(reason="segment_complete")
    if person is None:
        segment = Segment(remaining*forward, curvature*remaining*forward)
        count = max(1, math.ceil(abs(segment.distance)/.035),
                    math.ceil(abs(segment.angle)/math.radians(3)))
        points = tuple(segment.advance(Pose(*pose), i/count) for i in range(count+1))
        return finish(remaining*forward, curvature*remaining*forward, "fresh_remaining_geometry",
                      old.action, tuple((p.x,p.y,p.yaw) for p in points))
    if len(person.xy) != 2 or not all(map(math.isfinite, person.xy)):
        return None
    world_target=apply_planar(person_pose,person.xy)
    tx,ty=apply_planar(inverse_planar(pose),world_target)
    separation = math.hypot(tx-camera_xy[0], ty-camera_xy[1])
    bearing = math.atan2(ty-camera_xy[1], tx-camera_xy[0])
    if (forward > 0 and separation <= follow_distance+.07
            or forward < 0 and separation >= follow_distance-.07):
        return finish(reason="following_distance" if abs(separation-follow_distance) <= .07
                      else "target_distance_direction_changed")
    if forward > 0 and abs(bearing) >= math.pi/2:
        return finish(reason="target_direction_changed")
    if angle*bearing < 0 and abs(bearing) >= math.radians(12):
        return finish(reason="target_direction_changed")

    # Keep the old curvature and its remaining length. Only choose the useful
    # prefix for the new target, using the ordinary planner's distance/heading cost.
    remaining *= forward
    turn = curvature*remaining
    count = max(1, math.ceil(abs(remaining)/.035), math.ceil(abs(turn)/math.radians(3)))
    segment = Segment(remaining, turn)
    points = [segment.advance(Pose(0., 0., 0.), i/count) for i in range(1, count+1)]
    best = None
    initial_loss = abs(separation-follow_distance)+.30*abs(bearing)
    for i, point in enumerate(points, 1):
        c, s = math.cos(point.yaw), math.sin(point.yaw)
        cx = point.x+c*camera_xy[0]-s*camera_xy[1]
        cy = point.y+s*camera_xy[0]+c*camera_xy[1]
        after_distance = math.hypot(tx-cx, ty-cy)
        after_heading = abs(math.remainder(math.atan2(ty-cy, tx-cx)-point.yaw, 2*math.pi))
        loss = abs(after_distance-follow_distance)+.30*after_heading+.06*abs(point.yaw)
        if best is None or loss < best[0]:
            best = (loss, i, after_distance)
    loss, chosen, after_distance = best
    if loss >= initial_loss or abs(separation-follow_distance)-abs(after_distance-follow_distance) < -.02:
        return finish(reason="target_direction_changed")
    c, s = math.cos(pose[2]), math.sin(pose[2])
    path = (pose,) + tuple((pose[0]+c*p.x-s*p.y, pose[1]+s*p.x+c*p.y, pose[2]+p.yaw)
                          for p in points[:chosen])
    return finish(remaining*chosen/count, turn*chosen/count, "fresh_remaining_route", old.action, path)


def _restart_stopped_follow(route, person, person_pose, now, follow_distance, camera_xy):
    old, view = route.plan, route.observation
    if len(person.xy) != 2 or not all(map(math.isfinite, person.xy)):
        return None
    tx, ty = person.xy
    if math.hypot(tx-camera_xy[0],ty-camera_xy[1]) <= follow_distance+.07:
        return None
    target = apply_planar(person_pose,person.xy)
    planner = LivePlanner(follow_distance, camera_xy=camera_xy)
    plan = planner.plan(route.cells, view.dynamic, origin=view.origin, resolution=view.resolution,
        pose_odom=old.pose_odom, cap=old.cap, epoch=old.epoch, map_stamp=old.map_stamp,
        target_odom=target, target_id=old.target_id, target_stamp=person.exposure_s,
        target_epoch=old.epoch, now=now, current_grid=view.grid)
    if plan.action not in ("straight", "arc_left", "arc_right") or plan.distance_m <= 0:
        return None
    return Route(replace(plan, reason="fresh_route_after_following_distance",
                         frame_id=old.frame_id,
                         authority_stamp=getattr(person, "authority_s", None),
                         valid_until=min(old.valid_until, plan.valid_until)),
                 view, route.cells,depth_evidence=route.depth_evidence,
                 continuity_cells=route.continuity_cells,tf=route.tf)


def _updated_view(oldroute, packet, grid, semantic, dynamic, movement, pose, now,depth_evidence=None):
    previous = oldroute.observation
    static = _layers(grid, semantic, dynamic)
    moving = dynamic.copy()
    cells = static.copy()
    cells[(grid == 1) | moving] = 1
    if (grid >= 0).any():
        # New clear measurements replace old hits. Holes retain recent nearby
        # measured contacts, including persons, in their new axle coordinates.
        rows, cols, xx, yy = _near_cells(grid.shape, previous.origin, previous.resolution)
        holes = grid[rows, cols] == -1
        if holes.any():
            rows, cols, xx, yy = (a[holes] for a in (rows, cols, xx, yy))
            source=oldroute.cells
            same_memory=matched_depth_snapshot(oldroute.depth_evidence,depth_evidence)
            if same_memory:
                # Reuse the producer's projection from its fixed reference;
                # do not reproject producer-backed hits as additional route
                # history, even when they were also in the original raw grid.
                source=(oldroute.continuity_cells if oldroute.continuity_cells is not None
                        else oldroute.cells)
                source=(source==1) & ~oldroute.depth_evidence.occupied
            hit = _contacts(source, movement, (0., 0., 0.), (rows, cols),
                            (xx, yy), previous.origin, previous.resolution)
            cells[rows[hit], cols[hit]] = 1
            static[rows[hit], cols[hit]] = 1
            old_people=previous.dynamic
            if same_memory:
                old_people=old_people & ~oldroute.depth_evidence.occupied
            if old_people.any():
                hit = _contacts(old_people, movement, (0., 0., 0.), (rows, cols),
                                (xx, yy), previous.origin, previous.resolution)
                moving[rows[hit], cols[hit]] = True
                cells[rows[hit], cols[hit]] = 1
    continuity_cells=None
    if depth_evidence is not None and (depth_evidence.occupied & (cells!=1)).any():
        continuity_cells=cells
        cells=cells.copy()
        cells[depth_evidence.occupied]=1
        static[depth_evidence.occupied]=1
    for array in (static, moving, cells, continuity_cells):
        if array is None:
            continue
        array.setflags(write=False)
    view = MappingResult(packet.cap, packet.camera_generation, previous.epoch,
        packet.color_device_us, packet.depth_device_us, packet.color_exposure_s, packet.depth_exposure_s,
        now, pose, None, "wheel_aligned", "fresh_remaining_route", 0, None, None,
        grid, static, moving, origin=previous.origin, resolution=previous.resolution,
        source="current_rgbd_remaining_route_wheels")
    return view, cells, continuity_cells
