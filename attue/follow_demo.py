"""Closed-loop simulation of one moving person, a doorway and a differential-drive robot.

python -m attue.follow_demo --output results/follow_demo.json

Ground truth supplies synthetic observations and audits actual simulated motion.
The controller receives frame observations and estimated target states only.
"""
import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

from .planner import Footprint, Grid, Pose, Segment, body_box, plan_grid, primitives, swept_clear
from .replay import Pose as OdomPose, transform
from .target_track import Observation, TargetTrack


DT = .05
REPLAN_TICKS = 10
RESOLUTION = .1
BODY = Footprint(front=.46, rear=.19, width=.62)
TRACK_WIDTH = .5
STANDOFF = 1.4
PERSON_RADIUS = .22
PERSON_SPEED = .42


def person_at(t):
    return (2.9 + PERSON_SPEED*min(t, 11.), 1.55)


def scenario(unknown_door):
    cells = [[0]*90 for _ in range(31)]
    for i, row in enumerate(cells):
        row[28] = 0 if 11 <= i < 20 else 1
    truth = Grid(["".join("#" if v else "." for v in row) for row in cells], RESOLUTION)
    if unknown_door:
        for i in range(11, 20):
            cells[i][28] = -1
    return truth, cells


def trajectory(actions):
    """Reconstruct the planner's exact straight, arc and pivot pieces."""
    heading = 0
    route = deque()
    for name in actions:
        action = next(a for a in primitives(heading, RESOLUTION) if a.kind == name)
        heading = (heading + action.dh) % 8
        for segment in action.segments:
            if route and route[-1].angle == segment.angle == 0:
                prior = route.pop()
                segment = Segment(prior.distance+segment.distance, 0.)
            route.append(segment)
    return route


def execute_tick(route, forward_speed):
    """The sole executor. Return wheel linear speeds for the next 50 ms."""
    if not route:
        return 0., 0.
    remaining = route[0]
    factors = [1.]
    if remaining.distance > 0:
        factors.append(forward_speed * DT / remaining.distance)
    if remaining.angle:
        factors.append(1.1*DT/abs(remaining.angle))
    fraction = min(factors)
    linear = remaining.distance * fraction / DT
    omega = remaining.angle * fraction / DT
    if fraction == 1.:
        route.popleft()
    else:
        route[0] = Segment(remaining.distance*(1-fraction), remaining.angle*(1-fraction))
    return linear - omega*TRACK_WIDTH/2, linear + omega*TRACK_WIDTH/2


def run_case(unknown_door=False, seconds=14.):
    if not math.isfinite(seconds) or round(seconds/DT) < 1:
        raise ValueError("simulation must contain at least one control tick")
    truth, cells = scenario(unknown_door)
    symbols = {-1:"?", 0:".", 1:"#"}
    known = Grid(["".join(symbols[v] for v in row) for row in cells], RESOLUTION)
    start = Pose(1., 1.35, .50)
    pose = start
    tracker = TargetTrack("selected")
    route, plans, timeline = deque(), [], []
    last_plan_tick = -REPLAN_TICKS
    previous_motion = False
    plan_status = "pending"
    route_id = None
    switches_moving = switch_stops = recent_pause = longest_pause = 0
    for tick in range(round(seconds / DT)):
        t = tick*DT
        truth_xy = person_at(t)
        odom = OdomPose(0, pose.x, pose.y, pose.yaw)
        xy_vehicle = transform(odom, *truth_xy, inverse=True)
        occluded = not unknown_door and 6.8 <= t < 7.65
        # A synthetic identity+depth measurement every other tick (10 Hz).
        seen = (tick % 2 == 0 and not occluded and xy_vehicle[0] > 0
                and abs(math.atan2(xy_vehicle[1], xy_vehicle[0])) <= math.radians(43)
                and truth.visible(pose, truth_xy, PERSON_RADIUS))
        target = tracker.update(t, odom, [Observation("selected", xy_vehicle)] if seen else None)
        replaced_moving = False
        if target.position is None:
            route.clear()
            route_id = None
            plan_status = "pending"
            last_plan_tick = -REPLAN_TICKS
            state = "lost_target"
        else:
            if tick-last_plan_tick >= REPLAN_TICKS:
                last_plan_tick = tick
                vx, vy = target.velocity or (0., 0.)
                # Give the next plan a small overlap beyond the next replan time,
                # since the lattice goal may end up to 0.12 m short of its center.
                horizon = REPLAN_TICKS*DT+.3
                goal = target.position[0]+vx*horizon, target.position[1]+vy*horizon
                started = perf_counter()
                plan = plan_grid(cells, (0., 0.), RESOLUTION, start=(pose.x, pose.y, pose.yaw),
                                 target_xy=goal, front=BODY.front, rear=BODY.rear, width=BODY.width,
                                 follow_distance=STANDOFF, max_expansions=250)
                duration_ms = (perf_counter()-started)*1000
                plan_status = plan["status"]
                plan_id = len(plans)
                plans.append(dict(id=plan_id, time_s=t, target_goal_xy_m=goal,
                                  status=plan_status, search_ms=duration_ms, poses=plan["poses"],
                                  actions=plan["actions"]))
                if plan_status == "found":
                    replaced_moving = previous_motion and bool(route) and bool(plan["actions"])
                    route = trajectory(plan["actions"])
                    route_id = plan_id
                elif plan_status != "search_limit" or not route:
                    route.clear()
                    route_id = None
                # A search limit can leave a route running; the next executed
                # increment is rechecked on the current map and target below.
            state = "following" if route else ("at_follow_distance" if plan_status == "found" else "no_known_route")
            if state == "no_known_route":
                route_id = None
        if state == "following":
            dx, dy = target.position[0]-pose.x, target.position[1]-pose.y
            distance = math.hypot(dx, dy)
            vx, vy = target.velocity or (0., 0.)
            target_rate = (vx*dx+vy*dy)/max(distance, 1e-9)
            # Remove spacing error over one planning period in this ideal model.
            speed = min(.8, max(0., target_rate + (distance-STANDOFF)/(REPLAN_TICKS*DT)))
            left, right = execute_tick(route, speed)
            candidate = Segment((left+right)*DT/2, (right-left)*DT/TRACK_WIDTH)
            if not swept_clear(known, pose, candidate, BODY, target.position, PERSON_RADIUS):
                left = right = 0.
                route.clear()
                route_id = None
                plan_status = "route_invalid"
                state = "no_known_route"
            elif left == right == 0.:
                state = "at_follow_distance" if distance >= STANDOFF-.12 else "target_too_close"
        else:
            left = right = 0.
        moving = max(abs(left), abs(right)) > 1e-8
        switches_moving += int(replaced_moving)
        switch_stops += int(replaced_moving and not moving)
        recent_pause = recent_pause+1 if t<11. and target.position and not moving else 0
        longest_pause = max(recent_pause, longest_pause)
        previous_motion = moving
        # Kinematics integrate the wheel speeds that the executor actually produced.
        step = Segment((left+right)*DT/2, (right-left)*DT/TRACK_WIDTH)
        next_pose = step.advance(pose)
        end_t = (tick+1)*DT
        next_target = person_at(end_t)
        # Door collision uses the actual simulated step; the moving person's disk
        # is conservatively expanded to cover its whole translation over the tick.
        mid_target = person_at((t+end_t)/2)
        contact = not swept_clear(truth, pose, step, BODY, mid_target,
                                  PERSON_RADIUS+PERSON_SPEED*DT/2)
        timeline.append(dict(time_s=t, end_s=end_t, state=state, target_state=target.status,
                             target_estimate_xy_m=target.position, route_id=route_id,
                             left_m_s=left, right_m_s=right,
                             robot_end_xy_yaw=[next_pose.x, next_pose.y, next_pose.yaw],
                             target_truth_end_xy_m=next_target, contact=contact,
                             follow_m=math.dist((next_pose.x,next_pose.y), next_target)))
        pose = next_pose
        if contact:
            break
    active_errors = [abs(row["follow_m"]-STANDOFF) for row in timeline if row["target_estimate_xy_m"]]
    states = Counter(row["state"] for row in timeline)
    x, _, yaw, hl, hw = body_box(pose, BODY)
    back_x = x - abs(math.cos(yaw))*hl - abs(math.sin(yaw))*hw
    return dict(case="unknown_door" if unknown_door else "door", grid=cells,
                origin_xy_m=[0.,0.], resolution_m=RESOLUTION, start=[start.x,start.y,start.yaw],
                plans=plans, timeline=timeline, summary=dict(
                    simulated_s=timeline[-1]["end_s"], plans=len(plans),
                    final_follow_m=timeline[-1]["follow_m"],
                    mean_abs_follow_error_m=mean(active_errors) if active_errors else None,
                    moving_route_replacements=switches_moving, replacement_stop_ticks=switch_stops,
                    swept_contact_ticks=sum(r["contact"] for r in timeline),
                    longest_stationary_s_with_moving_tracked_person=longest_pause*DT,
                    rear_cleared_door=back_x>2.9,
                    state_seconds={k:v*DT for k,v in states.items()}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    cases = [run_case(), run_case(unknown_door=True, seconds=3.)]
    report = dict(source="synthetic_ideal_kinematics", control_hz=20, replan_hz=2, observation_hz=10,
                  standoff_m=STANDOFF, robot_width_m=BODY.width, assumed_front_m=BODY.front,
                  assumed_rear_m=BODY.rear, assumed_wheel_track_m=TRACK_WIDTH,
                  assumptions="Fixed grid; exact odometry and labeled positions inside view; ideal wheel response. "
                              "Planning runs synchronously; search_ms is host time, not simulated delay.",
                  cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    for case in cases:
        print(case["case"], json.dumps(case["summary"]))


if __name__ == "__main__":
    main()
