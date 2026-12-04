"""Read-only comparison of requested stops, measured feedback, and route recovery."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics


def _nonzero_ack(row):
    receipt=row.get("receipt") or {}
    return (receipt.get("kind")=="speed" and receipt.get("dispatched") is True
            and receipt.get("acknowledged") is True and bool(row.get("left_rpm") or row.get("right_rpm")))


def _forward_follow_wait(events, start, end, stops):
    """Intersect observed forward goals, controller requests and acknowledged wire intervals."""
    if start is None:
        return None
    goals = sorted(events["attue_world_target"], key=lambda r: r["emitted_at"])
    tracking = sorted(events["attue_route_tracking"], key=lambda r: r["emitted_at"])
    if not goals or not tracking:
        return None
    goal_times = [r["emitted_at"] for r in goals]
    tick_times = [r["emitted_at"] for r in tracking]
    stop_times = [r["start_at"] for r in stops]
    boundaries = sorted({start, end} | {t for t in goal_times + tick_times + stop_times
                                        if start < t < end} | {r["end_at"] for r in stops if start < r["end_at"] < end})
    ahead_s = 0.
    waiting_write_s = 0.
    zero_by_reason = Counter()
    for lower, upper in zip(boundaries, boundaries[1:]):
        g = bisect_right(goal_times, lower)-1
        k = bisect_right(tick_times, lower)-1
        if g < 0 or k < 0:
            continue
        goal, tick = goals[g], tracking[k]
        station, pose = goal.get("measured_station_xy") or goal.get("station_xy"), tick.get("pose")
        if (goal.get("mode") != "follow" or goal.get("evidence_kind") != "metric"
                or goal.get("session") is None or goal["session"] != tick.get("session")
                or goal.get("epoch") is None or goal["epoch"] != tick.get("epoch")
                or not station or not pose or not tick.get("requested_pair")
                or goal.get("valid_until") is None):
            continue
        # Same longitudinal 8 cm station criterion as the global follow solver.
        x, y, yaw = pose
        if (station[0]-x)*math.cos(yaw) + (station[1]-y)*math.sin(yaw) <= .08:
            continue
        duration = min(upper, goal["valid_until"])-lower
        if duration <= 0.:
            continue
        ahead_s += duration
        index = bisect_right(stop_times, lower)-1
        if index >= 0 and lower < stops[index]["end_at"]:
            if any(tick["requested_pair"]):
                waiting_write_s += duration
            else:
                zero_by_reason[tick["reason"]] += duration
    return dict(station_ahead_s=ahead_s, zero_ack_s=sum(zero_by_reason.values())+waiting_write_s,
                zero_request_by_reason_s=dict(zero_by_reason), nonzero_request_during_zero_ack_s=waiting_write_s)


def _forward_response(changes, feedback, sample_times, end):
    """Compare unchanged forward setpoints with real encoder samples on the ACK clock."""
    intervals = []
    for stamp, pair, _, _ in changes:
        if stamp > end:
            break
        if not intervals or intervals[-1][1] != pair:
            intervals.append((stamp, pair))
    errors, rise_ms = [], []
    held = steps = 0
    for (at, pair), (until, _) in zip(intervals, intervals[1:] + [(end, None)]):
        if pair is None or min(pair) <= 0 or until-at < .35:
            continue
        held += 1
        first, settled, last = (bisect_left(sample_times, t) for t in (at, at+.25, until))
        for _, left, right in feedback[settled:last]:
            errors.extend((abs(left-pair[0]), abs(right-pair[1])))
        if not first or at-feedback[first-1][0] > .15:
            continue
        _, before_l, before_r = feedback[first-1]
        if max(pair[0]-before_l, pair[1]-before_r) < 5:
            continue
        steps += 1
        for sample, left, right in feedback[first:last]:
            if max(abs(left-pair[0]), abs(right-pair[1])) <= 2:
                rise_ms.append(1000*(sample-at))
                break
    return dict(forward_holds_at_least_350ms=held, wheel_samples_after_250ms=len(errors),
                median_abs_error_rpm=statistics.median(errors) if errors else None,
                forward_steps_at_least_5rpm=steps, steps_observed_within_2rpm=len(rise_ms),
                median_first_observed_within_2rpm_ms=statistics.median(rise_ms) if rise_ms else None)


def _metric_follow_distance(events, start, end, mount):
    """Measure reported camera-relative range once per accepted metric capture."""
    if start is None or not all(name in mount for name in ("camera_x_m", "camera_y_m")):
        return None
    camera_x, camera_y = mount["camera_x_m"], mount["camera_y_m"]
    ranges, errors, seen = [], [], set()
    for row in events["attue_world_target"]:
        if (row.get("mode") != "follow" or row.get("evidence_kind") != "metric"
                or row.get("evidence_at") is None or row.get("valid_until") is None
                or not start <= row["emitted_at"] < min(end, row["valid_until"])
                or not row.get("pose") or not row.get("target_xy") or row.get("cap") is None):
            continue
        capture = (row["session"], tuple(row["epoch"]), row["cap"], row["evidence_at"])
        if capture in seen:
            continue
        seen.add(capture)
        x, y, yaw = row["pose"]
        dx, dy = row["target_xy"][0]-x, row["target_xy"][1]-y
        c, s = math.cos(yaw), math.sin(yaw)
        forward, lateral = c*dx+s*dy-camera_x, -s*dx+c*dy-camera_y
        if forward <= 0. or abs(lateral) > .12*forward:
            continue
        observed_range = row.get("captured_range_m")
        distance = observed_range if observed_range is not None else math.hypot(forward, lateral)
        ranges.append(distance)
        setpoint = row.get("follow_distance_m")
        station = row.get("measured_station_xy") or row.get("station_xy")
        heading = row.get("heading")
        if setpoint is None and station is not None and heading is not None:
            # Old log records encode the desired camera position at the station.
            ahead = (row["target_xy"][0]-station[0])*math.cos(heading)
            ahead += (row["target_xy"][1]-station[1])*math.sin(heading)
            setpoint = ahead-camera_x
        if setpoint is not None and math.isfinite(setpoint) and setpoint > 0.:
            errors.append(distance-setpoint)
    in_band = sum(-.15 <= error <= .30 for error in errors)
    return dict(samples=len(ranges), median_camera_range_m=statistics.median(ranges) if ranges else None,
                setpoint_samples=len(errors), within_minus_15_plus_30cm=in_band,
                fraction_within_band=in_band/len(errors) if errors else None)


def _acknowledged_motion(events):
    """Measure command intervals after the first paired motion ACK, on the wire clock."""
    ticks = {row["sequence"]: row for row in events["attue_tick"]}
    ends = [r["emitted_at"] for r in events["attue_session_stop"]]
    if not ends and not ticks:
        return None
    end = min(ends) if ends else max(r["t"] for r in ticks.values())
    changes = []
    for channel in ("attue_write", "attue_cancel_stop"):
        for row in events[channel]:
            receipt = row.get("receipt") or {}
            at = receipt.get("completed_at")
            kind = receipt.get("kind")
            if (at is None or not receipt.get("dispatched") or not receipt.get("acknowledged")
                    or kind not in ("speed", "stop")):
                continue
            pair = (0, 0) if kind == "stop" else (row["left_rpm"], row["right_rpm"])
            tick = ticks.get(row.get("sequence"), {})
            changes.append((at, pair, tick.get("reason", channel), tick.get("cap")))
    for row in events["attue_guarded_partial_recovery"]:
        if row["phase"] == "rollback_acknowledged" and len(set(row.get("stop_acks") or ())) == 2:
            changes.append((row["stopped_at"], (0, 0), row["reason"], row.get("cap")))
    for row in events["attue_recovery"]:
        if row["phase"] == "begin":
            changes.append((row["emitted_at"], None, "feedback_link_recovery", None))

    feedback = sorted((r["sampled_at"], r["left_rpm"], r["right_rpm"])
                      for channel in ("attue_feedback", "attue_guarded_partial_stop_feedback")
                      for r in events[channel])
    sample_times = [r[0] for r in feedback]
    first_motion = None
    stops, positive = [], []
    active_stop = None
    previous_known = False
    changes.sort(key=lambda c: c[0])
    for at, pair, reason, cap in changes:
        if at > end:
            break
        if pair is None or any(pair):
            if active_stop is not None:
                active_stop["end_at"] = at
                active_stop["next_nonzero_ack"] = at if pair is not None else None
                active_stop["end_reason"] = "nonzero_ack" if pair is not None else reason
                active_stop = None
            if pair is not None:
                if first_motion is None:
                    first_motion = at
                if min(pair) > 0:
                    positive.append(pair)
            previous_known = pair is not None
        elif previous_known and active_stop is None:
            active_stop = dict(start_at=at, reason=reason, cap=cap, end_at=end,
                               next_nonzero_ack=None, end_reason="session_end" if ends else "last_tick")
            stops.append(active_stop)
    for stop in stops:
        left, right = (bisect_left(sample_times, stop[k]) for k in ("start_at", "end_at"))
        stop["duration_s"] = stop["end_at"] - stop["start_at"]
        stop["encoder_samples"] = right - left
        stop["observed_double_zero"] = any(l == 0 and r == 0 for _, l, r in feedback[left:right])
    measured = [(l, r) for at, l, r in feedback
                if first_motion is not None and first_motion <= at <= end and min(l, r) > 0]
    def forward_summary(pairs):
        means = [(l+r)/2 for l, r in pairs]
        return dict(samples=len(pairs), median_rpm=statistics.median(means) if means else None,
                    peak_rpm=max(means, default=None), both_at_least_100_rpm=sum(min(p) >= 100 for p in pairs))
    return dict(first_nonzero_ack=first_motion, observed_until=end,
                metric_forward_follow=_forward_follow_wait(events, first_motion, end, stops),
                forward_pair_mean_ack=forward_summary(positive),
                forward_response=_forward_response(changes, feedback, sample_times, end),
                forward_pair_mean_encoder=forward_summary(measured), zero_transitions=len(stops),
                zero_ack_seconds=sum(s["duration_s"] for s in stops), episodes=stops)


def _timely(rows, published, exposure, limit):
    ages=[r[published]-r[exposure] for r in rows if r.get(published) is not None and r.get(exposure) is not None]
    return dict(timely=sum(0<=age<limit for age in ages),total=len(ages),deadline_ms=limit*1000)


def _candidate_key(row):
    return row.get("cap"),row.get("action"),row.get("map_exposure"),row.get("target_exposure")


def _window(events, start, lower, upper):
    def inside(row, key="emitted_at"):
        stamp=row.get(key)
        return stamp is not None and start+lower<=stamp<=start+upper

    def relative(stamp):
        return stamp-start if stamp is not None else None

    plans=[r for r in events["attue_plan"] if inside(r,"plan_ready")]
    accepted=defaultdict(list)
    not_accepted=defaultdict(list)
    reads=defaultdict(list)
    for r in events["attue_execution_admitted"]:
        if inside(r,"consumed_at"):
            accepted[_candidate_key(r)].append(r)
    for r in events["attue_candidate_not_admitted"]:
        if inside(r,"t"):
            not_accepted[_candidate_key(r)].append(r)
    for r in events["attue_candidate_read"]:
        if inside(r,"t"):
            reads[_candidate_key(r)].append(r)
    ticks=defaultdict(list)
    writes=defaultdict(list)
    in_window_acks=0
    for r in events["attue_tick"]:
        if inside(r,"t"):
            ticks[r["execution_id"]].append(r)
    ack_times=[]
    for r in events["attue_write"]:
        if _nonzero_ack(r):
            at=r["receipt"].get("completed_at",r["emitted_at"])
            ack_times.append(at)
            writes[r["execution_id"]].append(at)
            in_window_acks+=int(start+lower<=at<=start+upper)
    ack_times.sort()
    withdrawals={r["sequence"]:r for r in events["attue_pair_withdrawn"] if "sequence" in r and inside(r)}
    stages=[]
    for p in plans:
        key=_candidate_key(p)
        pub=p.get("handoff_at",p["plan_ready"])
        fits=max(p["map_exposure"],p["target_exposure"])<=pub<p["expires"]
        accepted_record=next((r for r in accepted[key] if r["consumed_at"]>=pub),None)
        rejects=[dict(stage=r["stage"],reason=r["reason"],at_s=relative(r["t"]))
                 for r in not_accepted[key] if r["t"]>=pub]
        rejects.extend(dict(stage="read",reason=r["verdict"],at_s=relative(r["t"]))
                       for r in reads[key] if r["t"]>=pub and r["verdict"]!="selected")
        rejects.sort(key=lambda r:r["at_s"])
        ex=accepted_record["execution_id"] if accepted_record else None
        ack=min(writes[ex],default=None) if ex is not None else None
        evidence_at=max(p["map_published"],p["target_published"]) if (
            p.get("map_published") is not None and p.get("target_published") is not None) else None
        if p["action"]=="hold":
            stage="planned_hold"
        elif accepted_record:
            if ack is not None:
                stage="nonzero_dual_ack" if ack<=start+upper else "nonzero_dual_ack_after_window"
            elif any(r["sequence"] in withdrawals for r in ticks[ex]):
                stage="write_withdrawn"
            elif ticks[ex] and not any(r["left_rpm"] or r["right_rpm"] for r in ticks[ex]):
                stage="admitted_no_nonzero_request"
            else:
                stage="admitted_no_nonzero_ack_observed"
        elif not fits:
            stage="outside_source_window_at_publication"
        elif p.get("handoff_status") not in (None,"offered_to_executor"):
            stage="publication_blocked"
        elif rejects:
            stage="explicitly_rejected"
        else:
            stage="read_or_admission_unobserved"
        stages.append(dict(cap=p["cap"],action=p["action"],plan_reason=p["reason"],stage=stage,
            handoff_status=p.get("handoff_status"),published_s=relative(pub),expires_s=relative(p["expires"]),
            non_hold_valid_at_publication=p["action"]!="hold" and fits,
            selected_read_s=relative(next((r["t"] for r in reads[key] if r["t"]>=pub and r["verdict"]=="selected"),None)),
            rejected=rejects,execution_id=ex,
            tick_reasons=dict(Counter(r["reason"] for r in ticks[ex])) if ex is not None else {},
            write_withdrawals=[withdrawals[r["sequence"]]["reason"] for r in ticks[ex]
                               if r["sequence"] in withdrawals] if ex is not None else [],
            first_nonzero_ack_s=relative(ack),publication_to_ack_ms=(ack-pub)*1000 if ack is not None else None,
            map_and_metric_publish_to_ack_ms=(ack-evidence_at)*1000 if ack is not None
                and evidence_at is not None and evidence_at<=pub else None))
    recovered=bisect_left(ack_times,start+upper)
    return dict(start_s=lower,end_s=upper,plans=len(plans),non_hold_valid_at_publication=sum(
        r["non_hold_valid_at_publication"] for r in stages),executions_admitted=sum(map(len,accepted.values())),
        nonzero_dual_ack=in_window_acks,
        first_nonzero_dual_ack_after_window_s=relative(ack_times[recovered]) if recovered<len(ack_times) else None,
        stage_counts=dict(Counter(r["stage"] for r in stages)),plan_details=stages)


def audit(run, window=None):
    events=defaultdict(list)
    with (run/"events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row=json.loads(line)
            events[row["event"]].append(row)
    ticks=sorted(events["attue_tick"],key=lambda r:r["t"])
    if len(ticks)<2:
        raise ValueError("need two complete control ticks")
    start=events["attue_start"][0]["emitted_at"] if events["attue_start"] else ticks[0]["t"]
    samp=sorted(r["sampled_at"] for r in events["attue_feedback"])
    def p95(values):
        return statistics.quantiles(values,n=100,method="inclusive")[94] if len(values)>1 else None
    def zero(r):
        return not (r["left_rpm"] or r["right_rpm"])
    stopped=[r for r in ticks if zero(r)]
    intervals=[(a,b["t"]-a["t"]) for a,b in zip(ticks,ticks[1:])]
    longest=current=0.
    for row,dt in intervals:
        current=current+dt if zero(row) else 0.
        longest=max(longest,current)
    recoveries={}
    for row in events["attue_wheel_state"]:
        if row["reason"]!="wheel_history_gap" or row["phase"] not in ("fault","evidence_recovered","route_ready"):
            continue
        data=recoveries.setdefault(row["event_at"],{})
        data.setdefault(row["phase"],row["emitted_at"])
    episodes=[]
    for stamp,data in sorted(recoveries.items()):
        if "fault" not in data:
            continue
        healed=data.get("evidence_recovered")
        ready=data.get("route_ready")
        episodes.append(dict(fault_after_start_s=stamp-start,
            evidence_recovered_s=healed-stamp if healed is not None else None,
            new_route_after_evidence_s=ready-healed if ready is not None and healed is not None else None))
    feedback=events["attue_feedback"]
    config=events["attue_session_config"]
    gaps=[b-a for a,b in zip(samp,samp[1:])]
    late=sum(gap>.15+1e-9 for gap in gaps)
    settings=config[0]["config"] if config else {}
    motion = _acknowledged_motion(events)
    if motion is not None:
        lower, upper = (motion["first_nonzero_ack"], motion["observed_until"])
        if window is not None and lower is not None:
            lower, upper = max(lower, start+window[0]), min(upper, start+window[1])
        motion["metric_follow_distance"] = _metric_follow_distance(events, lower, upper, settings.get("mount", {}))
    maps=events["attue_map"]
    epochs=[tuple(r["epoch"]) for r in sorted(maps,key=lambda r:r["published"]) if r.get("epoch") is not None]
    shadow=events["attue_follow_shadow"]
    visual_sources=events["attue_visual_source"]
    processed=[r for r in events["attue_visual_mapper"] if r["phase"]=="processed"]
    verified_to_ack=[]
    for r in events["attue_write"]:
        if _nonzero_ack(r) and r.get("pair_verified_at") is not None:
            elapsed=r["receipt"].get("completed_at",r["emitted_at"])-r["pair_verified_at"]
            if elapsed>=0:
                verified_to_ack.append(elapsed*1000.)
    result=dict(run=str(run.resolve()),control_ticks=len(ticks),zero_requests=len(stopped),
        acknowledged_motion=motion,
        zero_request_ratio=len(stopped)/len(ticks),longest_zero_request_s=longest,
        zero_reasons=dict(Counter(r["reason"] for r in stopped)),
        control_gap_p95_ms=p95([dt*1000 for _,dt in intervals]),
        feedback_gap_p95_ms=p95([gap*1000 for gap in gaps]),
        feedback_gaps_over_150ms=late,feedback_intervals=len(gaps),
        feedback_gaps_over_150ms_ratio=late/len(gaps) if gaps else None,
        control_view_timeliness=_timely(events["attue_control_view"],"published","exposure",.25),
        metric_timeliness=_timely([r for r in events["attue_metric_ready"] if r.get("has_xy")],
                                  "metric_published","target_exposure",.35),
        odometry_epoch_changes=sum(a!=b for a,b in zip(epochs,epochs[1:])),
        nonzero_dual_ack=sum(_nonzero_ack(r) for r in events["attue_write"]),
        prepair_guard_to_nonzero_ack=dict(samples=len(verified_to_ack),p95_ms=p95(verified_to_ack),
                                         max_ms=max(verified_to_ack,default=None)),
        feedback_zero_samples=sum(zero(r) for r in feedback),feedback_samples=len(feedback),
        wheel_gap_recovery=episodes,metric_ready_status=dict(Counter(r["status"] for r in events["attue_metric_ready"])),
        plan_wait_sampled_reasons=dict(Counter(r["reason"] for r in events["attue_plan_wait"])),
        wheel_feedback_schedule=settings.get("wheel_feedback_schedule"),
        diagnostic_settings={k:settings.get(k) for k in ("contact_recovery_policy","collision_handoff_policy",
            "rollback_history_policy","map_near_filter_policy","map_near_filter_z_mm","floor_witness_heights_m",
            "route_decision_policy","route_decision_max_hz","motion_continuity_policy","resilience_policy",
            "follow_shadow_enabled","visual_trace",
            "coarse_pointcloud_enabled","scene_archive_enabled","vio_archive_enabled")},
        pair_feedback_refresh=dict(requests=len(events['attue_pair_deferred']),
            completed=len(events['attue_pair_feedback_refresh']),
            priority_stops=sum(r['priority_stopped'] for r in events['attue_pair_feedback_refresh']),
            request_to_read_p95_ms=p95([r['request_to_read_ms'] for r in events['attue_pair_feedback_refresh']])),
        session_recovery=dict(continuation_rejected=len(events['attue_continuation_rejected']),
            feedback_clock_recovered=len(events['attue_feedback_clock_recovered']),
            link_phases=dict(Counter(r['phase'] for r in events['attue_recovery']))),
        near_history_filter=dict(frames=len(events['attue_map_near_filter']),
            isolated_cells=sum(r['isolated_cells'] for r in events['attue_map_near_filter']),
            held_cells=sum((r.get('history_result') or {}).get('held_cells',0) for r in events['attue_map_near_filter']),
            promoted_cells=sum((r.get('history_result') or {}).get('promoted_cells',0) for r in events['attue_map_near_filter']),
            unaligned_frames=sum(r.get('history_result') is None for r in events['attue_map_near_filter'])),
        partial_stop_retained_samples=sum(r.get("retained_coast_samples",0)
            for r in events["attue_guarded_partial_recovery"] if r.get("phase")=="standstill_verified"),
        sweep_veto_layers=dict(Counter((r.get("witness") or {}).get("layer") or "unattributed"
                                       for r in events["attue_sweep_veto"])),
        sweep_veto_stages=dict(Counter(r["stage"] for r in events["attue_sweep_veto"])),
        shadow_status=dict(Counter(r["status"] for r in shadow)) if shadow else None,
        visual_hub_phases=dict(Counter(r["phase"] for r in events["attue_visual_hub"])) or None,
        visual_source_phases=dict(Counter(r["phase"] for r in visual_sources)) if visual_sources else None,
        visual_mapper_phases=dict(Counter(r["phase"] for r in events["attue_visual_mapper"])) or None,
        visual_estimator_results=dict(Counter(r["error"] or r["reason"] for r in processed)) if processed else None,
        alignment_contact_rejections_by_event=dict(Counter(str(r["contact_event_at"]) for r in events["attue_alignment_rejection"]
            if r.get("contact_event_at") is not None and r.get("reason")=="measured_contact_alignment_unavailable")) or None,
        event_log_dropped=sum(r["dropped"] for r in events["log_summary"]),
        terminal=events["attue_end"][-1] if events["attue_end"] else None,
        interpretation="Zero requests include valid waiting and holds; a logged proposal is not a wire ACK. Compare matched scenes and inspect the reasons, not just the percentage.")
    if window is not None:
        result["window"]=_window(events,start,*window)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path,nargs="+",help="one or more ATTUE run directories")
    parser.add_argument("--window",type=float,nargs=2,metavar=("START_S","END_S"),help="relative to attue_start")
    args=parser.parse_args()
    if args.window and not (all(map(math.isfinite,args.window)) and 0<=args.window[0]<args.window[1]):
        parser.error("require a finite window with 0 <= START_S < END_S")
    try:
        print(json.dumps([audit(path,args.window) for path in args.run],ensure_ascii=False,indent=2,allow_nan=False))
    except (OSError,ValueError,KeyError) as exc:
        parser.exit(2,f"cannot audit log: {exc}\n")


if __name__=="__main__":
    main()
