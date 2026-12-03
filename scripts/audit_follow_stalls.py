"""Read-only comparison of requested stops, measured feedback, and route recovery."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics


def _nonzero_ack(row):
    receipt=row.get("receipt") or {}
    return (receipt.get("kind")=="speed" and receipt.get("dispatched") is True
            and receipt.get("acknowledged") is True and bool(row.get("left_rpm") or row.get("right_rpm")))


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