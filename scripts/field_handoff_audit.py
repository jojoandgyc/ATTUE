"""Compare planned motion, actual field ticks, writes, and continuity at the original control cadence.

Read-only. The optional sparse replay is counterfactual. The field timing stress test may reject a
simulated tick but never turns a measured stop into a real command or claims what an unobserved
robot would have done.
"""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


def rows(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def percentile(values, q):
    if not values:
        return None
    seq=sorted(values)
    i=(len(seq)-1)*q/100
    lo=math.floor(i)
    return seq[lo]+(i-lo)*(seq[math.ceil(i)]-seq[lo])


def distribution(values):
    return {f'p{q}':percentile(values,q) for q in (5,50,95)}


def read_run(run):
    names=('attue_tick','attue_plan','attue_control_view','attue_map','attue_write','attue_feedback','attue_route_handoff',
           'attue_session_config','gesture_identity_confirmation','gesture_command','capture',
           'camera_registered_pair','near_field')
    groups={k:[] for k in names}
    for r in rows(run/'events.jsonl'):
        if r['event'] in groups:
            groups[r['event']].append(r)
    groups['attue_plan'].sort(key=lambda r:r['plan_ready'])
    groups['attue_tick'].sort(key=lambda r:r['t'])
    groups['scene_caps']={r['cap'] for r in rows(run/'scenes/index.jsonl')}
    return groups


def bursts(ticks, *, min_ticks=3, min_span_s=.10, max_gap_s=.15):
    """A duration is the span between observed nonzero ticks; no time after the last one is assumed."""
    if min_ticks<1 or min_span_s<0 or max_gap_s<=0:
        raise ValueError('positive tick/gap and nonnegative duration required')
    groups=[]
    active=[]
    def finish():
        if active:
            caps=list(dict.fromkeys(t['cap'] for t in active))
            span=active[-1]['t']-active[0]['t']
            sustained=len(active)>=min_ticks and span+1e-9>=min_span_s
            groups.append(dict(start_seq=active[0]['sequence'],end_seq=active[-1]['sequence'],
                start=active[0]['t'],end=active[-1]['t'],ticks=len(active),span_ms=span*1000,caps=caps,
                sustained=sustained,multiple_observations=sustained and len(caps)>=2))
            active.clear()
    for t in ticks:
        active_tick=t['eligible'] if 'eligible' in t else (t['left_rpm'] or t['right_rpm'])
        if not active_tick:
            finish()
            continue
        if active and (t['sequence']!=active[-1]['sequence']+1 or
                       not 0<t['t']-active[-1]['t']<=max_gap_s):
            finish()
        active.append(t)
    finish()
    return dict(nonzero_ticks=sum(g['ticks'] for g in groups),episodes=len(groups),
                sustained_episodes=sum(g['sustained'] for g in groups),
                sustained_across_observations=sum(g['multiple_observations'] for g in groups),
                longest_span_ms=max((g['span_ms'] for g in groups),default=0),
                longest_ticks=max((g['ticks'] for g in groups),default=0),groups=groups)


def deadlines(plans,ticks,write_guard_s=.060):
    times=[t['t'] for t in ticks]
    result=[]
    for i,p in enumerate(plans):
        if p['action']=='hold':
            continue
        ready=p['plan_ready']
        end=plans[i+1]['plan_ready'] if i+1<len(plans) else math.inf
        start=bisect_left(times,ready)
        observed=[t for t in ticks[start:bisect_left(times,end)] if t['cap']==p['cap']]
        first=observed[0] if observed else None
        expires=p['expires']
        # Check against expiries actually in this recording. Do not assume a configuration for other files.
        bounds={'map':p['map_exposure']+.25,'target':p['target_exposure']+.35}
        if p.get('loss_exposure') is not None:
            bounds={'map':bounds['map'],'detector':p['loss_exposure']+.35,'search':p['target_exposure']+3.}
        limiting=[k for k,v in bounds.items() if abs(v-expires)<.00001]
        result.append(dict(map_cap=p['cap'],person_cap=p['person_cap'],ready=ready,expires=expires,
            action=p['action'],distance_m=p['distance_m'],angle_rad=p['angle_rad'],
            map_age_at_publish_ms=(p['map_published']-p['map_exposure'])*1000,
            publish_to_plan_ms=(ready-p['map_published'])*1000,deadline_source=limiting,
            remaining_at_plan_ms=(expires-ready)*1000,even_immediate_new_pair_fits=expires-ready>=write_guard_s,
            first_same_cap_tick=first['sequence'] if first else None,
            plan_to_first_same_cap_ms=(first['t']-ready)*1000 if first else None,
            first_tick_remaining_ms=(expires-first['t'])*1000 if first else None,
            first_tick_reason=first['reason'] if first else None,
            first_tick_rpm=[first['left_rpm'],first['right_rpm']] if first else None,
            earliest_later_tick=ticks[start]['t'] if start<len(ticks) else None))
    return result


def audit(run, tape):
    ticks,plans,views=tape['attue_tick'],tape['attue_plan'],tape['attue_control_view']
    writes,fb=tape['attue_write'],tape['attue_feedback']
    sc=tape['scene_caps']
    moves=deadlines(plans,ticks)
    for a in moves:
        a['map_depth_saved']=a['map_cap'] in sc
        a['person_depth_saved']=a['person_cap'] in sc
    return dict(run=run.name,capture_count=len(tape['capture']),saved_depth_caps=len(sc),plans=len(plans),
        fast_route_handoffs=len(tape.get('attue_route_handoff',())),
        fast_route_reasons=dict(Counter(p['reason'] for p in tape.get('attue_route_handoff',()))),
        exposure_to_fast_route_ms=distribution([(p['ready_at']-p['map_exposure'])*1000
                                               for p in tape.get('attue_route_handoff',())]),
        actual_writes=len(writes),actual_nonzero_writes=sum(bool(r['left_rpm'] or r['right_rpm']) for r in writes),
        actual_feedback_reads=len(fb),moving_feedback_reads=sum(bool(r['left_rpm'] or r['right_rpm']) for r in fb),
        bound_map_and_person_depth_saved=sum(p['cap'] in sc and p['person_cap'] in sc for p in plans),
        tick_count=len(ticks),actual_tick_reasons=dict(Counter(t['reason'] for t in ticks)),actual_moves=moves,
        actual_control_intervals_ms=distribution([(b['t']-a['t'])*1000 for a,b in zip(ticks,ticks[1:])]),
        actual_command_continuity=bursts(ticks),fast_views=len(views),
        exposure_to_fast_view_ms=distribution([(v['published']-v['exposure'])*1000 for v in views]),
        exposure_to_map_used_ms=distribution([(p['map_published']-p['map_exposure'])*1000 for p in plans]),
        used_map_to_ready_ms=distribution([(p['plan_ready']-p['map_published'])*1000 for p in plans]),
        exposure_to_detector_ms=distribution([(p['detector_received']-
            (p.get('loss_exposure') or p['target_exposure']))*1000 for p in plans if p['detector_received'] is not None]))


def stress_replay(replay, field, source):
    """Ask whether already simulated nonzero ticks survive a field-style publication delay.

    Does not invent plans or choose a different route later. Require the full write guard when
    starting from zero; continuing a previously available pair only requires a still-valid plan.
    Every surviving tick was already accepted by the simulated executor's geometry checks.
    """
    ticks=replay['control_ticks']
    if [t['sequence'] for t in ticks]!=[t['sequence'] for t in source['attue_tick']] or any(
            abs(t['t']-f['t'])>1e-7 for t,f in zip(ticks,source['attue_tick'])):
        raise ValueError('candidate and original control clocks do not match')
    plans=defaultdict(list)
    for p in replay['plans']:
        plans[(p['cap'],p['map_exposure'],p['target_exposure'])].append(p)
    delays=[(v['published']-v['exposure']) for v in field['attue_control_view']]
    def score(kind,timing):
        rec=[]
        previous=(0,0)
        last_write=-math.inf
        for t in ticks:
            actual=(t['left_rpm'],t['right_rpm'])
            pair=actual
            if any(pair):
                key=(t['cap'],*t['plan_stamps'])
                available=[p for p in plans[key] if p['plan_ready']<=t['t']]
                if not available:
                    raise ValueError('nonzero tick missing its causally released originating plan')
                p=available[-1]
                # Remove the sparse-replay map advantage but retain all already-observed original
                # person arrival and offline decision costs; overlapping work is counted only once.
                entered=max(p['map_published'],p['detector_received'],p['range_received'] or 0)
                decision_cost=max(0.,p['plan_ready']-entered)
                new_map=p['map_exposure']+timing
                ready=max(p['plan_ready'],new_map+decision_cost)
                needs_write=actual!=previous or t['t']-last_write>=.20
                if t['t']<ready or t['t']>=p['expires'] or (needs_write and p['expires']-t['t']<.060):
                    pair=(0,0)
            if pair!=previous or t['t']-last_write>=.20:
                last_write=t['t']
            previous=pair
            rec.append(dict(t,left_rpm=pair[0],right_rpm=pair[1]))
        return dict(profile=kind,minimum_map_publication_age_ms=timing*1000,continuity=bursts(rec))
    return dict(simulated_nonzero_writes=len(replay['nonzero_writes']),sparse_replay=bursts(ticks),
        stress=[score(f'field_p{q}',percentile(delays,q)) for q in (5,50,95)] if delays else [],
        assumptions='Timing sensitivity only. Each profile floors map availability by a quantile of actual control views. Lost ticks are never replaced with hypothetical later commands. Actual movement requires measured wheel feedback.')


def known_route_schedule(tape, costs, *, extra_ms=0, older_anchor=False):
    """Hold the five field-observed geometries fixed; estimate when their evidence COULD arrive.

    The archived post-hoc metric coordinate is never used to make a new geometry claim. A
    hypothetical earlier route needs the original sources and an already-published visual anchor.
    Unknown geometry in between the five examples cannot extend any route.
    """
    plans=tape['attue_plan']
    maps=tape['attue_map']
    bycap={m['cap']:m for m in maps}
    captures={r['captured_at']:r['capture_id'] for r in tape['capture']}
    reg={captures[r['source_monotonic']]:r['registered_published_monotonic'] for r in tape['camera_registered_pair']
         if r.get('status')=='published' and r['source_monotonic'] in captures}
    use={captures[r['near_field']['sampled_at']]:r['emitted_at'] for r in tape['near_field']
         if r['near_field']['sampled_at'] in captures}
    candidates=[]
    for p in plans:
        if p['action']=='hold' or p.get('loss_exposure') is not None: continue
        cap,pc=p['cap'],p['person_cap']
        if cap not in use or pc not in use or cap not in reg or pc not in reg: continue
        # near_field is a logged downstream use; both registration and downstream use have arrived.
        grid=max(reg[cap],use[cap])+(extra_ms+costs['grid'])/1000
        person=max(reg[pc],use[pc],p['detector_received'],p['range_received'] or 0)+(extra_ms+costs['person'])/1000
        base=bycap.get(p['visual_anchor_cap'])
        if base is None or base['pose'] is None: continue
        pools=[base]
        if older_anchor:
            pools=[m for m in maps if m['epoch']==base['epoch'] and m['pose'] is not None and
                   0<=p['map_exposure']-m['exposure']<=.60 and m['cap']<=cap]
        if not pools:continue
        # Earliest feasible joint release, then choose the newest visual anchor already available.
        joint=max(grid,person,min(m['emitted_at'] for m in pools))
        choice=max((m for m in pools if m['emitted_at']<=joint),key=lambda m:m['exposure'])
        ready=joint+(costs['plan']+extra_ms)/1000
        candidates.append(dict(cap=cap,person_cap=pc,ready=ready,expires=p['expires'],anchor=choice['cap'],
            original_anchor=base['cap'],ready_age_ms=(ready-p['map_exposure'])*1000,
            valid_ms_at_handoff=(p['expires']-ready)*1000,source_map_exposure=p['map_exposure']))
    # STOP transport durations only. During this run there are zero physical nonzero transactions.
    stops=[]
    for r in tape['attue_write']:
        rc=r.get('receipt') or {}
        tx=rc.get('transactions') or []
        if not (r['left_rpm'] or r['right_rpm']) and rc.get('acknowledged') and tx and rc.get('completed_at'):
            stops.append((r['emitted_at'],rc['completed_at']-tx[0]['started']))
    cuts=[p for p in plans if p['action']=='hold']
    conf=[r['emitted_at'] for r in tape['gesture_identity_confirmation'] if r['accepted']]
    fixed=[]
    proposals=[]
    active=False
    busy_until=0.
    pending=None
    by_tick=defaultdict(list)
    for t in tape['attue_tick']:
        now=t['t']
        opts=[c for c in candidates if c['ready']<=now<c['expires'] and
              not any(h['cap']>=c['cap'] and c['ready']<=h['plan_ready']<=now for h in cuts)]
        veto=str(t['reason']).startswith(('ir_','gesture','identity_','target_stale','localization_restarting'))
        sel=max(opts,key=lambda c:c['source_map_exposure']) if opts and conf and now>=conf[0] and not veto else None
        running=False
        if pending and now>=busy_until:
            pending['elapsed_transport_observed_by_tick']=t['sequence']
            pending=None
        if sel:
            if active:
                running=True
            elif pending is None:
                durations=[d for when,d in stops if when<=now][-20:]
                estimated=percentile(durations,50) if durations else .060
                if sel['expires']-now>=max(.060,estimated):
                    busy_until=now+estimated
                    pending=dict(source=sel['cap'],tick=t['sequence'],start=now,modeled_finish=busy_until,
                                 transport_ms=estimated*1000,elapsed_transport_observed_by_tick=None)
                    proposals.append(pending)
                    running=True
            if running:
                # This is continuity of the checked straight route. No wheel acceleration or ACK is inferred.
                by_tick[sel['cap']].append(t['sequence'])
        fixed.append(dict(t=t['t'],sequence=t['sequence'],cap=sel['cap'] if running else None,eligible=running))
        active=running
    for c in candidates:
        c['eligible_ticks']=by_tick[c['cap']]
    return dict(cost_ms=costs,additional_ms_per_dispatch=extra_ms,
        anchor_mode='earlier_available_same_epoch_hypothesis' if older_anchor else 'original_exact_anchor',
        observed_geometry_candidates=candidates,start_proposals=proposals,
        continuity=bursts(fixed),nonzero_ack_evidence=0,
        condition='Same five recorded straight geometries only. Earlier release is hypothetical; no intervening unlogged geometry, wheel speeds or nonzero ACK assumed.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    ap.add_argument('--sparse-replay',type=Path)
    ap.add_argument('--load-reference',type=Path,help='real fast-view publication cadence from this run')
    ap.add_argument('--split-costs-from',type=Path,help='measurement from replay_gesture_handoff --split-frontend')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    original=read_run(args.run)
    out=audit(args.run,original)
    if args.split_costs_from:
        split=json.loads(args.split_costs_from.read_text(encoding='utf-8'))
        if split['run']!=args.run.name or not split['split_frontend']:
            raise ValueError('expected the split frontend measurement from this same run')
        cp=split['frontend_work_ms']
        decision=[max(0,p['plan_ready']-max(p['map_published'],p['detector_received'],p['range_received'] or 0))*1000
                  for p in split['plans'] if p['action']!='hold' and p.get('loss_exposure') is None]
        if not decision: raise ValueError('no recorded same-run sparse decision cost for a motion plan')
        out['known_geometry_schedules']=[
            known_route_schedule(original,dict(grid=cp['grid'][i],person=cp['people_metric'][i],
                plan=percentile(decision,q)),extra_ms=lag,older_anchor=older)
            for i,q in enumerate((50,95)) for lag in (0.,20.,40.) for older in (False,True)]
    if args.sparse_replay:
        candidate=json.loads(args.sparse_replay.read_text(encoding='utf-8'))
        if candidate['run']!=args.run.name:
            raise ValueError('sparse input is for a different run')
        reference=read_run(args.load_reference) if args.load_reference and args.load_reference!=args.run else original
        out['replay_comparison']=stress_replay(candidate,reference,original)
        out['load_reference']=(args.load_reference or args.run).name
    args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('Actual plans / forward or turning plans / nonzero writes / moving wheel reports:',
        out['plans'],len(out['actual_moves']),out['actual_nonzero_writes'],out['moving_feedback_reads'])


if __name__=='__main__':
    main()
