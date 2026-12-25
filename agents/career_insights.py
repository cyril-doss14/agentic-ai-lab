"""Deterministic synthetic CV evidence audit and observed-status cohort analytics."""
from collections import Counter, defaultdict
from datetime import date
import json
import math

STAGES = ('submitted', 'assessment', 'interview', 'offer', 'rejected', 'withdrawn')
TERMINAL = {'offer', 'rejected', 'withdrawn'}

def _scalar(v):
    return isinstance(v, str) and bool(v.strip())

def _positive(v):
    return type(v) in (int, float) and math.isfinite(v) and v > 0

def _signature(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False, allow_nan=False)

def cv_audit(requirements, facts, cv, version, policy, resolve, compare):
    """Existing attested candidate facts and exact CV version must agree.
    Missing CV evidence is unknown, never evidence of absence or hiring rejection.
    """
    if not _scalar(version):
        raise ValueError('A CV audit requires cv_version')
    if not isinstance(cv, dict) or not isinstance(policy, dict):
        raise ValueError('cv_evidence and cv_policy must be objects')
    ew, ow = policy.get('essential_weight', 2), policy.get('optional_weight', 1)
    minimum = policy.get('minimum_coverage', 0)
    gate = policy.get('require_essential_cv_evidence', True)
    if not (_positive(ew) and _positive(ow) and type(minimum) in (int,float) and 0 <= minimum <= 100 and type(gate) is bool):
        raise ValueError('Invalid CV policy')
    rows, seen = [], set()
    for req in requirements:
        name = req['fact']
        rid = req.get('id', _signature([name, {x: req[x] for x in ('equals','one_of','minimum','contains_all') if x in req}]))
        if rid in seen:
            raise ValueError('Duplicate CV requirement identity: '+str(rid))
        seen.add(rid)
        essential = req.get('essential', True) is not False
        weight = req.get('weight', ew if essential else ow)
        if not _positive(weight):
            raise ValueError('CV requirement weights must be finite and positive')
        raw = cv.get(name, [])
        if not isinstance(raw, list):
            raise ValueError('CV evidence for each fact must be a list')
        ids = set()
        valid = []
        for f in raw:
            if not isinstance(f,dict) or f.get('cv_version') != version or not all(_scalar(f.get(k)) for k in ('id','section','excerpt','source')) or f.get('verified') is not True:
                continue
            if f['id'] in ids:
                raise ValueError('Duplicate CV evidence ID for '+name)
            ids.add(f['id'])
            valid.append(f)
        claim, candidate = resolve(valid), resolve(facts.get(name,{}))
        if claim['status']!='resolved':
            status, reason = 'unknown', 'cv_'+claim['status']
        elif candidate['status']!='resolved':
            status, reason = 'unknown', 'candidate_'+candidate['status']
        elif _signature(claim['value']) != _signature(candidate['value']):
            status, reason = 'unknown', 'cv_candidate_conflict'
        else:
            status = compare(req, claim['value'])
            reason = {'met':'attested_cv_and_candidate_agree_and_meet_requirement',
                      'not_met':'attested_cv_and_candidate_agree_but_do_not_meet_requirement',
                      'unknown':'requirement_not_evaluable'}[status]
        rows.append({'requirement_id':str(rid),'fact':name,'essential':essential,'weight':weight,
                     'requirement_source':req.get('source'),'criterion':{x:req[x] for x in ('equals','one_of','minimum','contains_all') if x in req},
                     'status':status,'reason':reason,'candidate_sources':candidate['sources'],
                     'cv_evidence':[{'id':f['id'],'section':f['section'],'excerpt':f['excerpt'],'source':f['source']} for f in valid if f['source'] in claim['sources']],
                     'cv_claim':claim,'candidate_claim':candidate,'ignored_cv_records':len(raw)-len(valid)})
    total = sum(x['weight'] for x in rows)
    known = sum(x['weight'] for x in rows if x['status']!='unknown')
    met = sum(x['weight'] for x in rows if x['status']=='met')
    pct = lambda x: round(100*x/total,2) if total else None
    lower, upper = pct(met), pct(met+total-known)
    misses = [x['requirement_id'] for x in rows if x['essential'] and x['status']=='not_met']
    unknown = [x['requirement_id'] for x in rows if x['essential'] and x['status']=='unknown']
    state = 'blocked' if misses else 'needs_information' if gate and unknown else 'below_coverage_threshold' if lower is not None and lower < minimum else 'reviewable' if rows else 'no_requirements'
    return {'cv_version':version,'rows':rows,'state':state,'essential_not_met':misses,'essential_unknown':unknown,
            'coverage_lower_percent':lower,'coverage_upper_percent':upper,'determinate_percent':pct(known),
            'policy':{'essential_weight':ew,'optional_weight':ow,'minimum_coverage':minimum,'require_essential_cv_evidence':gate},
            'interpretation':'Evidence coverage bounds; not an ATS score, probability of hire, or employer decision.'}

def funnel(events, min_sample=5, same_job=None):
    """One latest observed status per explicitly identified application.
    Ambiguous identity/metadata/status is excluded, not silently imputed.
    """
    if not isinstance(events,list) or type(min_sample) is not int or min_sample<5:
        raise ValueError('application_events must be a list; analytics minimum sample must be >= 5')
    groups=defaultdict(list)
    invalid=0
    for e in events:
        if not isinstance(e,dict) or e.get('verified') is not True or not all(_scalar(e.get(k)) for k in ('application_id','company','title','role_family','cv_version','channel','source','status','status_date')):
            invalid+=1; continue
        try:
            day=date.fromisoformat(e['status_date'])
        except ValueError:
            invalid+=1; continue
        if day.isoformat()!=e['status_date'] or e['status'] not in STAGES:
            invalid+=1; continue
        groups[e['application_id']].append(e)
    eligible=[]
    conflicts=[]
    identity=defaultdict(set)
    for aid, rows in groups.items():
        for e in rows:
            rid=e.get('requisition_id')
            if _scalar(rid):
                identity[(e['company'].strip().casefold(),rid.strip().casefold())].add(aid)
    collisions={aid for ids in identity.values() if len(ids)>1 for aid in ids}
    # Use the planner's conservative identity comparison for records without a
    # requisition; keep distinct explicitly identified requisitions distinct.
    if same_job:
        aids=sorted(groups)
        for i, aid in enumerate(aids):
            for other in aids[i+1:]:
                if any(same_job(a,b) for a in groups[aid] for b in groups[other]):
                    collisions.update((aid,other))
    fields=('application_id','company','title','requisition_id','role_family','cv_version','channel')
    duplicate_events=0
    for aid, rows in sorted(groups.items()):
        distinct={_signature({k:e.get(k) for k in fields}) for e in rows}
        per_day=defaultdict(set)
        for e in rows: per_day[e['status_date']].add(e['status'])
        timeline=sorted(per_day)
        terminal_positions=[i for i,d in enumerate(timeline) if per_day[d]&TERMINAL]
        inconsistent_terminal=bool(terminal_positions and any(per_day[d]!=per_day[timeline[terminal_positions[0]]] for d in timeline[terminal_positions[0]:]))
        if aid in collisions or len(distinct)!=1 or any(len(v)>1 for v in per_day.values()) or inconsistent_terminal:
            conflicts.append(aid); continue
        latest=[e for e in rows if e['status_date']==max(per_day)]
        duplicate_events+=len(rows)-len(per_day)
        receipts=[]
        for e in rows:
            receipt=e.get('receipt')
            if e['status']=='submitted' and isinstance(receipt,dict) and receipt.get('verified') is True and all(_scalar(receipt.get(k)) for k in ('reference','source')):
                evidence={'reference':receipt['reference'],'source':receipt['source'],'status_date':e['status_date']}
                if evidence not in receipts: receipts.append(evidence)
        eligible.append({**{k:latest[0].get(k) for k in fields},'status':latest[0]['status'],'status_date':latest[0]['status_date'],
                         'sources':sorted({e['source'] for e in latest}),'receipt_evidence':sorted(receipts,key=lambda r:(r['status_date'],r['reference'],r['source'])),
                         'receipt_state':'attested' if receipts else 'not_evidenced'})
    def stats(rows):
        counts=Counter(e['status'] for e in rows)
        outcomes=counts['offer']+counts['rejected']
        return {'n':len(rows),'current_status_counts':{s:counts[s] for s in STAGES},
                'offer_or_rejection_n':outcomes,'offer_fraction_among_offer_or_rejection':round(counts['offer']/outcomes,3) if outcomes>=min_sample else None,
                'small_sample_suppressed':outcomes<min_sample}
    cohorts={}
    for dim in ('role_family','cv_version','channel'):
        cohorts[dim]={v:stats([e for e in eligible if e[dim]==v]) for v in sorted({e[dim] for e in eligible})}
    return {'input_event_count':len(events),'deduplicated_event_count':duplicate_events,'invalid_event_count':invalid,
            'excluded_conflicting_application_ids':conflicts,'included_applications':eligible,'overall':stats(eligible),
            'cohorts':cohorts,'minimum_outcome_sample':min_sample,
            'interpretation':'Observed latest statuses only; no inferred milestones, rejection causes, hiring probability, or causal CV/channel comparisons. Fraction excludes ongoing and withdrawn cases.'}


def review_summary(rows, questions, batch_limit):
    """Plan-only lifecycle. One exact approval remains a separate CLI action."""
    states=Counter(r['status'] for r in rows)
    grouped=defaultdict(list)
    for q in questions:
        field=q['field']
        # Shared candidate uncertainty may be answered once; retain all role-specific context.
        if field=='future_sponsorship' or field.startswith('requirement:'):
            label=field
        else:
            label=q['job_key']+' / '+field
        grouped[label].append(q)
    return {'workflow':['verified_open_posting','eligibility_and_cv_evidence','prepare_known_answers',
                        'resolve_unknowns','review_exact_snapshot','human_handoff','separately_attested_receipt'],
            'batch_limit':batch_limit,'role_count':len(rows),'status_counts':dict(sorted(states.items())),
            'consolidated_questions':[{'group':k,'role_questions':v} for k,v in sorted(grouped.items())],
            'approval_available':bool(states['ready_for_review'] and not questions and not states['blocked'] and not states['needs_information']),
            'submission_supported':False,'receipt_policy':'Receipt evidence is independent of approval; never infer submission or receipt from a plan.'}
