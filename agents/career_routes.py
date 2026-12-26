"""Opt-in dual-route planning for synthetic, attested work-authorisation evidence."""
from datetime import date
import math


def day(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == value else None


def route_policy(raw):
    if not isinstance(raw, dict):
        raise ValueError('route_policy must be an object')
    if raw.get('mode') != 'dual_lane':
        raise ValueError('route_policy.mode must be dual_lane')
    as_of = day(raw.get('as_of'))
    minimum = raw.get('minimum_fit_percent', 70)
    if as_of is None or type(minimum) not in (int,float) or not math.isfinite(minimum) or not 0 <= minimum <= 100:
        raise ValueError('route_policy requires an ISO as_of date and fit threshold from 0 to 100')
    return {'mode':'dual_lane','as_of':as_of.isoformat(),'minimum_fit_percent':minimum}


def assess(job, policy, candidate, employer, need, resolve):
    terms = job.get('work_authorisation_policy', {})
    if not isinstance(terms,dict):
        raise ValueError('work_authorisation_policy must be an object')
    current = candidate('current_work_authorised')
    expires = candidate('work_permission_expires')
    requirements = {name:resolve(terms.get(name,{})) for name in (
        'accepts_time_limited_rights','requires_indefinite_rights','excludes_future_sponsorship_need',
        'contract_type','required_until','sponsorship_covers_required_period')}
    as_of = day(policy['as_of'])
    expiry = day(expires['value'])
    blocked, unknown = [], []
    if current['value'] is False:
        blocked.append('current_work_not_authorised')
    elif current['value'] is not True:
        unknown.append('current_work_authorisation')
    if expiry is None:
        unknown.append('work_permission_expiry')
    elif expiry < as_of:
        blocked.append('permission_expired')
    if type(need['value']) is not bool:
        unknown.append('future_sponsorship_need')
    for name in ('accepts_time_limited_rights','requires_indefinite_rights','excludes_future_sponsorship_need'):
        value = requirements[name]['value']
        if type(value) is not bool:
            unknown.append(name)
        elif name=='accepts_time_limited_rights' and not value:
            blocked.append('time_limited_rights_not_accepted')
        elif name=='requires_indefinite_rights' and value:
            blocked.append('indefinite_rights_required')
        elif name=='excludes_future_sponsorship_need' and value and need['value'] is True:
            blocked.append('future_sponsorship_need_excluded')
    contract = requirements['contract_type']['value']
    until = day(requirements['required_until']['value'])
    if contract not in ('permanent','fixed'):
        unknown.append('contract_type')
    elif contract=='fixed' and until is None:
        unknown.append('fixed_programme_end')
    elif until is None and requirements['required_until']['status'] in ('resolved','conflict'):
        unknown.append('required_until_invalid_or_conflict')
    if until is not None and expiry is not None:
        if until < as_of:
            blocked.append('required_period_ended')
        elif until > expiry:
            coverage = requirements['sponsorship_covers_required_period']['value']
            if employer!='offered' or coverage is False:
                blocked.append('required_period_exceeds_permission_without_sponsorship')
            elif coverage is not True:
                unknown.append('verify_sponsorship_covers_required_period')
    route = 'sponsorship_first' if employer=='offered' else 'experience'
    return {'candidate_route':route,'route':None if blocked or unknown else route,
            'eligibility_state':'blocked' if blocked else 'needs_information' if unknown else 'currently_eligible',
            'reason_codes':blocked+unknown,'blocked_reasons':blocked,'unknown_reasons':unknown,
            'work_authorisation_evidence':requirements,
            'future_sponsorship_state':employer,
            'future_sponsorship_guaranteed':False,
            'interpretation':'Experience route is a current-work eligibility route, not a successful future sponsorship gate or promise of employment beyond current permission.'}


def fit(row, policy):
    if row.get('cv_match'):
        value=row['cv_match']['coverage_lower_percent']
        basis='attested_cv_evidence_lower_bound'
    else:
        criteria=row.get('eligibility',[])
        value=round(100*sum(x['status']=='met' for x in criteria)/len(criteria),2) if criteria else None
        basis='structured_requirement_match_fraction'
    return {'percent':value,'basis':basis,'threshold':policy['minimum_fit_percent'],
            'strong':value is not None and value>=policy['minimum_fit_percent']}


def rank(rows):
    lanes={'sponsorship_first':[],'experience':[]}
    for row in rows:
        route=row.get('route_assessment',{})
        lane=route.get('route')
        if lane and row.get('fit',{}).get('strong') and row['status'] in ('ready_for_review','needs_information') and row.get('route_rankable'):
            lanes[lane].append({'job_key':row['job_key'],'fit_percent':row['fit']['percent'],'status':row['status'],
                                'future_sponsorship_state':route['future_sponsorship_state']})
    for lane in lanes:
        lanes[lane].sort(key=lambda x:(-x['fit_percent'],x['job_key']))
        for i,r in enumerate(lanes[lane],1):r['rank']=i
    return {'order':['sponsorship_first','experience'],'lanes':lanes,'qualified_count':sum(map(len,lanes.values())),
            'interpretation':'Ranked separately using recorded evidence coverage, not ATS probability. No quota filling; verify each role. Approval never submits.'}
