"""Career evidence resolver and review-only batch planner. Does not submit."""
import hashlib, json, re
from .career_insights import cv_audit, funnel, review_summary
from .career_routes import route_policy, assess, fit, rank

def canon(x):
    return re.sub('[^a-z0-9]+', ' ', str(x).casefold()).strip()

def key(j):
    return '|'.join((canon(j['company']), canon(j.get('requisition_id') or j['title']), '' if j.get('requisition_id') else canon(j.get('location', ''))))

def alias(j):
    return '|'.join((canon(j.get(k, '')) for k in ('company', 'title', 'location')))

def hash_report(r):
    return hashlib.sha256(json.dumps(r, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()

def verified(f, k='value'):
    """A supplied attestation is not an independent verification."""
    return (isinstance(f, dict) and f.get('verified') is True
            and isinstance(f.get('source'), str) and bool(f['source'].strip())
            and k in f and f[k] not in (None, ''))


def resolve(raw):
    """Resolve one claim or a list of attestations without guessing between conflicts."""
    claims = raw if isinstance(raw, list) else [raw]
    accepted = [c for c in claims if verified(c)]
    rejected = len(claims) - len(accepted)
    groups = {}
    for claim in accepted:
        # Canonical JSON preserves distinctions such as boolean versus integer.
        signature = json.dumps(claim['value'], sort_keys=True, ensure_ascii=False, allow_nan=False)
        group = groups.setdefault(signature, {'value': claim['value'], 'sources': []})
        if claim['source'] not in group['sources']:
            group['sources'].append(claim['source'])
    sources = sorted(set(c['source'] for c in accepted))
    if not groups:
        return {'status': 'missing_or_unverified', 'value': None, 'sources': [], 'ignored': rejected}
    if len(groups) != 1:
        return {'status': 'conflict', 'value': None, 'sources': sources, 'ignored': rejected,
                'alternatives': sorted(groups.values(), key=lambda g: json.dumps(g['value'],sort_keys=True))}
    return {'status': 'resolved', 'value': next(iter(groups.values()))['value'], 'sources': sources, 'ignored': rejected}


def same_job(a, b):
    if canon(a['company']) != canon(b['company']):
        return None
    ar, br = canon(a.get('requisition_id') or ''), canon(b.get('requisition_id') or '')
    if ar and br:
        return 'same_requisition' if ar == br else None
    if canon(a['title']) != canon(b['title']):
        return None
    al, bl = canon(a.get('location') or ''), canon(b.get('location') or '')
    if al and bl and al != bl:
        return None
    return 'title_location_alias' if al and bl else 'potential_duplicate_missing_location'


def compare_requirement(req, value):
    """Return met / not_met / unknown; do not coerce ambiguous types."""
    operations = [op for op in ('equals', 'one_of', 'minimum', 'contains_all') if op in req]
    if len(operations) != 1:
        return 'unknown'
    op = operations[0]
    if not verified(req, op):
        return 'unknown'
    target = req[op]
    if op == 'equals':
        match = type(value) is type(target) and value == target
    elif op == 'one_of':
        if not isinstance(target, list) or not target:
            return 'unknown'
        match = any(type(value) is type(x) and value == x for x in target)
    elif op == 'minimum':
        if type(value) not in (int, float) or type(target) not in (int, float):
            return 'unknown'
        match = value >= target
    else:
        if not isinstance(value, list) or not isinstance(target, list) or not target:
            return 'unknown'
        match = all(any(type(v) is type(x) and v == x for v in value) for x in target)
    return 'met' if match else 'not_met'


def plan(data, model=None):
    batch = data['batch_id']
    if not isinstance(batch, str) or not batch.strip():
        raise ValueError('Named batch required')
    dual = route_policy(data['route_policy']) if 'route_policy' in data else None
    batch_limit = data.get('batch_limit',5) if any(x in data for x in ('batch_limit','cv_evidence','application_events','route_policy')) else None
    if batch_limit is not None and (type(batch_limit) is not int or not 1 <= batch_limit <= 5 or len(data['jobs'])>batch_limit):
        raise ValueError('V3 named batches contain at most five roles; split the batch instead of silently dropping roles')
    facts = data.get('facts', {})
    history = list(data.get('history', []))
    analytics = None
    if 'application_events' in data:
        analytics = funnel(data['application_events'], data.get('analytics_min_sample',5), same_job)
        history.extend(analytics['included_applications'])
    seen = []
    rows, questions = [], []
    for job in data['jobs']:
        jid = key(job)
        row = {'job_key': jid, 'company': job['company'], 'role': job['title'],
               'source': job.get('source'), 'answers': {}, 'eligibility': [], 'tool_trace': [],
               'evidence_audit': {}}
        duplicate = next(((prior, same_job(job, prior)) for prior in history + seen
                          if same_job(job, prior)), None)
        if duplicate:
            prior, reason = duplicate
            row.update(status='duplicate_or_previous', tool_trace=['deduplicate'],
                       duplicate_reason=reason, duplicate_of=key(prior))
            rows.append(row)
            continue
        seen.append(job)
        blocked = False
        pending = []

        def ask(field, q, reason=None):
            question = {'job_key': jid, 'field': field, 'question': q}
            if reason:
                question['reason'] = reason
            pending.append(question)

        def candidate(name):
            result = resolve(facts.get(name, {}))
            row['evidence_audit'][name] = result
            return result

        row['tool_trace'].append('verify_posting')
        if job.get('verified') is not True or not isinstance(job.get('source'), str) or not job['source'].strip() or job.get('is_open') is not True:
            ask('posting', 'Verify the active employer vacancy')
            blocked = True
        row['tool_trace'].append('check_sponsorship')
        need = candidate('future_sponsorship_required')
        offer = resolve(job.get('sponsorship', {}))
        row['evidence_audit']['employer_sponsorship'] = offer
        employer = offer['value'] if offer['value'] in ('offered', 'unavailable') else 'unknown'
        row['sponsorship'] = {'employer': employer, 'source': offer['sources'][0] if offer['sources'] else None,
                              'sources': offer['sources'], 'future_need': need['value']}
        if dual is not None:
            route = assess(job, dual, candidate, employer, need, resolve)
            row['route_assessment'] = route
            row['tool_trace'].append('verify_current_work_authorisation')
            if route['blocked_reasons']:
                blocked = True
            for reason in route['unknown_reasons']:
                ask('work_authorisation:'+reason, 'Verify work-authorisation eligibility: '+reason, reason)
        elif type(need['value']) is not bool:
            ask('future_sponsorship', 'Confirm future sponsorship need', need['status'])
        elif need['value'] and employer == 'unavailable':
            blocked = True
        elif need['value'] and employer != 'offered':
            ask('sponsorship', 'Verify vacancy-level sponsorship; a sponsor register is not sufficient', offer['status'])
        for req in job.get('requirements', []):
            name = req['fact']
            f = candidate(name)
            status = compare_requirement(req, f['value']) if f['status'] == 'resolved' else 'unknown'
            essential = req.get('essential', True) is not False
            if status == 'unknown' and essential:
                ask('requirement:' + name, 'Verify ' + name, f['status'] if f['status'] != 'resolved' else 'requirement_not_evaluable')
            elif status == 'not_met' and essential:
                blocked = True
            row['eligibility'].append({'fact': name, 'status': status, 'essential': essential,
                                       'candidate_source': f['sources'][0] if f['sources'] else None,
                                       'candidate_sources': f['sources'],
                                       'requirement_source': req.get('source')})
        if 'cv_evidence' in data:
            audit = cv_audit(job.get('requirements', []), facts, data['cv_evidence'],
                             job.get('cv_version', data.get('cv_version')), data.get('cv_policy',{}), resolve, compare_requirement)
            row['cv_match'] = audit
            row['tool_trace'].append('audit_cv_evidence')
            if audit['state'] == 'blocked':
                blocked = True
            elif audit['state'] in ('needs_information','below_coverage_threshold','no_requirements'):
                ask('cv_evidence','Review CV requirement evidence and coverage',audit['state'])
        if dual is not None:
            row['fit'] = fit(row,dual)
            if not row['fit']['strong']:
                ask('fit','Verify sufficient role-specific evidence before ranking','below_fit_threshold_or_unknown')
            row['route_rankable'] = not blocked and not pending
        row['tool_trace'].append('resolve_answers')
        ids = set()
        for q in job.get('questions', []):
            qid = q['id']
            if qid in ids:
                raise ValueError('Duplicate question ID: ' + str(qid))
            ids.add(qid)
            names = [q.get('fact', '')] if q.get('type') == 'fact' else q.get('fact_keys', []) if q.get('type') == 'narrative' else []
            options = {k: candidate(k) for k in names}
            if q.get('type') == 'fact' and names and options[names[0]]['status'] == 'resolved':
                f = options[names[0]]
                row['answers'][qid] = {'answer': f['value'], 'status': 'verified_fact', 'sources': f['sources']}
            elif q.get('type') == 'narrative' and options and all(f['status'] == 'resolved' for f in options.values()):
                order = list(options)
                mode = 'deterministic'
                if model:
                    try:
                        val = json.loads(model('Select relevant fact IDs as a JSON array only for this question. Never generate facts. ' + json.dumps({'question': q.get('text', qid), 'evidence': options})))
                        if isinstance(val, list) and val and all(isinstance(x, str) and x in options for x in val):
                            order = list(dict.fromkeys(val))
                            mode = 'model-assisted'
                        else:
                            mode = 'fallback'
                    except Exception:
                        mode = 'fallback'
                row['answers'][qid] = {'answer': '; '.join(str(options[k]['value']) for k in order),
                                       'status': 'evidence_draft_review_required', 'decision_mode': mode,
                                       'sources': sorted(set(s for k in order for s in options[k]['sources']))}
            else:
                reasons = {k: v['status'] for k, v in options.items() if v['status'] != 'resolved'}
                row['answers'][qid] = {'answer': None, 'status': 'unknown', 'sources': [], 'unresolved_facts': reasons}
                ask('question:' + qid, q.get('text', qid), 'conflict' if 'conflict' in reasons.values() else 'missing_or_unverified')
        questions.extend(pending)
        row['status'] = 'blocked' if blocked else 'needs_information' if pending else 'ready_for_review'
        rows.append(row)
    report = {'batch_id': batch, 'application_plans': rows, 'questions_for_user': questions,
              'review_required': True, 'submission_supported': False,
              'evidence_policy': 'Input attestations only; conflicts abstain; optional requirements never block; human review required'}
    if analytics is not None:
        report['outcome_analytics'] = analytics
    if dual is not None:
        report['route_policy'] = dual
        report['ranked_routes'] = rank(rows)
    if batch_limit is not None:
        report['batch_readiness'] = review_summary(rows,questions,batch_limit)
    report['review_hash'] = hash_report(report)
    return report

def approve(report, token):
    body = dict(report)
    recorded = body.pop('review_hash', None)
    if token != recorded or recorded != hash_report(body):
        raise ValueError('Review hash does not match the exact unchanged batch')
    if report['questions_for_user'] or any((x['status'] in ('blocked', 'needs_information') for x in report['application_plans'])):
        raise ValueError('Resolve uncertainties or remove blocked jobs before review')
    ready = [x['job_key'] for x in report['application_plans'] if x['status'] == 'ready_for_review']
    if not ready:
        raise ValueError('No ready applications')
    return {'batch_id': report['batch_id'], 'review_hash': token, 'approved_for_human_handoff': ready, 'submitted': False}

def demo():
    F = lambda v, s: {'value': v, 'source': s, 'verified': True}
    job = {'company': 'Example Labs', 'title': 'Junior Analyst', 'location': 'Example City', 'requisition_id': 'EX-001', 'verified': True, 'is_open': True, 'source': 'synthetic/employer/EX-001', 'sponsorship': F('offered', 'synthetic/employer/visa'), 'requirements': [{'fact': 'degree', 'equals': 'MSc', 'source': 'synthetic/employer/requirements', 'verified': True}], 'questions': [{'id': 'degree', 'type': 'fact', 'fact': 'degree'}, {'id': 'project', 'type': 'narrative', 'text': 'Relevant project', 'fact_keys': ['project']}]}
    return {'batch_id': 'fictional-demo', 'facts': {'degree': F('MSc', 'synthetic/transcript'), 'future_sponsorship_required': F(True, 'synthetic/confirmation'), 'project': F('Completed a synthetic forecasting evaluation', 'synthetic/project-log')}, 'jobs': [job], 'history': []}
