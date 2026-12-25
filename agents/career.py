"""Career evidence resolver and review-only batch planner. Does not submit."""
import hashlib, json, re

def canon(x):
    return re.sub('[^a-z0-9]+', ' ', str(x).casefold()).strip()

def key(j):
    return '|'.join((canon(j['company']), canon(j.get('requisition_id') or j['title']), '' if j.get('requisition_id') else canon(j.get('location', ''))))

def alias(j):
    return '|'.join((canon(j.get(k, '')) for k in ('company', 'title', 'location')))

def hash_report(r):
    return hashlib.sha256(json.dumps(r, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()

def verified(f, k='value'):
    return isinstance(f, dict) and f.get('verified') is True and bool(f.get('source')) and (k in f) and (f[k] not in (None, ''))

def plan(data, model=None):
    batch = data['batch_id']
    if not isinstance(batch, str) or not batch.strip():
        raise ValueError('Named batch required')
    facts = data.get('facts', {})
    history = {key(x) for x in data.get('history', [])}
    historic_alias = {alias(x) for x in data.get('history', [])}
    seen = set()
    seen_alias = set()
    rows = []
    questions = []
    for job in data['jobs']:
        jid, aid = (key(job), alias(job))
        row = {'job_key': jid, 'company': job['company'], 'role': job['title'], 'source': job.get('source'), 'answers': {}, 'eligibility': [], 'tool_trace': []}
        if jid in history or aid in historic_alias or jid in seen or (aid in seen_alias):
            row.update(status='duplicate_or_previous', tool_trace=['deduplicate'])
            rows.append(row)
            continue
        seen.add(jid)
        seen_alias.add(aid)
        blocked = False
        pending = []

        def ask(field, q):
            pending.append({'job_key': jid, 'field': field, 'question': q})
        row['tool_trace'].append('verify_posting')
        if job.get('verified') is not True or not job.get('source') or job.get('is_open') is not True:
            ask('posting', 'Verify the active employer vacancy')
            blocked = True
        row['tool_trace'].append('check_sponsorship')
        need = facts.get('future_sponsorship_required', {})
        offer = job.get('sponsorship', {})
        row['sponsorship'] = {'employer': offer['value'] if verified(offer) else 'unknown', 'source': offer.get('source') if verified(offer) else None, 'future_need': need.get('value') if verified(need) else None}
        if not verified(need) or type(need['value']) is not bool:
            ask('future_sponsorship', 'Confirm future sponsorship need')
        elif need['value'] and row['sponsorship']['employer'] == 'unavailable':
            blocked = True
        elif need['value'] and row['sponsorship']['employer'] != 'offered':
            ask('sponsorship', 'Verify vacancy-level sponsorship; a sponsor register is not sufficient')
        for req in job.get('requirements', []):
            f = facts.get(req['fact'], {})
            status = 'unknown'
            if not verified(req, 'equals') or not verified(f):
                ask('requirement:' + req['fact'], 'Verify ' + req['fact'])
            elif type(f['value']) is type(req['equals']) and f['value'] == req['equals']:
                status = 'met'
            else:
                status = 'not_met'
                blocked = True
            row['eligibility'].append({'fact': req['fact'], 'status': status, 'candidate_source': f.get('source') if verified(f) else None, 'requirement_source': req.get('source')})
        row['tool_trace'].append('resolve_answers')
        for q in job.get('questions', []):
            qid = q['id']
            f = facts.get(q.get('fact', ''), {})
            if q.get('type') == 'fact' and verified(f):
                row['answers'][qid] = {'answer': f['value'], 'status': 'verified_fact', 'sources': [f['source']]}
            elif q.get('type') == 'narrative' and q.get('fact_keys') and all((verified(facts.get(k, {})) for k in q['fact_keys'])):
                options = {k: facts[k] for k in q['fact_keys']}
                order = list(options)
                mode = 'deterministic'
                if model:
                    try:
                        val = json.loads(model('Select relevant fact IDs as a JSON array only for this question. Never generate facts. ' + json.dumps({'question': q.get('text', qid), 'evidence': options})))
                        if isinstance(val, list) and val and all((isinstance(x, str) and x in options for x in val)):
                            order = list(dict.fromkeys(val))
                            mode = 'model-assisted'
                        else:
                            mode = 'fallback'
                    except Exception:
                        mode = 'fallback'
                row['answers'][qid] = {'answer': '; '.join((str(options[k]['value']) for k in order)), 'status': 'evidence_draft_review_required', 'decision_mode': mode, 'sources': [options[k]['source'] for k in order]}
            else:
                row['answers'][qid] = {'answer': None, 'status': 'unknown', 'sources': []}
                ask('question:' + qid, q.get('text', qid))
        questions.extend(pending)
        row['status'] = 'blocked' if blocked else 'needs_information' if pending else 'ready_for_review'
        rows.append(row)
    report = {'batch_id': batch, 'application_plans': rows, 'questions_for_user': questions, 'review_required': True, 'submission_supported': False}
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
