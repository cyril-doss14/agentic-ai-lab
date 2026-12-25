"""Synthetic incident triage: detection, evidence ranking, and approval-only proposals.

Thresholds are demonstration policy, not calibrated production SLOs.
"""
import json
import math
from statistics import median

RUNBOOKS = {
    'rollback_review': {'id': 'RB-01', 'title': 'Review rollback with service owner',
                        'checks': ['Validate deployment identifier and service', 'Review error traces and compatibility', 'Obtain service-owner approval before action']},
    'dependency_review': {'id': 'RB-02', 'title': 'Investigate dependencies and compare healthy instances',
                          'checks': ['Compare dependency health to baseline', 'Inspect error samples and affected instances', 'Agree on remediation with owner']},
}
POLICY = {'error_ratio': 3, 'error_delta_pct': 1, 'latency_ratio': 2,
          'latency_delta_ms': 100, 'p1_error_pct': 5, 'p1_latency_ms': 1000,
          'change_window_minutes': 30}


def metric(service, key, minute=105, errors=.2, latency=210):
    return {'id': key, 'service': service, 'minute': minute,
            'baseline_error_pct': [.1, .2, .1, .3], 'error_pct': errors,
            'baseline_p95_ms': [185, 190, 210, 200], 'p95_ms': latency}


def synthetic_data():
    return {
        'metrics': [
            metric('payments', 'MET-01', errors=8.4, latency=1250),
            metric('catalog', 'MET-02', latency=110),
            metric('checkout', 'MET-03', latency=230),
            metric('identity', 'MET-04', latency=200),
        ],
        'changes': [
            {'id': 'CHG-01', 'service': 'payments', 'minute': 100, 'kind': 'deployment', 'version': 'synthetic-v2'},
            {'id': 'CHG-02', 'service': 'identity', 'minute': 101, 'kind': 'configuration'},
            {'id': 'CHG-03', 'service': 'payments', 'minute': 60, 'kind': 'deployment'},
            {'id': 'CHG-04', 'service': 'payments', 'minute': 110, 'kind': 'deployment'},
        ],
        'dependencies': {'payments': ['identity'], 'checkout': ['payments']},
        'logs': [{'id': 'LOG-01', 'service': 'payments', 'minute': 104,
                  'message': 'Synthetic dependency timeout spike'}],
    }


def unique_events(items):
    """Keep repeated identical records once, reject ambiguous evidence IDs."""
    seen = {}
    for event in items:
        key = event['id']
        if not isinstance(key, str) or not key:
            raise ValueError('Evidence ID must be a nonempty string')
        if key in seen and seen[key] != event:
            raise ValueError('Conflicting duplicate evidence ID: ' + key)
        seen[key] = event
    return list(seen.values())


def validate_number(value, low=0, high=math.inf):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError('Invalid metric value')
    return value


def baseline(values, high=math.inf):
    if not isinstance(values, list) or len(values) < 3:
        raise ValueError('A baseline needs at least three observations')
    return median([validate_number(x, high=high) for x in values])


def detect(metrics):
    """Combine relative and absolute breach thresholds to suppress low-base noise."""
    out = []
    for m in unique_events(metrics):
        error = validate_number(m['error_pct'], high=100)
        latency = validate_number(m['p95_ms'])
        validate_number(m['minute'])
        eb = baseline(m['baseline_error_pct'], 100)
        lb = baseline(m['baseline_p95_ms'])
        er, lr = error / max(eb, .1), latency / max(lb, 1)
        e_breach = er >= POLICY['error_ratio'] and error - eb >= POLICY['error_delta_pct']
        l_breach = lr >= POLICY['latency_ratio'] and latency - lb >= POLICY['latency_delta_ms']
        if e_breach or l_breach:
            reasons = []
            if e_breach: reasons.append('error rate exceeds relative and absolute thresholds')
            if l_breach: reasons.append('latency exceeds relative and absolute thresholds')
            p1 = (e_breach and error >= POLICY['p1_error_pct']) or (l_breach and latency >= POLICY['p1_latency_ms'])
            out.append({'metric': m, 'severity': 'P1' if p1 else 'P2',
                        'error_ratio': round(er, 2), 'latency_ratio': round(lr, 2),
                        'baseline_error_pct': eb, 'baseline_p95_ms': lb,
                        'severity_reasons': reasons})
    return sorted(out, key=lambda x: (x['severity'], -x['metric']['error_pct'],
                                     -x['metric']['p95_ms'], x['metric']['minute']))


def rank_changes(m, changes, dependencies):
    """Heuristic rank, not probability; later/out-of-window changes excluded."""
    ranked = []
    for c in changes:
        elapsed = m['minute'] - validate_number(c['minute'])
        if not 0 <= elapsed <= POLICY['change_window_minutes']:
            continue
        direct = c['service'] == m['service']
        if not direct and c['service'] not in dependencies.get(m['service'], []):
            continue
        score = (60 if direct else 30) + (30 - elapsed) + (10 if c['kind'] == 'deployment' else 0)
        ranked.append({'id': c['id'], 'service': c['service'], 'kind': c['kind'],
                       'minutes_before_anomaly': elapsed, 'relationship': 'same-service' if direct else 'declared-dependency',
                       'heuristic_score': score, 'confidence': 'hypothesis_only'})
    return sorted(ranked, key=lambda x: (-x['heuristic_score'], x['id']))


def evaluate():
    """Explicitly labeled, tiny artificial regression fixture (not field accuracy)."""
    cases = [
        (metric('payments', 'EV-1', errors=8, latency=1250), True),
        (metric('inventory', 'EV-2', latency=600), True),
        (metric('catalog', 'EV-3', errors=.7, latency=220), False),
        (metric('identity', 'EV-4', errors=.3, latency=200), False),
        (dict(metric('search', 'EV-5', latency=30), baseline_p95_ms=[8, 10, 11]), False),
        (metric('checkout', 'EV-6', errors=2.3, latency=200), True),
    ]
    predicted = {a['metric']['id'] for a in detect([m for m, _ in cases])}
    tp = sum(m['id'] in predicted and expected for m, expected in cases)
    fp = sum(m['id'] in predicted and not expected for m, expected in cases)
    fn = sum(m['id'] not in predicted and expected for m, expected in cases)
    tn = len(cases) - tp - fp - fn
    return {'dataset': 'six hand-labeled artificial cases', 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'false_positive_rate': fp / (fp + tn) if fp + tn else None,
            'limitations': 'Tiny illustrative fixture; no production generalization or calibration established.'}


def respond(data, model=None):
    incidents = []
    metrics = unique_events(data['metrics'])
    changes = unique_events(data.get('changes', []))
    logs = unique_events(data.get('logs', []))
    # Evidence IDs cannot refer to multiple incompatible record types.
    unique_events(metrics + changes + logs)
    dependencies = data.get('dependencies', {})
    for a in detect(metrics):
        m = a['metric']
        ranked = rank_changes(m, changes, dependencies)
        related_logs = [x for x in logs if x['service'] == m['service'] and
                        ('minute' not in x or 0 <= m['minute'] - validate_number(x['minute']) <= 30)]
        allowed = ['dependency_review']
        if any(x['kind'] == 'deployment' and x['relationship'] == 'same-service' for x in ranked):
            allowed.insert(0, 'rollback_review')
        action, mode = allowed[0], 'deterministic'
        if model:
            try:
                # No arbitrary command execution; model output must be a known ID.
                candidate = model('Select exactly one allowed runbook ID. Never issue commands. ' +
                                  json.dumps({'allowed': allowed, 'anomaly': a, 'ranked_changes': ranked,
                                              'log_evidence_ids': [x['id'] for x in related_logs]})).strip()
                if candidate in allowed:
                    action, mode = candidate, 'model-assisted'
                else:
                    mode = 'fallback'
            except Exception:
                mode = 'fallback'
        rb = RUNBOOKS[action]
        findings = [{'claim': f"{m['service']} error rate {m['error_pct']}%; p95 latency {m['p95_ms']} ms.",
                     'evidence': [m['id']]}]
        if ranked:
            findings.append({'claim': 'Recent change candidates rank by declared relationship, timing and deployment type; causation unproven.',
                             'evidence': [x['id'] for x in ranked]})
        if related_logs:
            findings.append({'claim': 'Relevant synthetic service logs are available for review.',
                             'evidence': [x['id'] for x in related_logs]})
        incidents.append({'service': m['service'], 'severity': a['severity'], 'findings': findings,
                          'metric_evidence': {k: v for k, v in a.items() if k != 'metric'},
                          'ranked_change_hypotheses': ranked, 'causality': 'unconfirmed',
                          'uncertainty': 'Correlation and declared dependency do not establish causation. Validate traces and change impact.',
                          'decision_mode': mode, 'tool_trace': ['detect_anomaly', 'correlate_changes', 'retrieve_runbook'],
                          'remediation_proposal': {'action': action, 'title': rb['title'], 'checks': list(rb['checks']),
                                                   'evidence': [rb['id'], m['id']] + [x['id'] for x in ranked],
                                                   'status': 'AWAITING_HUMAN_APPROVAL', 'executed': False}})
    # Multiple anomalous windows for one service form one incident candidate;
    # retain the most severe observation and audit the other metric IDs.
    grouped = {}
    for incident in incidents:
        key = incident['service']
        mid = incident['findings'][0]['evidence'][0]
        if key in grouped:
            grouped[key]['additional_anomaly_evidence'].append(mid)
        else:
            incident['additional_anomaly_evidence'] = []
            grouped[key] = incident
    return {'environment': 'synthetic-demo', 'incident_count': len(grouped),
            'incidents': list(grouped.values()), 'policy': dict(POLICY),
            'fixture_evaluation': evaluate()}
