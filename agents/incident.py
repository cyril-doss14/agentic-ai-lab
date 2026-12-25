"""Evidence-grounded incident response using synthetic data."""
import json
from statistics import median
RUNBOOKS = {'rollback_review': {'id': 'RB-01', 'title': 'Review rollback with service owner', 'checks': ['Validate deployment identifier and service', 'Review error traces and compatibility', 'Obtain service-owner approval before action']}, 'dependency_review': {'id': 'RB-02', 'title': 'Investigate dependencies and compare healthy instances', 'checks': ['Compare dependency health to baseline', 'Inspect error samples and affected instances', 'Agree on remediation with owner']}}

def synthetic_data():
    return {'metrics': [{'id': 'MET-01', 'service': 'payments', 'minute': 105, 'baseline_error_pct': [0.1, 0.2, 0.1, 0.3], 'error_pct': 8.4, 'baseline_p95_ms': [185, 190, 210, 200], 'p95_ms': 1250}, {'id': 'MET-02', 'service': 'catalog', 'minute': 105, 'baseline_error_pct': [0.1, 0.2, 0.1], 'error_pct': 0.2, 'baseline_p95_ms': [90, 100, 110], 'p95_ms': 110}], 'changes': [{'id': 'CHG-01', 'service': 'payments', 'minute': 100, 'kind': 'deployment', 'version': 'synthetic-v2'}], 'logs': [{'id': 'LOG-01', 'service': 'payments', 'message': 'Synthetic dependency timeout spike'}]}

def detect(metrics):
    out = []
    for m in metrics:
        er = m['error_pct'] / max(median(m['baseline_error_pct']), 0.1)
        lr = m['p95_ms'] / max(median(m['baseline_p95_ms']), 1)
        if er >= 3 or lr >= 2:
            out.append({'metric': m, 'severity': 'P1' if m['error_pct'] >= 5 else 'P2', 'error_ratio': round(er, 2), 'latency_ratio': round(lr, 2)})
    return sorted(out, key=lambda x: x['severity'])

def respond(data, model=None):
    incidents = []
    for a in detect(data['metrics']):
        m = a['metric']
        changes = [x for x in data['changes'] if x['service'] == m['service'] and 0 <= m['minute'] - x['minute'] <= 30]
        logs = [x for x in data['logs'] if x['service'] == m['service']]
        allowed = ['dependency_review']
        mode = 'deterministic'
        if any((x['kind'] == 'deployment' for x in changes)):
            allowed.insert(0, 'rollback_review')
        action = allowed[0]
        if model:
            try:
                candidate = model('Select exactly one allowed runbook ID. Never issue commands. ' + json.dumps({'allowed': allowed, 'anomaly': a, 'changes': changes, 'logs': logs})).strip()
                if candidate in allowed:
                    action = candidate
                    mode = 'model-assisted'
                else:
                    mode = 'fallback'
            except Exception:
                mode = 'fallback'
        rb = RUNBOOKS[action]
        findings = [{'claim': f"{m['service']} error rate {m['error_pct']}%; p95 latency {m['p95_ms']} ms.", 'evidence': [m['id']]}]
        if changes:
            findings.append({'claim': 'Recent same-service change is temporally associated; causation unproven.', 'evidence': [x['id'] for x in changes]})
        if logs:
            findings.append({'claim': 'Relevant synthetic service logs are available for review.', 'evidence': [x['id'] for x in logs]})
        incidents.append({'service': m['service'], 'severity': a['severity'], 'findings': findings, 'decision_mode': mode, 'tool_trace': ['detect_anomaly', 'correlate_changes', 'retrieve_runbook'], 'remediation_proposal': {'action': action, 'title': rb['title'], 'checks': rb['checks'], 'evidence': [rb['id'], m['id']] + [x['id'] for x in changes], 'status': 'AWAITING_HUMAN_APPROVAL', 'executed': False}})
    return {'environment': 'synthetic-demo', 'incident_count': len(incidents), 'incidents': incidents}
