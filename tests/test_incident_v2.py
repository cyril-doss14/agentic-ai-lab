import json
import subprocess
import sys
import unittest

from agents import incident


class IncidentV2(unittest.TestCase):
    def test_ranked_temporal_candidates(self):
        result = incident.respond(incident.synthetic_data())['incidents'][0]
        ranked = result['ranked_change_hypotheses']
        self.assertEqual([r['id'] for r in ranked], ['CHG-01', 'CHG-02'])
        self.assertGreater(ranked[0]['heuristic_score'], ranked[1]['heuristic_score'])
        self.assertEqual(result['causality'], 'unconfirmed')

    def test_duplicate_and_repeat_service(self):
        data = incident.synthetic_data()
        data['metrics'] += [dict(data['metrics'][0]), incident.metric('payments', 'MET-05', errors=3)]
        report = incident.respond(data)
        self.assertEqual(report['incident_count'], 1)
        self.assertEqual(report['incidents'][0]['additional_anomaly_evidence'], ['MET-05'])

    def test_conflicting_id(self):
        data = incident.synthetic_data()
        data['metrics'].append(dict(data['metrics'][0], error_pct=99))
        with self.assertRaises(ValueError):
            incident.respond(data)

    def test_invalid_numeric(self):
        data = incident.synthetic_data()
        data['metrics'][0]['error_pct'] = float('nan')
        with self.assertRaises(ValueError):
            incident.respond(data)

    def test_fixture_noise_and_severity(self):
        data = {'metrics': [
            incident.metric('checkout', 'X1', errors=3),
            incident.metric('identity', 'X2', errors=.7),
            incident.metric('inventory', 'X3', latency=1100),
        ]}
        report = incident.respond(data)
        self.assertEqual([(r['service'],r['severity']) for r in report['incidents']],
                         [('inventory','P1'),('checkout','P2')])
        self.assertEqual(incident.evaluate()['false_positive_rate'], 0)
        self.assertEqual(incident.evaluate()['tp'], 3)

    def test_dependency_cannot_authorize_rollback(self):
        data = incident.synthetic_data()
        data['changes'] = [{'id':'D1','service':'identity','minute':104,'kind':'deployment'}]
        report = incident.respond(data, lambda _: 'rollback_review')['incidents'][0]
        self.assertEqual(report['decision_mode'], 'fallback')
        self.assertFalse(report['remediation_proposal']['executed'])
        self.assertEqual(report['remediation_proposal']['action'], 'dependency_review')

    def test_cli_entrypoint(self):
        result = subprocess.run([sys.executable, 'cli.py', 'incident'], check=True,
                                capture_output=True, text=True)
        report = json.loads(result.stdout)
        self.assertEqual(report['incident_count'], 1)
        self.assertIn('fixture_evaluation', report)
        self.assertEqual(report['incidents'][0]['remediation_proposal']['status'],'AWAITING_HUMAN_APPROVAL')
