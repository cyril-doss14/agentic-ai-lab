import unittest
from agents import career, risk, incident

class Career(unittest.TestCase):

    def test_known_review(self):
        r = career.plan(career.demo())
        self.assertEqual(r['application_plans'][0]['answers']['degree']['answer'], 'MSc')
        self.assertEqual(r['questions_for_user'], [])
        self.assertFalse(career.approve(r, r['review_hash'])['submitted'])

    def test_unknown(self):
        d = career.demo()
        del d['facts']['degree']
        r = career.plan(d)
        self.assertEqual(r['application_plans'][0]['status'], 'needs_information')
        self.assertIsNone(r['application_plans'][0]['answers']['degree']['answer'])
        with self.assertRaises(ValueError):
            career.approve(r, r['review_hash'])

    def test_unverified(self):
        d = career.demo()
        d['facts']['degree']['verified'] = False
        self.assertIsNone(career.plan(d)['application_plans'][0]['answers']['degree']['answer'])

    def test_sponsor(self):
        d = career.demo()
        d['jobs'][0]['sponsorship']['value'] = 'unavailable'
        self.assertEqual(career.plan(d)['application_plans'][0]['status'], 'blocked')

    def test_dupe(self):
        d = career.demo()
        d['jobs'] += [d['jobs'][0].copy()]
        self.assertEqual(career.plan(d)['application_plans'][1]['status'], 'duplicate_or_previous')

    def test_hash(self):
        r = career.plan(career.demo())
        r['application_plans'][0]['answers']['degree']['answer'] = 'PhD'
        with self.assertRaises(ValueError):
            career.approve(r, r['review_hash'])

    def test_llm_guard(self):
        r = career.plan(career.demo(), lambda _: '["fake_fact"]')
        self.assertNotIn('fake_fact', str(r))
        self.assertEqual(r['application_plans'][0]['answers']['project']['status'], 'evidence_draft_review_required')

class Risk(unittest.TestCase):

    @classmethod
    def setUpClass(c):
        c.a = risk.RiskAnalystAgent()

    def test_temporal(self):
        self.assertLess(max((r['month'] for r in self.a.train)), min((r['month'] for r in self.a.test)))

    def test_metrics(self):
        m = self.a.run()['evidence']['evaluation']
        self.assertTrue(0 <= m['auc'] <= 1 and 0 <= m['brier'] <= 1)

    def test_calibration(self):
        self.assertEqual(sum((x['n'] for x in self.a.run()['evidence']['calibration'])), len(self.a.test))

    def test_loss(self):
        s = self.a.run()['evidence']['loss_scenarios']
        self.assertTrue(all((x['expected_loss'] <= y['expected_loss'] for x, y in zip(s, s[1:]))))

    def test_tool_guard(self):
        r = self.a.run('bad', lambda _: '["approve_loan"]')
        self.assertTrue(r['review_required'])
        self.assertNotIn('approve_loan', r['tool_trace'])

    def test_model_selection(self):
        self.assertEqual(self.a.run('evaluate', lambda p: '["evaluation"]' if 'tools' in p else '["E1"]')['tool_trace'], ['evaluation'])

class Incident(unittest.TestCase):

    def test_anomaly(self):
        r = incident.respond(incident.synthetic_data())
        self.assertEqual(r['incident_count'], 1)
        self.assertEqual(r['incidents'][0]['severity'], 'P1')

    def test_grounded(self):
        p = incident.respond(incident.synthetic_data())['incidents'][0]['remediation_proposal']
        self.assertIn('CHG-01', p['evidence'])
        self.assertFalse(p['executed'])

    def test_model_guard(self):
        p = incident.respond(incident.synthetic_data(), lambda _: 'restart_everything')['incidents'][0]
        self.assertEqual(p['decision_mode'], 'fallback')

    def test_dependency(self):
        d = incident.synthetic_data()
        d['changes'] = []
        self.assertEqual(incident.respond(d)['incidents'][0]['remediation_proposal']['action'], 'dependency_review')

    def test_healthy(self):
        d = incident.synthetic_data()
        d['metrics'] = d['metrics'][1:]
        self.assertEqual(incident.respond(d)['incident_count'], 0)
if __name__ == '__main__':
    unittest.main()
