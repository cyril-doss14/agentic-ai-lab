"""Temporal calibration and paired synthetic stress test regressions."""
import unittest
from statistics import mean
from agents import risk


class RiskV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = risk.RiskAnalystAgent()

    def test_temporal_split(self):
        a = self.a
        self.assertEqual([len(a.train), len(a.validation), len(a.test)], [400, 200, 200])
        self.assertLess(max(r['month'] for r in a.train), min(r['month'] for r in a.validation))
        self.assertLess(max(r['month'] for r in a.validation), min(r['month'] for r in a.test))

    def test_calibration_rank_and_fit(self):
        a = self.a
        adjusted = risk.adjust(a.validation_ps, a.calibration_offset)
        self.assertAlmostEqual(mean(adjusted), mean(r['default'] for r in a.validation), places=9)
        output = a.calibration_validation()
        self.assertEqual(output['test']['raw']['auc'], output['test']['adjusted']['auc'])
        self.assertEqual(sum(b['n'] for b in output['adjusted_test_bins']), len(a.test))

    def test_bootstrap_repeatable_and_paired(self):
        a = self.a
        equal = risk.paired_brier_interval(a.test, a.ps, a.ps)
        self.assertEqual(equal['interval_95'], [0., 0.])
        self.assertEqual(a.calibration_validation(), a.calibration_validation())

    def test_stress_monotonic_with_paired_draws(self):
        a = self.a
        no_shift = risk.synthetic_stress(a.test)
        shift = risk.synthetic_stress(a.test, logodds_shift=.6)
        self.assertTrue(all(x['default'] <= y['default'] for x, y in zip(no_shift, shift)))
        report = a.stress_tests()['scenarios']
        self.assertGreaterEqual(report['concept_shift']['adjusted']['observed_rate'],
                                report['simulated_reference']['adjusted']['observed_rate'])
        self.assertEqual(report['concept_shift']['adjusted']['mean_pd'],
                         report['simulated_reference']['adjusted']['mean_pd'])
        self.assertEqual(report, a.stress_tests()['scenarios'])

    def test_model_selection_stress_only(self):
        report = self.a.run('Stress', lambda p: '["stress_tests"]' if 'tools' in p else '["E6"]')
        self.assertEqual(report['tool_trace'], ['stress_tests'])
        self.assertTrue(report['review_required'])
