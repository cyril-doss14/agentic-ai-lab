"""Fictional labelled edge cases for the real career planner and CLI."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agents import career


def fact(value, source, verified=True):
    return {'value': value, 'source': source, 'verified': verified}


class CareerEvidenceV2(unittest.TestCase):
    def test_agreeing_attestations_cite_both(self):
        data = career.demo()
        data['facts']['degree'] = [fact('MSc', 'synthetic/transcript'),
                                   fact('MSc', 'synthetic/attested-record'),
                                   fact('BSc', 'synthetic/unverified', False)]
        row = career.plan(data)['application_plans'][0]
        self.assertEqual(row['answers']['degree']['sources'],
                         ['synthetic/attested-record', 'synthetic/transcript'])
        self.assertEqual(row['evidence_audit']['degree']['ignored'], 1)
        self.assertEqual(row['status'], 'ready_for_review')

    def test_conflicting_attestations_abstain(self):
        data = career.demo()
        data['facts']['degree'] = [fact('MSc', 'synthetic/document-a'),
                                  fact('BSc', 'synthetic/document-b')]
        report = career.plan(data)
        row = report['application_plans'][0]
        self.assertEqual(row['status'], 'needs_information')
        self.assertIsNone(row['answers']['degree']['answer'])
        self.assertEqual(row['evidence_audit']['degree']['status'], 'conflict')
        self.assertEqual(row['eligibility'][0]['status'], 'unknown')
        self.assertEqual({q['reason'] for q in report['questions_for_user']}, {'conflict'})
        with self.assertRaises(ValueError):
            career.approve(report, report['review_hash'])

    def test_sponsorship_conflict_abstains(self):
        data = career.demo()
        data['jobs'][0]['sponsorship'] = [fact('offered', 'synthetic/advert'),
                                           fact('unavailable', 'synthetic/employer-faq')]
        report = career.plan(data)
        self.assertEqual(report['application_plans'][0]['sponsorship']['employer'], 'unknown')
        self.assertEqual(report['questions_for_user'][0]['reason'], 'conflict')

    def test_typed_operators_and_optional_requirement(self):
        data = career.demo()
        data['facts'].update(years=fact(2, 'synthetic/experience'),
                             skills=fact(['SQL','Python'], 'synthetic/project'),
                             preferred=fact(False, 'synthetic/record'))
        data['jobs'][0]['requirements'] += [
            {'fact':'years','minimum':2,'source':'synthetic/advert','verified':True},
            {'fact':'skills','contains_all':['SQL','Python'],'source':'synthetic/advert','verified':True},
            {'fact':'degree','one_of':['MSc','PhD'],'source':'synthetic/advert','verified':True},
            {'fact':'preferred','equals':True,'essential':False,'source':'synthetic/advert','verified':True}]
        row = career.plan(data)['application_plans'][0]
        self.assertEqual([r['status'] for r in row['eligibility']], ['met','met','met','met','not_met'])
        self.assertEqual(row['status'],'ready_for_review')
        data['facts']['years']['value'] = True
        self.assertEqual(career.plan(data)['application_plans'][0]['status'], 'needs_information')

    def test_duplicate_id_disambiguates_same_title(self):
        data = career.demo()
        second = copy.deepcopy(data['jobs'][0])
        second['requisition_id'] = 'EX-002'
        data['jobs'].append(second)
        self.assertEqual([r['status'] for r in career.plan(data)['application_plans']],
                         ['ready_for_review', 'ready_for_review'])
        del second['requisition_id']
        second['location'] = ''
        rows = career.plan(data)['application_plans']
        self.assertEqual(rows[1]['duplicate_reason'], 'potential_duplicate_missing_location')

    def test_history_alias(self):
        data = career.demo()
        earlier = copy.deepcopy(data['jobs'][0])
        del earlier['requisition_id']
        earlier['company'] = 'example LABS'
        data['history'] = [earlier]
        row = career.plan(data)['application_plans'][0]
        self.assertEqual(row['duplicate_reason'], 'title_location_alias')

    def test_cli_conflict_and_approval_rejection(self):
        root = Path(__file__).resolve().parents[1]
        data = career.demo()
        data['facts']['degree'] = [fact('MSc','synthetic/a'), fact('BSc','synthetic/b')]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'input.json'
            path.write_text(json.dumps(data))
            cmd = [sys.executable, str(root/'cli.py'), 'career', '--input', str(path)]
            report = json.loads(subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True).stdout)
            self.assertEqual(report['application_plans'][0]['status'], 'needs_information')
            path.write_text(json.dumps(report))
            blocked = subprocess.run(cmd+['--approve', report['review_hash']],cwd=root,capture_output=True,text=True)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn('Resolve uncertainties', blocked.stderr)


if __name__ == '__main__':
    unittest.main()
