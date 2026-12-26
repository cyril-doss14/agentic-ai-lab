"""Synthetic dual-lane qualification and review regression tests."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from agents import career


def f(value):
    return {'value':value,'verified':True,'source':'synthetic/attestation'}


def fixture():
    d=career.demo()
    d['route_policy']={'mode':'dual_lane','as_of':'2030-01-01','minimum_fit_percent':70}
    d['facts']['current_work_authorised']=f(True)
    d['facts']['work_permission_expires']=f('2031-06-01')
    d['jobs'][0]['work_authorisation_policy']={
        'accepts_time_limited_rights':f(True),'requires_indefinite_rights':f(False),
        'excludes_future_sponsorship_need':f(False),'contract_type':f('permanent')}
    return d


class DualRouteTests(unittest.TestCase):
    def test_sponsor_first_and_rank_no_future_guarantee(self):
        r=career.plan(fixture())
        row=r['application_plans'][0]
        self.assertEqual(row['status'],'ready_for_review')
        self.assertEqual(row['route_assessment']['route'],'sponsorship_first')
        self.assertFalse(row['route_assessment']['future_sponsorship_guaranteed'])
        self.assertEqual(r['ranked_routes']['lanes']['sponsorship_first'][0]['rank'],1)
        self.assertFalse(career.approve(r,r['review_hash'])['submitted'])

    def test_unavailable_and_unknown_experience_but_never_sponsor(self):
        d=fixture();d['jobs'][0]['sponsorship']=f('unavailable')
        other=deepcopy(d['jobs'][0]);other['requisition_id']='EX-002';other.pop('sponsorship')
        d['jobs'].append(other)
        r=career.plan(d)
        self.assertEqual([x['route_assessment']['route'] for x in r['application_plans']],['experience','experience'])
        self.assertEqual([x['future_sponsorship_state'] for x in r['ranked_routes']['lanes']['experience']],['unavailable','unknown'])
        self.assertFalse(r['ranked_routes']['lanes']['sponsorship_first'])

    def test_explicit_indefinite_and_excludes_future_need_block_both(self):
        for term in ('requires_indefinite_rights','excludes_future_sponsorship_need'):
            for employer in ('offered','unavailable'):
                with self.subTest(term=term,employer=employer):
                    d=fixture();d['jobs'][0]['sponsorship']=f(employer);d['jobs'][0]['work_authorisation_policy'][term]=f(True)
                    r=career.plan(d)
                    self.assertEqual(r['application_plans'][0]['status'],'blocked')
                    self.assertEqual(r['ranked_routes']['qualified_count'],0)

    def test_unknown_current_eligibility_excluded(self):
        for missing in ('current_work_authorised','work_permission_expires'):
            d=fixture();del d['facts'][missing]
            r=career.plan(d)
            self.assertEqual(r['application_plans'][0]['status'],'needs_information')
            self.assertFalse(r['ranked_routes']['qualified_count'])
            with self.assertRaises(ValueError):career.approve(r,r['review_hash'])
        d=fixture();del d['jobs'][0]['work_authorisation_policy']['accepts_time_limited_rights']
        self.assertFalse(career.plan(d)['ranked_routes']['qualified_count'])

    def test_fixed_programme_beyond_expiry_needs_attested_sponsor_coverage(self):
        d=fixture();terms=d['jobs'][0]['work_authorisation_policy'];terms.update(contract_type=f('fixed'),required_until=f('2032-01-01'))
        self.assertEqual(career.plan(d)['application_plans'][0]['status'],'needs_information')
        terms['sponsorship_covers_required_period']=f(True)
        self.assertEqual(career.plan(d)['ranked_routes']['qualified_count'],1)
        d['jobs'][0]['sponsorship']=f('unavailable')
        self.assertEqual(career.plan(d)['application_plans'][0]['status'],'blocked')

    def test_expired_permission_and_unknown_fixed_end(self):
        d=fixture();d['facts']['work_permission_expires']=f('2029-01-01')
        self.assertEqual(career.plan(d)['application_plans'][0]['status'],'blocked')
        d=fixture();d['jobs'][0]['work_authorisation_policy']['contract_type']=f('fixed')
        self.assertEqual(career.plan(d)['application_plans'][0]['status'],'needs_information')

    def test_dedupe_across_lanes_and_preserve_legacy(self):
        d=fixture();other=deepcopy(d['jobs'][0]);other['sponsorship']=f('unavailable');d['jobs'].append(other)
        r=career.plan(d)
        self.assertEqual(r['application_plans'][1]['status'],'duplicate_or_previous')
        self.assertEqual(r['ranked_routes']['qualified_count'],1)
        old=career.demo();old['jobs'][0]['sponsorship']=f('unavailable')
        self.assertEqual(career.plan(old)['application_plans'][0]['status'],'blocked')
        self.assertNotIn('ranked_routes',career.plan(old))

    def test_form_unknowns_are_consolidated_without_falsely_passing_review(self):
        d=fixture();d['jobs'][0]['questions'].append({'id':'custom','type':'fact','fact':'missing'})
        r=career.plan(d)
        self.assertEqual(r['ranked_routes']['qualified_count'],1)
        self.assertEqual(r['application_plans'][0]['status'],'needs_information')
        self.assertFalse(r['batch_readiness']['approval_available'])

    def test_weak_fit_and_unmet_essential_never_ranked(self):
        d=fixture();d['jobs'][0]['requirements'].append({'fact':'project','equals':'different','verified':True,'source':'synthetic/advert','essential':False})
        self.assertFalse(career.plan(d)['ranked_routes']['qualified_count'])
        d['route_policy']['minimum_fit_percent']=0;d['jobs'][0]['requirements'][1]['essential']=True
        self.assertFalse(career.plan(d)['ranked_routes']['qualified_count'])

    def test_cli_and_integrity(self):
        d=fixture()
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'data.json';p.write_text(json.dumps(d))
            cmd=[sys.executable,str(root/'cli.py'),'career','--input',str(p)]
            r=json.loads(subprocess.check_output(cmd,cwd=root,text=True))
            r['ranked_routes']['lanes']['sponsorship_first'][0]['future_sponsorship_state']='unknown'
            p.write_text(json.dumps(r))
            result=subprocess.run(cmd+['--approve',r['review_hash']],cwd=root,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)

if __name__=='__main__':unittest.main()
