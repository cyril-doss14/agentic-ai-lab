"""Fictional cases: audit coverage bounds and outcome cohorts, including real CLI."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from agents import career
from agents.career_insights import funnel


def synthetic():
    data=career.demo()
    data['cv_version']='synthetic-v1'
    data['cv_evidence']={'degree':[{'id':'CV-1','cv_version':'synthetic-v1','value':'MSc','verified':True,
                                   'source':'synthetic/cv#education','section':'Education','excerpt':'MSc, Fictional University'}]}
    return data

def event(i,status='rejected',day='2026-01-01',**extra):
    return {'application_id':f'A{i}','company':'Fictional Corp','title':'Analyst','requisition_id':f'EX-{i}',
            'role_family':'Data','cv_version':'synthetic-v1','channel':'Employer','source':f'synthetic/receipt/{i}',
            'verified':True,'status':status,'status_date':day,**extra}


class CareerV3(unittest.TestCase):
    def test_verified_match_and_source(self):
        r=career.plan(synthetic())
        a=r['application_plans'][0]['cv_match']
        self.assertEqual(a['coverage_lower_percent'],100)
        self.assertEqual(a['rows'][0]['cv_evidence'][0]['id'],'CV-1')
        self.assertFalse(career.approve(r,r['review_hash'])['submitted'])

    def test_wrong_cv_version_is_unknown_and_can_never_approve(self):
        d=synthetic();d['cv_version']='synthetic-v2'
        r=career.plan(d);a=r['application_plans'][0]['cv_match']
        self.assertEqual((a['coverage_lower_percent'],a['coverage_upper_percent']),(0,100))
        self.assertEqual(a['rows'][0]['reason'],'cv_missing_or_unverified')
        with self.assertRaises(ValueError):career.approve(r,r['review_hash'])

    def test_conflict_between_cv_and_candidate(self):
        d=synthetic();d['cv_evidence']['degree'][0]['value']='PhD'
        a=career.plan(d)['application_plans'][0]['cv_match']
        self.assertEqual(a['rows'][0]['reason'],'cv_candidate_conflict')
        self.assertEqual(a['state'],'needs_information')

    def test_essential_failure_cannot_be_outweighed(self):
        d=synthetic();d['facts']['degree']['value']='BSc';d['cv_evidence']['degree'][0]['value']='BSc'
        d['cv_policy']={'essential_weight':1,'optional_weight':99,'require_essential_cv_evidence':False}
        d['jobs'][0]['requirements'].append({'fact':'project','equals':d['facts']['project']['value'],'verified':True,'source':'synthetic/posting','essential':False})
        d['cv_evidence']['project']=[{**d['cv_evidence']['degree'][0],'id':'CV-2','value':d['facts']['project']['value']}]
        row=career.plan(d)['application_plans'][0]
        self.assertEqual(row['cv_match']['coverage_lower_percent'],99)
        self.assertEqual(row['status'],'blocked')

    def test_false_weight_and_duplicate_id_rejected(self):
        d=synthetic();d['cv_policy']={'essential_weight':True}
        with self.assertRaises(ValueError):career.plan(d)
        d=synthetic();d['cv_evidence']['degree']*=2
        with self.assertRaises(ValueError):career.plan(d)

    def test_outcomes_latest_status_and_small_sample(self):
        events=[event(i,'offer' if i<2 else 'rejected') for i in range(5)]
        events += [event(0,'submitted','2025-12-20'),copy.deepcopy(events[0]),event(5,'interview')]
        a=funnel(events,same_job=career.same_job)
        self.assertEqual(a['overall']['n'],6)
        self.assertEqual(a['overall']['offer_fraction_among_offer_or_rejection'],.4)
        self.assertEqual(a['deduplicated_event_count'],1)
        small=funnel(events[:4])
        self.assertIsNone(small['overall']['offer_fraction_among_offer_or_rejection'])

    def test_conflicts_invalid_source_and_duplicate_requisition(self):
        events=[event(1),event(1,'offer'),event(2),event(3,requisition_id='EX-2'),event(4,verified=False)]
        a=funnel(events,same_job=career.same_job)
        self.assertEqual(a['overall']['n'],0)
        self.assertEqual(a['invalid_event_count'],1)
        self.assertEqual(a['excluded_conflicting_application_ids'],['A1','A2','A3'])

    def test_terminal_reversal_and_missing_id_alias(self):
        events=[event(1),event(1,'interview','2026-01-02'),event(2,requisition_id=None),event(3,requisition_id=None)]
        a=funnel(events,same_job=career.same_job)
        self.assertEqual(a['overall']['n'],0)
        self.assertEqual(a['excluded_conflicting_application_ids'],['A1','A2','A3'])

    def test_history_dedup_from_explicit_event(self):
        d=synthetic();d['application_events']=[event(1,company='Example Labs',title='Junior Analyst',requisition_id='EX-001')]
        self.assertEqual(career.plan(d)['application_plans'][0]['status'],'duplicate_or_previous')

    def test_batch_limit_and_consolidated_questions(self):
        d=synthetic()
        del d['facts']['future_sponsorship_required']
        d['jobs'].append({**d['jobs'][0], 'requisition_id':'EX-002'})
        r=career.plan(d)
        groups=r['batch_readiness']['consolidated_questions']
        sponsorship=next(g for g in groups if g['group']=='future_sponsorship')
        self.assertEqual(len(sponsorship['role_questions']),2)
        self.assertFalse(r['batch_readiness']['approval_available'])
        d['jobs']*=3
        with self.assertRaises(ValueError):career.plan(d)

    def test_receipt_is_separate_attestation(self):
        rows=[event(1,'submitted',receipt={'verified':True,'reference':'R-FICTION','source':'synthetic/receipt'}),
              event(1,'assessment','2026-01-02'),event(2,'submitted')]
        a=funnel(rows,same_job=career.same_job)
        self.assertEqual(a['included_applications'][0]['receipt_state'],'attested')
        self.assertEqual(a['included_applications'][1]['receipt_state'],'not_evidenced')
        self.assertFalse(career.approve(career.plan(synthetic()),career.plan(synthetic())['review_hash'])['submitted'])

    def test_cli_and_hash_includes_cv_audit(self):
        d=synthetic();d['application_events']=[event(i,'offer' if i==0 else 'rejected') for i in range(5)]
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'input.json';p.write_text(json.dumps(d))
            cmd=[sys.executable,str(root/'cli.py'),'career','--input',str(p)]
            r=json.loads(subprocess.run(cmd,cwd=root,check=True,capture_output=True,text=True).stdout)
            self.assertEqual(r['outcome_analytics']['overall']['n'],5)
            r['application_plans'][0]['cv_match']['coverage_lower_percent']=0
            p.write_text(json.dumps(r))
            result=subprocess.run(cmd+['--approve',r['review_hash']],cwd=root,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Review hash',result.stderr)

if __name__=='__main__':unittest.main()
