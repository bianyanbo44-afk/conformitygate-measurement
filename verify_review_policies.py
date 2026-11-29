"""Verify zero-prior-audit policy reports from the saved scientific scores."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from materialize_artifacts import materialize

root=Path(__file__).resolve().parent
materialize()
sys.path.insert(0,str(root/'revision_20261029/src'))
from revision_statistics import metric_arrays

def verify():
    saved=root/'revision_20261029/results'
    selected=pd.read_csv(saved/'selected_products.csv.gz',low_memory=False)
    scores=pd.concat([pd.read_csv(saved/'main_uk_scores.csv.gz',low_memory=False),
                      pd.read_csv(saved/'main_external_scores.csv.gz',low_memory=False)],ignore_index=True)
    rows=[]
    for ds in ['QUANT','CampmierIndia','EPA_US_24h']:
        full=selected[selected.dataset.eq(ds)&selected.method.eq('full')&selected.reference_budget_days.eq(0)]
        epa=scores[scores.dataset.eq(ds)&scores.method.eq('full')&scores.model.eq('epa_correction')&scores.reference_budget_days.eq(0)]
        assert full.block_id.nunique()==len(full)==len(epa)==epa.block_id.nunique()
        assert set(full.block_id)==set(epa.block_id)
        for q in [.05,.1,.2]:
            n=int(np.ceil(q*len(full)))
            for policy,frame,s in [('score_nomination_then_order',full,full.score),('fixed_epa_then_score',epa,epa.score),('fixed_epa_unranked',epa,np.zeros(len(epa)))]:
                precision=metric_arrays(frame.conforms,s,q=q)[1]
                rows.append({'dataset':ds,'policy':policy,'prior_audit_days':0,'review_fraction':q,'eligible_blocks':len(frame),
                    'review_blocks':n,'expected_conforming_in_review':precision*n,'precision':precision,
                    'conforming_all_blocks':int(frame.conforms.sum()),'all_block_yield':frame.conforms.mean(),
                    'count_type':'Expected count under random/tie-averaged ordering' if policy=='fixed_epa_unranked' else 'Observed count'})
    result=pd.DataFrame(rows)
    target=root/'revision_20261129_R2/results';target.mkdir(parents=True,exist_ok=True)
    expected=pd.read_csv(target/'operational_policy_checks.csv')
    pd.testing.assert_frame_equal(result,expected,check_dtype=False,rtol=1e-12,atol=1e-12)
    intervals=pd.read_csv(saved/'paired_review_contrasts.csv')
    intervals=intervals[intervals.dataset.eq('EPA_US_24h')&intervals.budget.eq(0)&intervals.comparator.eq('fixed_epa')&intervals.q.isin([.05,.1,.2])].reset_index(drop=True)
    pd.testing.assert_frame_equal(intervals,pd.read_csv(target/'reported_paired_review_intervals.csv'),check_dtype=False)
    print('All policy counts, precision values, yields, and reported paired intervals verified.')

if __name__=='__main__':verify()
