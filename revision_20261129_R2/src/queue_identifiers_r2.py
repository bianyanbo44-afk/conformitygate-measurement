"""Distinct U.S. identifiers inside the R2 deployment-review queues (Section 3.5).

Uses the same queue definition as build_r2_figures_and_evidence.evidence():
one ConformityGate-nominated product per block at zero prior-audit budget,
ordered by score, review size ceil(q * blocks).
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'revision_20261029'
REV = ROOT / 'revision_20261129_R2'


def run():
    sel = pd.read_csv(OLD / 'results/selected_products.csv.gz', low_memory=False)
    full = sel[sel.dataset.eq('EPA_US_24h') & sel.method.eq('full') & sel.reference_budget_days.eq(0)]
    full = full.sort_values('score', ascending=False, kind='mergesort').reset_index(drop=True)
    assert len(full) == full.block_id.nunique() == 231
    assert full.device.nunique() == 40
    rows = []
    for q in [.05, .1, .2]:
        n = int(np.ceil(q * len(full)))
        boundary = full.score.iloc[n - 1]
        # No tie may straddle the queue boundary, so membership is unique.
        assert (full.score.iloc[:n] == boundary).sum() == (full.score == boundary).sum()
        top = full.iloc[:n]
        rows.append({'dataset': 'EPA_US_24h', 'policy': 'score_nomination_then_order', 'prior_audit_days': 0,
                     'review_fraction': q, 'review_blocks': n, 'conforming_in_review': int(top.conforms.sum()),
                     'distinct_identifiers_in_review': int(top.device.nunique()),
                     'identifiers_in_pool': int(full.device.nunique())})
    out = pd.DataFrame(rows)
    assert out.review_blocks.tolist() == [12, 24, 47]
    assert out.conforming_in_review.tolist() == [10, 20, 32]
    assert out.distinct_identifiers_in_review.tolist() == [6, 15, 24]
    out.to_csv(REV / 'results/review_queue_identifiers.csv', index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    run()
