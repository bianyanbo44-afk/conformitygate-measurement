"""Measured inputs drawn in the Figure 1 mechanism schematic (no new analysis).

Writes ../source_data/fold_groups.csv: UK evaluable blocks per site-device group and outer fold (zero budget,
one row per block), and ../source_data/thumbnails.json: one 30-day block per domain with its seven
pre-assessment audit days, raw CF1 daily means and reference daily means, for the input thumbnails.
Run with the analysis environment: revision_20261029/.venv/Scripts/python.exe prepare_data.py
"""
from pathlib import Path
import json

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / 'revision_20261029'
OUT = HERE.parent / 'source_data'
OUT.mkdir(exist_ok=True)

scores = pd.read_csv(OLD / 'results/main_uk_scores.csv.gz', low_memory=False)
blocks = scores[(scores.reference_budget_days == 0) & (scores.method == 'full') & (scores.model == 'epa_correction')]
blocks = blocks.drop_duplicates('block_id')
assert len(blocks) == 200
folds = blocks.groupby(['outer_fold', 'site', 'device']).size().reset_index(name='blocks')
assert folds.blocks.sum() == 200 and len(folds) == 11 and folds.outer_fold.nunique() == 5
folds.to_csv(OUT / 'fold_groups.csv', index=False)

windows = pd.read_csv(OLD / 'data/windows.csv')
daily = pd.read_csv(OLD / 'data/daily.csv.gz', low_memory=False)
daily['date'] = pd.to_datetime(daily['date'])
picked = {}
for dataset, label in [('QUANT', 'UK'), ('CampmierIndia', 'India'), ('EPA_US_24h', 'U.S.')]:
    best = None
    candidates = windows[(windows.dataset == dataset) & windows.evaluable & windows.eligible_b7]
    for row in candidates.itertuples():
        start, end = pd.Timestamp(row.evaluation_start), pd.Timestamp(row.evaluation_end)
        audit = [pd.Timestamp(d) for d in str(row.audit_dates_b7).split(';')]
        d = daily[(daily.dataset == dataset) & (daily.site == row.site) & (daily.device == row.device)]
        block = d[(d.date >= start) & (d.date <= end)].dropna(subset=['cf1', 'reference_pm25'])
        pre = d[d.date.isin(audit)].dropna(subset=['cf1', 'reference_pm25'])
        if len(block) < 28 or len(pre) < 7 or pre.cf1.max() > 1.2 * block.cf1.max():
            continue
        # Moderate day-to-day variation reads best at thumbnail size: one spike would flatten the rest.
        spread = block.reference_pm25.std() / max(block.reference_pm25.mean(), 1e-9)
        if best is None or abs(spread - 0.5) < abs(best[0] - 0.5):
            best = (spread, row.block_id, start, audit, pre, block)
    spread, block_id, start, audit, pre, block = best
    def series(frame):
        return [dict(day=int((t - start).days), cf1=round(float(c), 3), reference=round(float(r), 3))
                for t, c, r in zip(frame.date, frame.cf1, frame.reference_pm25)]
    picked[label] = dict(block_id=block_id, dataset=dataset, audit=series(pre), assessment=series(block),
                         reference_cv=round(float(spread), 3))
(OUT / 'thumbnails.json').write_text(json.dumps(picked, indent=1), encoding='utf-8')
print(folds.to_string(index=False))
print({k: (v['block_id'], len(v['audit']), len(v['assessment']), v['reference_cv']) for k, v in picked.items()})
