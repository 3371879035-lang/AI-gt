"""Past-fold-only residual calibration diagnostic; never uses test labels."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'aic_furnace_solution'))
from core import metrics

samples = pd.read_csv('D:/AI+钢铁/初赛数据集/train/train_samples.csv')
past = []
records = []
segments = []
for month in ['2024-07','2024-08','2024-09','2024-10','2024-11']:
    a = np.load(ROOT / 'experiments' / f'original_rate_{month}.npz')
    y, p = a['true'], a['pred']
    s = samples.iloc[a['indices']].copy()
    assert np.array_equal(s.sample_id.to_numpy(), a['ids'])
    s['actual_time'], s['pred_time'] = y[:,1], p[:,1]
    s['residual'] = y[:,1] - p[:,1]
    s['month'] = month
    for port, g in s.groupby('spout_no'):
        segments.append(dict(month=month, port=int(port), n=len(g),
            time_mae=float(g.residual.abs().mean()), bias_actual_minus_pred=float(g.residual.mean()),
            median_residual=float(g.residual.median()), actual_std=float(g.actual_time.std()),
            prediction_std=float(g.pred_time.std())))
    if past:
        history = pd.concat(past)
        for mode in ['global','port']:
            adjustment = np.full(len(s), history.residual.median())
            if mode == 'port':
                adjustment = s.spout_no.map(history.groupby('spout_no').residual.median()).fillna(history.residual.median()).to_numpy()
            q = p.copy()
            q[:,1] = np.maximum(1, p[:,1] + adjustment)
            q[:,0] = p[:,0] / p[:,1] * q[:,1]
            records.append(dict(month=month, mode=mode, prior_months=len(past),
                baseline=metrics(y,p)['score'], **metrics(y,q)))
    past.append(s)
pd.DataFrame(segments).to_csv(ROOT / 'duration_segments.csv', index=False)
result = {'description':'Calibration uses only residuals of earlier completed validation months. Exploratory development, not blind evaluation.', 'results':records}
(ROOT/'duration_calibration.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(pd.DataFrame(records).to_string(index=False))
print(pd.DataFrame(segments).to_string(index=False))
