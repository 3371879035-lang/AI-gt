"""Round10: fixed fold-local log/relative calibration of frozen T2 base6.
No training, no ZIP, no official score comparison. Every calibrator is fit
on the other two local development folds and evaluated on the held-out fold.
"""
from pathlib import Path
import json, math
import numpy as np

SRC = Path(r'D:\AI+钢铁\work\repro\overnight.py')
ROOT = Path(r'D:\AI+钢铁\research\overnight_20260929')
text = SRC.read_text(encoding='utf-8')
head = text.split('def digest')[0]
ns = {'__name__': 'round10_log_relative_calibration'}
exec(compile(head, str(SRC), 'exec'), ns)

folds = ('dev0', 'dev1', 'dev2')
parent = list(ns['PARENT'])
out = ROOT / 'round10_log_relative_calibration.json'
log_path = ROOT / 'round10_stdout.log'

def say(msg):
    print(msg, flush=True)
    with log_path.open('a', encoding='utf-8') as f:
        f.write(msg + '\n')

def parent_pred(fold):
    return np.asarray(ns['pred_of'](parent, fold), dtype=float)

def target(fold):
    return np.asarray(ns['Y'][ns['FOLDS'][fold][1]][:, 1], dtype=float)

def fit_calibrator(kind, p, y):
    eps = 1e-8
    if np.any(~np.isfinite(p)) or np.any(p <= 0):
        raise ValueError('parent predictions must be finite and positive')
    if np.any(~np.isfinite(y)) or np.any(y <= 0):
        raise ValueError('targets must be finite and positive')
    if kind == 'log_power_ols':
        A = np.column_stack([np.ones_like(p), np.log(np.maximum(p, eps))])
        coef, *_ = np.linalg.lstsq(A, np.log(np.maximum(y, eps)), rcond=None)
        return {'a': float(coef[0]), 'b': float(coef[1])}
    if kind == 'log_ratio_geomean':
        return {'log_scale': float(np.mean(np.log(np.maximum(y, eps)) - np.log(np.maximum(p, eps))))}
    if kind == 'relative_ratio_mean':
        return {'scale': float(np.mean(y / p))}
    if kind == 'relative_ratio_median':
        return {'scale': float(np.median(y / p))}
    if kind == 'linear_ols':
        A = np.column_stack([np.ones_like(p), p])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return {'a': float(coef[0]), 'b': float(coef[1])}
    if kind == 'raw_base6':
        return {}
    raise KeyError(kind)

def apply_calibrator(kind, p, pars):
    eps = 1e-8
    p = np.asarray(p, dtype=float)
    if kind == 'raw_base6':
        out = p.copy()
    elif kind == 'log_power_ols':
        out = np.exp(pars['a'] + pars['b'] * np.log(np.maximum(p, eps)))
    elif kind == 'log_ratio_geomean':
        out = p * math.exp(pars['log_scale'])
    elif kind in ('relative_ratio_mean', 'relative_ratio_median'):
        out = p * pars['scale']
    elif kind == 'linear_ols':
        out = pars['a'] + pars['b'] * p
    else:
        raise KeyError(kind)
    if np.any(~np.isfinite(out)) or np.any(out <= 0):
        raise ValueError('%s produced non-finite/non-positive predictions' % kind)
    return out

calibrators = ['raw_base6', 'log_power_ols', 'log_ratio_geomean',
               'relative_ratio_mean', 'relative_ratio_median', 'linear_ols']
rows = []
for hold in folds:
    train = [f for f in folds if f != hold]
    p_train = np.concatenate([parent_pred(f) for f in train])
    y_train = np.concatenate([target(f) for f in train])
    p_hold = parent_pred(hold)
    y_hold = target(hold)
    base_mae = float(np.mean(np.abs(y_hold - p_hold)))
    base_wmape = float(np.sum(np.abs(y_hold - p_hold)) / np.sum(np.abs(y_hold)))
    for kind in calibrators:
        pars = fit_calibrator(kind, p_train, y_train)
        cal = apply_calibrator(kind, p_hold, pars)
        mae = float(np.mean(np.abs(y_hold - cal)))
        wmape = float(np.sum(np.abs(y_hold - cal)) / np.sum(np.abs(y_hold)))
        rows.append({
            'holdout': hold,
            'train_folds': train,
            'calibrator': kind,
            'fit_parameters': pars,
            'base6_mae': base_mae,
            'calibrated_mae': mae,
            'mae_delta_vs_base6': mae - base_mae,
            'base6_wmape': base_wmape,
            'calibrated_wmape': wmape,
            'wmape_delta_vs_base6': wmape - base_wmape,
            'score_delta_vs_base6': float(50.0 * (base_wmape - wmape)),
            'prediction_min': float(np.min(cal)),
            'prediction_max': float(np.max(cal)),
            'fit_sample_count': int(len(y_train)),
            'holdout_sample_count': int(len(y_hold)),
        })
summary = {}
for kind in calibrators:
    rr = [r for r in rows if r['calibrator'] == kind]
    ds = [r['mae_delta_vs_base6'] for r in rr]
    ws = [r['wmape_delta_vs_base6'] for r in rr]
    ss = [r['score_delta_vs_base6'] for r in rr]
    summary[kind] = {
        'all_fold_positive_score_delta': bool(all(x > 0 for x in ss)),
        'fold_score_deltas': ss,
        'fold_mae_deltas': ds,
        'fold_wmape_deltas': ws,
        'mean_score_delta': float(np.mean(ss)),
        'pooled_wmape_delta': float(np.sum([r['wmape_delta_vs_base6'] * r['holdout_sample_count'] for r in rr]) / np.sum([r['holdout_sample_count'] for r in rr])),
        'max_abs_fit_parameter': float(max(abs(v) for r in rr for v in r['fit_parameters'].values()) if rr and any(r['fit_parameters'] for r in rr) else 0.0),
    }
result = {
    'proposal': str(ROOT / 'ROUND10_PROPOSAL.json'),
    'comparison_boundary': 'LOCAL ONLY: exact fold-local delta versus frozen T2 base6; not official score.',
    'parent_members': [list(x) for x in parent],
    'rows': rows,
    'summary': summary,
}
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
say('ROUND10 start parent=T2_base6 folds=%s calibrators=%s' % (folds, calibrators))
for kind in calibrators:
    s = summary[kind]
    say('ROUND10 %s score_delta=%s all_fold_positive=%s mean=%+.9f' % (kind, ['%+.9f' % x for x in s['fold_score_deltas']], s['all_fold_positive_score_delta'], s['mean_score_delta']))
say('ROUND10 done; no candidate ZIP created; all deltas are local base6 comparisons')

