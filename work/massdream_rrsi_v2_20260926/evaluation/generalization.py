"""Actual training/validation error diagnostic, separate from candidate search.

Exactly two previously frozen recipes are refitted; no confirmation scoring,
hyperparameter selection, new champion training, or changed training budget.
"""
from pathlib import Path
import argparse
import json
import sys
import time
import hashlib
import numpy as np
import joblib
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import run
from learners import fit_predict


def diagnose(out):
    out = Path(out)
    protocol = run.read(out / 'PROTOCOL.json')
    fold = next(t for t in protocol['fold_tasks'] if t['fold'] == 'dev0')
    saved = run.checked_baseline(fold)
    tr, va = saved['train'], saved['valid']
    if set(tr) & set(va):
        raise ValueError('Fold overlap')
    # Select only development rows immediately after the ordinary keyed loader.
    # No confirmation predictions, metrics, or labels enter this diagnostic.
    development = run.read_train(run.CHAMPION / 'data').iloc[np.concatenate([tr, va])]
    train, valid = development.iloc[:len(tr)], development.iloc[len(tr):]
    tx, vx = train[run.ALL_FEATURES].to_numpy(float), valid[run.ALL_FEATURES].to_numpy(float)
    ty, vy = train[run.TARGETS].to_numpy(float), valid[run.TARGETS].to_numpy(float)
    baseline = joblib.load(Path(fold['path']).with_suffix('.joblib'))
    with threadpool_limits(limits=1):
        base_training = baseline.predict(train.drop(columns=run.TARGETS))
    report = dict(purpose='training-versus-development-validation generalization diagnostic',
                  selection='two frozen attention recipes requested before inspecting this diagnostic',
                  diagnostic_source_sha256=run.sha(__file__), learner_source_sha256=run.sha(HERE / 'learners.py'),
                  data_hashes=run.data_hashes(), seed=260926, fold='dev0',
                  train_rows=len(tr), valid_rows=len(va), additional_learner_fits=0,
                  additional_champion_fits=0, confirmation_evaluated=False,
                  baseline=dict(train=run.metrics(ty, base_training), valid=run.metrics(vy, saved['pred']),
                                model_sha256=run.sha(Path(fold['path']).with_suffix('.joblib'))),
                  train_indices_sha256=hashlib.sha256(tr.astype('<i8').tobytes()).hexdigest(),
                  valid_indices_sha256=hashlib.sha256(va.astype('<i8').tobytes()).hexdigest(),
                  records=[], limits=['Single development fold, same seed, no claim of statistical significance.',
                    'A deeper recipe changes epochs, depth and weight decay jointly, so this is not a one-factor causal ablation.',
                    'Training fit is in-sample and cannot be interpreted as generalization.',
                    'This diagnostic cannot determine the Bayes error ceiling or rule out larger/better neural architectures.'])
    path = HERE / 'GENERALIZATION.json'
    for round_name, island in [('round_00', 'fresh_origin'), ('round_02', 'revival')]:
        job = next(j for j in run.read(out / round_name / 'JOBS.json') if j['island'] == island)
        if job['recipe']['family'] != 'feature_attention' or job['seed'] != 260926:
            raise ValueError('Frozen diagnostic recipe changed')
        started = time.perf_counter()
        pred, meta = fit_predict(job['recipe'], tx, ty, np.concatenate([tx, vx]),
                                 seed=260926, feature_names=run.ALL_FEATURES)
        train_pred, valid_pred = pred[:len(tr)], pred[len(tr):]
        stored = out / 'jobs' / job['id'] / 'dev0.npz'
        comparison = dict(available=stored.exists())
        if stored.exists():
            old = np.load(stored)
            np.testing.assert_array_equal(old['valid'], va)
            difference = np.abs(old['raw'] - valid_pred)
            comparison.update(max_absolute_difference=float(difference.max()),
                              max_relative_difference=float((difference / old['raw']).max()),
                              atol=1e-6, rtol=1e-6,
                              allclose=bool(np.allclose(old['raw'], valid_pred, atol=1e-6, rtol=1e-6)),
                              prediction_sha256=run.sha(stored))
            if not comparison['allclose']:
                raise ValueError(f'Refit mismatch for {job["id"]}: {comparison}')
        record = dict(node_id=job['id'], recipe=job['recipe'], learner=meta,
                      train=run.metrics(ty, train_pred), valid_raw=run.metrics(vy, valid_pred),
                      valid_mapped=run.metrics(vy, run.map_prediction(saved['pred'], valid_pred, job['recipe'])),
                      original_prediction_comparison=comparison,
                      elapsed_seconds=time.perf_counter()-started,
                      note='X_eval concatenates train then valid; no extra labels are passed to learner. Refits from scratch.')
        record['train_minus_valid_score'] = record['train']['score'] - record['valid_raw']['score']
        report['records'].append(record)
        report['additional_learner_fits'] += 1
        run.write(path, report)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    first, second = report['records']
    report['observed_deeper_minus_root'] = {
        'training_score': second['train']['score'] - first['train']['score'],
        'validation_raw_score': second['valid_raw']['score'] - first['valid_raw']['score'],
        'gap_score': second['train_minus_valid_score'] - first['train_minus_valid_score']}
    run.write(path, report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'runs' / 'cpu_v2_01')
    args = parser.parse_args()
    diagnose(args.out)
