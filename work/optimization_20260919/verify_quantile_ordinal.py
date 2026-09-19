"""Independent checks for all saved quantile/ordinal fold predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_experiments import prepare

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'quantile_ordinal_consistent'


def score(y, prediction):
    return float(max(0, 100 * (1 - np.mean(np.abs(y - prediction).sum(0) / y.sum(0)))))


def run():
    arrays, _ = prepare()
    y, timestamps, ends = arrays['y'], arrays['t'][:len(arrays['y'])], arrays['end']
    files = sorted(OUT.glob('*_2024-*.json'))
    assert len(files) == 15, len(files)
    rows = []
    for path in files:
        record = json.loads(path.read_text())
        saved = np.load(path.with_suffix('.npz'))
        month, bins = record['month'], record['bins']
        fold_start = np.datetime64(month + '-01', 's').astype(np.int64)
        train = (timestamps < fold_start) & (ends <= fold_start)
        expected_cuts = np.quantile(y[train, 1], np.arange(1, bins) / bins)
        np.testing.assert_allclose(saved['cuts'], expected_cuts, rtol=0, atol=0)
        train_labels = np.digitize(y[train, 1], expected_cuts, right=False)
        expected_reps = np.array([np.median(y[train, 1][train_labels == k]) for k in range(bins)])
        np.testing.assert_allclose(saved['representatives'], expected_reps, rtol=0, atol=0)
        baseline = np.load(ROOT / 'experiments' / f'original_rate_{month}.npz')
        assert np.array_equal(saved['indices'], baseline['indices'])
        assert np.array_equal(saved['true'], baseline['true'])
        probabilities = saved['probabilities']
        assert probabilities.shape == (len(saved['true']), bins)
        assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
        np.testing.assert_allclose(probabilities.sum(1), 1, rtol=0, atol=1e-12)
        expected_labels = np.digitize(saved['true'][:, 1], expected_cuts, right=False)
        assert np.array_equal(saved['true_labels'], expected_labels)
        median_index = (np.cumsum(probabilities, axis=1) >= .5).argmax(1)
        np.testing.assert_allclose(saved['pred'][:, 1], expected_reps[median_index], rtol=0, atol=0)
        actual_score = score(saved['true'], saved['pred'])
        baseline_score = score(saved['true'], baseline['pred'])
        assert abs(actual_score - record['score']) < 1e-10
        assert abs(baseline_score - record['baseline']['score']) < 1e-10
        rows.append(dict(case=record['case'], month=month, score=actual_score,
                         baseline=baseline_score, delta=actual_score - baseline_score,
                         balanced_accuracy=record['balanced_accuracy'], macro_f1=record['macro_f1'],
                         logloss=record['logloss'], brier=record['brier']))
    table = pd.DataFrame(rows).sort_values(['case', 'month'])
    table.to_csv(OUT / 'verified_scores.csv', index=False)
    summary = []
    for case, group in table.groupby('case'):
        summary.append(dict(case=case, all5_delta=float(group.delta.mean()),
                            recent3_delta=float(group[group.month >= '2024-09'].delta.mean()),
                            worst_delta=float(group.delta.min()), best_delta=float(group.delta.max()),
                            mean_balanced_accuracy=float(group.balanced_accuracy.mean()),
                            mean_macro_f1=float(group.macro_f1.mean())))
    (OUT / 'verified_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(table.pivot(index='case', columns='month', values='score').round(5).to_string())
    print(pd.DataFrame(summary).round(6).to_string(index=False))
    print('PASS: 15 folds; training-only thresholds/representatives, IDs, truth, probabilities, medians, and scores verified.')


if __name__ == '__main__':
    run()
