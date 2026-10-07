"""Pre-registered duration distribution experiment on forward monthly folds."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss
from run_experiments import prepare
from duration_ordinal import fit_distribution
from core import metrics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'quantile_ordinal_consistent'
OUT.mkdir(exist_ok=True)
CASES = [('quantile3_multiclass', 'multiclass', 3),
         ('quantile3_ordinal', 'ordinal', 3),
         ('quantile5_ordinal', 'ordinal', 5)]
MONTHS = ['2024-07', '2024-08', '2024-09', '2024-10', '2024-11']


def run():
    arrays, meta = prepare()
    x = arrays['compact'][:len(arrays['y'])]
    y, timestamps, ends = arrays['y'], arrays['t'][:len(arrays['y'])], arrays['end']
    rows = []
    for case, method, bins in CASES:
        for month in MONTHS:
            destination = OUT / f'{case}_{month}.json'
            if destination.exists():
                rows.append(json.loads(destination.read_text()))
                continue
            started = time.time()
            fold_start = np.datetime64(month + '-01', 's').astype(np.int64)
            fold_end = (np.datetime64(month, 'M') + 1).astype('datetime64[s]').astype(np.int64)
            train = (timestamps < fold_start) & (ends <= fold_start)
            valid = (timestamps >= fold_start) & (timestamps < fold_end)
            assert timestamps[train].max() < timestamps[valid].min() and ends[train].max() <= fold_start
            fitted = fit_distribution(x[train], y[train, 1], x[valid], method, bins)
            true_labels = np.digitize(y[valid, 1], fitted['cuts'], right=False)
            probabilities = fitted['probabilities']
            baseline = np.load(ROOT / 'experiments' / f'original_rate_{month}.npz')
            assert np.array_equal(baseline['indices'], np.flatnonzero(valid))
            prediction = baseline['pred'].copy()
            prediction[:, 1] = fitted['durations']
            prediction[:, 0] = baseline['pred'][:, 0] / baseline['pred'][:, 1] * prediction[:, 1]
            brier = np.mean(np.sum((probabilities - np.eye(bins)[true_labels]) ** 2, axis=1))
            record = dict(case=case, method=method, bins=bins, month=month,
                          n_train=int(train.sum()), n_valid=int(valid.sum()),
                          cuts=fitted['cuts'].tolist(), representatives=fitted['representatives'].tolist(),
                          balanced_accuracy=float(balanced_accuracy_score(true_labels, probabilities.argmax(1))),
                          macro_f1=float(f1_score(true_labels, probabilities.argmax(1), average='macro')),
                          logloss=float(log_loss(true_labels, probabilities, labels=np.arange(bins))),
                          brier=float(brier), seconds=time.time() - started,
                          baseline=metrics(y[valid], baseline['pred']), **metrics(y[valid], prediction))
            np.savez_compressed(destination.with_suffix('.npz'), indices=np.flatnonzero(valid),
                                true=y[valid], pred=prediction, probabilities=probabilities,
                                true_labels=true_labels, cuts=fitted['cuts'],
                                representatives=fitted['representatives'])
            destination.write_text(json.dumps(record, indent=2), encoding='utf-8')
            rows.append(record)
            print(json.dumps(record), flush=True)
    table = pd.DataFrame(rows).sort_values(['case', 'month'])
    table.to_csv(OUT / 'scores.csv', index=False)
    print(table.pivot(index='case', columns='month', values='score').round(5).to_string(), flush=True)


if __name__ == '__main__':
    run()
