"""Participant baseline; reads only the public training labels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor


def load(data_dir, split):
    samples = pd.read_csv(data_dir / split / f'{split}_samples.csv')
    features = pd.read_csv(data_dir / split / f'{split}_features.csv')
    if samples.sample_id.isna().any() or features.sample_id.isna().any():
        raise ValueError('Blank sample_id')
    if set(samples.sample_id) != set(features.sample_id):
        raise ValueError('Sample and feature IDs differ')
    data = samples.merge(features, on='sample_id', validate='one_to_one', sort=False)
    return data, [c for c in features.columns if c != 'sample_id']


def model():
    return MultiOutputRegressor(HistGradientBoostingRegressor(
        max_iter=180, max_leaf_nodes=15, l2_regularization=5, random_state=42))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, default=Path('result.csv'))
    args = parser.parse_args()
    train, fields = load(args.data_dir, 'train')
    test, test_fields = load(args.data_dir, 'test')
    if fields != test_fields:
        raise ValueError('Train and test feature columns differ')
    if len(train) != 2754 or len(test) != 548:
        raise ValueError('Wrong semifinal V2 sample count')
    fields = fields + ['spout_no']
    targets = ['tap_iron', 'tap_time_len']
    fitting, validation = train_test_split(train, test_size=.2, random_state=42)
    estimator = model()
    estimator.fit(fitting[fields], fitting[targets])
    pred = estimator.predict(validation[fields])
    actual = validation[targets].to_numpy()
    errors = np.abs(pred - actual).sum(axis=0) / actual.sum(axis=0)
    print(f'Validation WMAPE iron={errors[0]:.6f}, time={errors[1]:.6f}, score={max(0,100-50*errors.sum()):.4f}')
    estimator = model()
    estimator.fit(train[fields], train[targets])
    predicted = estimator.predict(test[fields])
    if not np.isfinite(predicted).all():
        raise ValueError('Non-finite prediction')
    result = pd.DataFrame({'sample_id': test.sample_id,
                          'pred_tap_iron': np.maximum(predicted[:, 0], 0),
                          'pred_tap_time_len': np.maximum(predicted[:, 1], 0)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f'Wrote {len(result)} rows to {args.output}')


if __name__ == '__main__':
    main()
