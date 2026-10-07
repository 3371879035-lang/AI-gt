"""Utilities for training-fold-only duration distributions."""
import numpy as np
from catboost import CatBoostClassifier
from sklearn.isotonic import isotonic_regression


def training_quantile_scheme(values, bins):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('values must be a finite nonempty vector')
    cuts = np.quantile(values, np.arange(1, bins) / bins)
    if len(np.unique(cuts)) != bins - 1:
        raise ValueError('quantile cuts must be distinct')
    labels = np.digitize(values, cuts, right=False)
    reps = np.array([np.median(values[labels == k]) for k in range(bins)])
    return cuts, reps, labels


def survival_to_class_probabilities(survival):
    survival = np.asarray(survival, dtype=float)
    if survival.ndim != 2 or survival.shape[1] < 1:
        raise ValueError('survival must have shape (samples, thresholds)')
    survival = np.clip(survival, 0, 1)
    survival = np.vstack([isotonic_regression(row, increasing=False, y_min=0, y_max=1)
                          for row in survival])
    return np.column_stack([1 - survival[:, 0],
                            survival[:, :-1] - survival[:, 1:],
                            survival[:, -1]])


def probability_median(probabilities, representatives):
    probabilities = np.asarray(probabilities, dtype=float)
    representatives = np.asarray(representatives, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(representatives):
        raise ValueError('probabilities and representatives do not align')
    if (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError('invalid probability distribution')
    indices = (np.cumsum(probabilities, axis=1) >= 0.5).argmax(axis=1)
    return representatives[indices]


def ordinal_threshold_targets(values, cuts):
    labels = np.digitize(np.asarray(values, dtype=float), np.asarray(cuts, dtype=float), right=False)
    return np.column_stack([labels > k for k in range(len(cuts))]).astype(int)


def fit_distribution(x_train, y_train, x_valid, method, bins, iterations=400, seed=42):
    cuts, reps, labels = training_quantile_scheme(y_train, bins)
    params = dict(iterations=iterations, depth=4, learning_rate=.035,
                  l2_leaf_reg=10, random_strength=.5, thread_count=4,
                  random_seed=seed, verbose=False, allow_writing_files=False)
    if method == 'multiclass':
        model = CatBoostClassifier(loss_function='MultiClass', **params)
        model.fit(x_train, labels)
        if not np.array_equal(model.classes_, np.arange(bins)):
            raise ValueError('all duration classes must appear in training')
        probabilities = model.predict_proba(x_valid)
    elif method == 'ordinal':
        survival = []
        targets = ordinal_threshold_targets(y_train, cuts)
        for k in range(len(cuts)):
            model = CatBoostClassifier(loss_function='Logloss', **params)
            model.fit(x_train, targets[:, k])
            survival.append(model.predict_proba(x_valid)[:, 1])
        probabilities = survival_to_class_probabilities(np.column_stack(survival))
    else:
        raise ValueError(f'unknown distribution method: {method}')
    return dict(cuts=cuts, representatives=reps, probabilities=probabilities,
                durations=probability_median(probabilities, reps))
