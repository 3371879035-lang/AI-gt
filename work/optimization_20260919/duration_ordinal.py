"""Utilities for training-fold-only duration distributions."""
import numpy as np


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
    survival = np.minimum.accumulate(np.clip(survival, 0, 1), axis=1)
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
