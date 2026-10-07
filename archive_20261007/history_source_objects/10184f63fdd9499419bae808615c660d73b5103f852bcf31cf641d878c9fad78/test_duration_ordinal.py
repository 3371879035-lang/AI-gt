import numpy as np
from duration_ordinal import (
    training_quantile_scheme,
    survival_to_class_probabilities,
    probability_median,
    fit_distribution,
    ordinal_threshold_targets,
)


def test_training_quantiles_and_representatives_use_training_values_only():
    y = np.arange(1.0, 10.0)
    cuts, reps, labels = training_quantile_scheme(y, bins=3)
    np.testing.assert_allclose(cuts, [11 / 3, 19 / 3])
    np.testing.assert_allclose(reps, [2, 5, 8])
    np.testing.assert_array_equal(labels, [0, 0, 0, 1, 1, 1, 2, 2, 2])


def test_survival_probabilities_are_monotone_and_form_valid_classes():
    survival = np.array([[0.8, 0.3], [0.2, 0.7], [1.2, -0.1]])
    classes = survival_to_class_probabilities(survival)
    np.testing.assert_allclose(classes, [[0.2, 0.5, 0.3], [0.55, 0.0, 0.45], [0.0, 1.0, 0.0]])
    np.testing.assert_allclose(classes.sum(axis=1), 1)
    assert (classes >= 0).all()


def test_probability_median_targets_absolute_error():
    probabilities = np.array([[0.51, 0.0, 0.49], [0.2, 0.31, 0.49], [0.1, 0.2, 0.7]])
    reps = np.array([100.0, 125.0, 150.0])
    np.testing.assert_array_equal(probability_median(probabilities, reps), [100, 125, 150])


def test_quantile_scheme_rejects_collapsed_bins():
    y = np.ones(12)
    try:
        training_quantile_scheme(y, bins=3)
    except ValueError as exc:
        assert 'distinct' in str(exc)
    else:
        raise AssertionError('collapsed bins must be rejected')


def test_distribution_models_return_valid_probabilities_from_training_scheme():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(90, 3))
    y = 110 + 12 * x[:, 0] + rng.normal(scale=2, size=90)
    valid = np.array([[-2.0, 0, 0], [0.0, 0, 0], [2.0, 0, 0]])
    for method, bins in [('multiclass', 3), ('ordinal', 3), ('ordinal', 5)]:
        result = fit_distribution(x, y, valid, method=method, bins=bins, iterations=40)
        assert result['probabilities'].shape == (3, bins)
        np.testing.assert_allclose(result['probabilities'].sum(axis=1), 1)
        assert (result['probabilities'] >= 0).all()
        assert np.all(np.diff(result['representatives']) > 0)
        assert result['durations'][0] <= result['durations'][-1]


def test_ordinal_targets_put_threshold_ties_in_upper_class():
    values = np.array([1.0, 3.0, 5.0, 7.0])
    targets = ordinal_threshold_targets(values, np.array([3.0, 5.0]))
    np.testing.assert_array_equal(targets, [[0, 0], [1, 0], [1, 1], [1, 1]])
