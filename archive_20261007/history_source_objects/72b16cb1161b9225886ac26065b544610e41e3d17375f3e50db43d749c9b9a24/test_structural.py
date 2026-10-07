import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('night_structure_test_module', Path(__file__).parents[1] / 'structural.py')
structural = importlib.util.module_from_spec(spec)
spec.loader.exec_module(structural)


def toy():
    rng = np.random.default_rng(32)
    x = rng.normal(size=(90, 22))
    y = np.column_stack([500 + 15 * x[:, 0] + 2 * x[:, 5] * x[:, 17],
                         120 + 4 * x[:, 11] + x[:, 5] * x[:, 17]])
    return x[:70], y[:70], x[70:]


def test_shape_fold_local_deterministic_and_schema():
    x, y, xe = toy()
    recipe = dict(family='shape_additive', target_scope='both', ridge=2,
                  ridge_grid=[1, 10], irls_steps=2, knots=4)
    p, m = structural.fit_predict(recipe, x, y, xe, feature_names=structural.ALL_FEATURES)
    p2, _ = structural.fit_predict(recipe, x, y, xe, feature_names=structural.ALL_FEATURES)
    np.testing.assert_array_equal(p, p2)
    # Adding unrelated evaluation rows cannot change fitted transformations.
    p3, _ = structural.fit_predict(recipe, x, y, np.r_[xe, xe * 1e5], feature_names=structural.ALL_FEATURES)
    np.testing.assert_allclose(p, p3[:len(xe)], rtol=1e-12, atol=1e-10)
    assert m['train_predictions'].shape == y.shape and len(m['inner_selection']) == 2
    assert 'y_eval' not in inspect.signature(structural.fit_predict).parameters
    with pytest.raises(ValueError, match='names/order'):
        structural.fit_predict(recipe, x, y, xe, feature_names=structural.ALL_FEATURES[::-1])


def test_kernel_teacher_is_crossfit_not_in_sample(monkeypatch):
    x, y, xe = toy()
    seen = []
    def teacher(a, labels, b, names):
        seen.append((a.copy(), b.copy()))
        return np.tile(labels.mean(axis=0), (len(b), 1))
    monkeypatch.setattr(structural, '_teacher_v16', teacher)
    recipe = dict(family='kernel_residual', target_scope='time', projection='pls',
                  components=2, rank=16, irls_steps=2, oof_folds=3)
    p, m = structural.fit_predict(recipe, x, y, xe, feature_names=structural.ALL_FEATURES)
    assert len(seen) == 4 and m['teacher_component_fit_count'] == 8
    for a, b in seen[:3]:
        assert not any(np.array_equal(ar, br) for ar in a for br in b)
    assert sorted(j for fold in m['teacher_fold_trace'] for j in fold['validation_indices']) == list(range(len(x)))
    np.testing.assert_array_equal(p[:, 0], m['teacher_eval_predictions'][:, 0])
    assert np.isfinite(p).all() and (p > 0).all()


@pytest.mark.parametrize('change,match', [
    ({'dropout': .2}, 'Unsupported recipe fields'),
    ({'knots': 4.5}, 'must be an integer'),
    ({'ridge': float('nan')}, 'finite number'),
    ({'ridge_grid': [1, float('inf')]}, 'finite numbers'),
])
def test_agent_recipe_is_not_silently_changed(change, match):
    x, y, xe = toy()
    with pytest.raises(ValueError, match=match):
        structural.fit_predict(dict(family='shape_additive', **change), x, y, xe,
                               feature_names=structural.ALL_FEATURES)
