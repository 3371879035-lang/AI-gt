import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location('exact_adapter', ROOT/'neural.py')
n = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n)


def recipe(mechanism='frozen_sparse_residual'):
    return n.validate_recipe(dict(mechanism=mechanism, attention_width=8,
        residual_max_epochs=5, residual_min_epochs=3, residual_patience=3,
        main_recipe=dict(family='distribution_neural', mode='median_mae', target_scope='time',
            width=8, depth=2, epochs=6, min_epochs=2, patience=3, eval_every=1,
            backbone='additive', input_features=['a', 'b', 'c'], pair_names=[['a', 'b']],
            interaction_kind='product_augmented', batch_size=64, learning_rate=.001,
            weight_decay=.003)))


def data():
    rng = np.random.default_rng(71)
    x = rng.normal(size=(90, 3))
    y = np.exp(np.c_[5+.1*x[:, 2], 4+.05*x[:, 0]*x[:, 1]])
    e = rng.normal(size=(7, 3))
    return x, y, e


def test_main_source_byte_identical_to_official_model():
    assert (ROOT/'distribution.py').read_bytes() == (ROOT.parent/'structural_dream_20260927_r03_confirm/distribution.py').read_bytes()
    assert hashlib.sha256((ROOT/'distribution.py').read_bytes()).hexdigest() == n.MAIN_SHA256


def test_control_exactly_reproduces_original_predictions_and_curves():
    x, y, e = data()
    p = recipe('control')
    a, ma = n.fit_predict(p, x, y, e, seed=12, feature_names=['a', 'b', 'c'])
    b, mb = n.main.fit_predict(p['main_recipe'], x, y, e, seed=12, feature_names=['a', 'b', 'c'])
    np.testing.assert_array_equal(a, b)
    assert ma['inner']['curve'] == mb['inner']['curve']
    assert ma['fitted_state_sha256'] == mb['fitted_state_sha256']


def test_captured_main_replays_original_split_stopping_and_full_state():
    x, y, e = data()
    p = recipe()
    torch.set_num_threads(1)
    model, infer, _, _, ma = n._fit_main(x, y, p, 12, np.arange(len(x)))
    b, mb = n.main.fit_predict(p['main_recipe'], x, y, e, seed=12, feature_names=['a', 'b', 'c'])
    np.testing.assert_array_equal(infer(e)[:, 0], b[:, 1])
    assert ma['inner']['curve'] == mb['inner']['curve']
    assert ma['fitted_state_sha256'] == mb['fitted_state_sha256'] == n._state_hash(model)
    assert ma['main_selection_train_indices'] == mb['inner_train_indices']
    assert ma['main_selection_stop_indices'] == mb['inner_stop_indices']


def test_zero_residual_identity_and_isolated_rng():
    x, y, e = data()
    p = recipe()
    torch.manual_seed(18)
    state = torch.random.get_rng_state().clone()
    attention = n._attention(3, p, 12)
    assert torch.equal(state, torch.random.get_rng_state())
    np.testing.assert_array_equal(attention(torch.tensor(e, dtype=torch.float32)).detach().numpy(), np.zeros((len(e), 1)))
    a, m = n._stage(x, y, e, p, 12, np.arange(len(x)), fixed_epochs=0)
    b, _ = n.main.fit_predict(p['main_recipe'], x, y, e, seed=12, feature_names=['a', 'b', 'c'])
    np.testing.assert_array_equal(a[:, 0], b[:, 1])
    assert m['main_state_before'] == m['main_state_after']


@pytest.mark.parametrize('mechanism', ['control', 'frozen_sparse_residual'])
def test_outer_inputs_do_not_influence_any_training(mechanism):
    x, y, e = data()
    p = recipe(mechanism)
    a, ma = n.fit_predict(p, x, y, e, seed=12, feature_names=['a', 'b', 'c'])
    b, mb = n.fit_predict(p, x, y, np.vstack([e, e*100]), seed=12, feature_names=['a', 'b', 'c'])
    np.testing.assert_allclose(a, b[:len(e)], rtol=0, atol=0)
    np.testing.assert_array_equal(ma['train_predictions'], mb['train_predictions'])
    assert ma['inner']['curve'] == mb['inner']['curve']
    if mechanism != 'control':
        assert ma['main_state_after'] == mb['main_state_after']
        assert ma['inner']['main']['fitted_state_sha256'] == mb['inner']['main']['fitted_state_sha256']


def test_inner_stop_labels_cannot_enter_main_training_or_selection():
    x, y, _ = data()
    p = recipe()
    tr, va = n._split(len(x), 12, p['main_recipe']['inner_fraction'])
    _, a = n._stage(x[tr], y[tr], x[va], p, 12, tr, stop_y=y[va])
    _, b = n._stage(x[tr], y[tr], x[va], p, 12, tr, stop_y=y[va]*1.7)
    assert a['main_state_before'] == b['main_state_before']
    assert a['main']['inner']['curve'] == b['main']['inner']['curve']
    assert a['main_selected_epochs'] == b['main_selected_epochs']
    np.testing.assert_array_equal(a['main_evaluation_predictions'], b['main_evaluation_predictions'])
    assert set(a['main']['main_training_indices']) == set(tr)
    assert not (set(a['main']['main_training_indices']) & set(va))
    assert set(a['main']['main_selection_train_indices']) | set(a['main']['main_selection_stop_indices']) == set(tr)


def test_frozen_main_and_final_identity_anchor_even_after_residual_updates():
    x, y, e = data()
    p = recipe()
    a, m = n.fit_predict(p, x, y, e, seed=12, feature_names=['a', 'b', 'c'])
    b, base = n.main.fit_predict(p['main_recipe'], x, y, e, seed=12, feature_names=['a', 'b', 'c'])
    np.testing.assert_array_equal(m['main_eval_predictions'], b)
    np.testing.assert_array_equal(m['main_train_predictions'], base['train_predictions'])
    assert m['main_state_before'] == m['main_state_after'] == base['fitted_state_sha256']
    assert m['inner']['main_state_before'] == m['inner']['main_state_after']
    assert m['residual_eval_contribution_mae'] == pytest.approx(np.abs(a[:, 1]-b[:, 1]).mean())
    np.testing.assert_array_equal(a[:, 0], b[:, 0])


def test_declared_graph_has_no_product_tokens_or_cross_component_paths():
    p = recipe()
    attention = n._attention(3, p, 12)
    expected = torch.tensor([[False, False, True], [False, False, True], [True, True, False]])
    assert torch.equal(attention.forbidden, expected)
    assert attention.feature_weight.shape[0] == 3


def test_invalid_recipes_refused():
    p = recipe()
    for patch in [dict(mechanism='unknown'), dict(attention_depth=2), dict(attention_width=7),
                  dict(attention_scale=0), dict(residual_min_epochs=99)]:
        with pytest.raises(ValueError):
            n.validate_recipe({**p, **patch})
