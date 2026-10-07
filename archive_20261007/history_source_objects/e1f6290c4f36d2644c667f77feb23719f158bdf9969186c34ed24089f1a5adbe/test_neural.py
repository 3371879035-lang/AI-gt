import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest


def test_learner_module_exists():
    assert Path(__file__).with_name('neural.py').is_file(), 'R14 learner is missing'


@pytest.fixture
def n():
    path = Path(__file__).with_name('neural.py')
    assert path.is_file(), 'R14 graph learner has not been implemented'
    spec = importlib.util.spec_from_file_location('r14_graph_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sample():
    rng = np.random.default_rng(173)
    x = rng.normal(size=(96, 10))
    y = np.column_stack([500*np.exp(.05*x[:, 2]), 100*np.exp(.12*x[:, 0]*x[:, 1])])
    return x, y, x[:5].copy()


@pytest.fixture
def fast_main(n, monkeypatch):
    # Exercise the real immutable main and all nested fits, with only its epoch
    # budget shortened inside this test wrapper; production accepts no override.
    original = n._fit_main
    def shortened(x, y, p, seed, ids):
        q = copy.deepcopy(p)
        q['main_recipe'].update(epochs=2, min_epochs=1, patience=1, eval_every=1)
        return original(x, y, q, seed, ids)
    monkeypatch.setattr(n, '_fit_main', shortened)
    return n


def test_exact_recipe_and_fixed_budget(n):
    p = n.validate_recipe({})
    assert p['main_recipe'] == n.FROZEN_MAIN_RECIPE
    assert p['edge_budget'] == 3 and p['attention_width'] == 32
    for field, value in [('edge_budget', 4), ('attention_width', 64), ('graph_mode', 'full')]:
        with pytest.raises(ValueError):
            n.validate_recipe({field: value})
    changed = copy.deepcopy(p['main_recipe'])
    changed['epochs'] += 1
    with pytest.raises(ValueError):
        n.validate_recipe({'main_recipe': changed})


def test_actual_canonical_control_matches_frozen_product(n, sample):
    x, y, xe = sample
    p = n.validate_recipe({'mechanism': 'control'})
    names = p['main_recipe']['input_features']
    a, meta = n.fit_predict(p, x, y, xe, seed=12, feature_names=names)
    b, old = n.parent.main.fit_predict(p['main_recipe'], x, y, xe, seed=12,
                                     feature_names=names)
    np.testing.assert_array_equal(a, b)
    assert meta['main']['fitted_state_sha256'] == old['fitted_state_sha256']
    assert meta['exact_main_recipe'] and meta['exact_main_control']


def test_api_rejects_invalid_rows_and_seed(n, sample):
    x, y, xe = sample
    p = n.validate_recipe({})
    names = p['main_recipe']['input_features']
    with pytest.raises(ValueError):
        n.fit_predict(p, x, y, xe, seed=True, feature_names=names)
    bad = xe.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        n.fit_predict(p, x, y, bad, feature_names=names)
    with pytest.raises(ValueError):
        n.fit_predict(p, x, y, xe, feature_names=names[:-1] + [names[0]])


def test_hard_graph_edges_duplicates_forbidden_and_matching_initialization(n):
    import torch
    p = n.validate_recipe({})
    a = [(0, 1), (2, 3), (4, 5)]
    b = [(0, 2), (1, 4), (6, 8)]
    mask = n._allowed_mask(10, a)
    assert mask.sum() == 16 and np.array_equal(mask, mask.T)
    assert np.diag(mask).all() and not mask[0, 9]
    for invalid in [a[:2], [(0, 1), (1, 0), (4, 5)], [(0, 0), (2, 3), (4, 5)], [(0, 10), (2, 3), (4, 5)]]:
        with pytest.raises(ValueError):
            n._allowed_mask(10, invalid)
    first, second = n._attention(10, p, 8, a), n._attention(10, p, 8, b)
    assert n._parameter_hash(first) == n._parameter_hash(second)
    for (_, x), (_, y) in zip(first.named_parameters(), second.named_parameters()):
        assert torch.equal(x, y)
    assert torch.equal(first(torch.randn(6, 10)), torch.zeros(6, 1))


def test_supervised_selector_changes_with_training_targets(n, sample):
    import torch
    torch.set_num_threads(1)
    x, y, _ = sample
    p = n.validate_recipe({'graph_mode': 'learned', 'selector_epochs': 8})
    anchor = np.full((len(x), 1), 100.)
    a, ma = n._select_edges(x, y, anchor, p, 13, np.arange(len(x)), gain=.1)
    changed = y.copy()
    changed[:, 1] = 100*np.exp(.12*x[:, 6]*x[:, 7])
    b, mb = n._select_edges(x, changed, anchor, p, 13, np.arange(len(x)), gain=.1)
    assert len(a) == len(b) == 3
    assert a != b, 'Changing supervised relationships must change the selected topology in this fixture'
    assert ma['optimizer_steps'] > 0
    assert np.ptp(ma['edge_logits']) > 1e-7
    assert not np.allclose(ma['edge_logits'], mb['edge_logits'], atol=1e-7, rtol=0)
    assert ma['state_sha256'] != mb['state_sha256']
    assert ma['training_indices'] == list(range(len(x)))


def test_zero_epoch_is_bit_exact_frozen_main(fast_main, sample):
    n = fast_main
    x, y, xe = sample
    p = n.validate_recipe({'residual_max_epochs': 0, 'residual_min_epochs': 0})
    pred, meta = n.fit_predict(p, x, y, xe, seed=8, feature_names=p['main_recipe']['input_features'])
    np.testing.assert_array_equal(pred, meta['main_eval_predictions'])
    np.testing.assert_array_equal(meta['train_predictions'], meta['main_train_predictions'])
    assert meta['main_state_before'] == meta['main_state_after']
    assert meta['residual_selected_epochs'] == 0


def test_eval_perturbation_cannot_change_fitted_graph_or_state(fast_main, sample):
    n = fast_main
    x, y, xe = sample
    p = n.validate_recipe({'graph_mode': 'learned', 'selector_epochs': 3,
        'residual_max_epochs': 2, 'residual_min_epochs': 1, 'residual_patience': 1})
    a, ma = n.fit_predict(p, x, y, xe, seed=8, feature_names=p['main_recipe']['input_features'])
    b, mb = n.fit_predict(p, x, y, np.concatenate([xe, xe*7]), seed=8,
                         feature_names=p['main_recipe']['input_features'])
    np.testing.assert_array_equal(a, b[:len(xe)])
    assert ma['selected_edges'] == mb['selected_edges']
    assert ma['graph_selection']['state_sha256'] == mb['graph_selection']['state_sha256']
    assert ma['residual_state_sha256'] == mb['residual_state_sha256']
    assert ma['inner']['curve'] == mb['inner']['curve']
    stop = set(ma['inner_stop_indices'])
    assert not stop.intersection(ma['inner']['graph_selection']['training_indices'])
    assert not stop.intersection(ma['inner']['main']['main_training_indices'])
    for contract in ma['inner']['crossfit_contract']:
        assert not stop.intersection(contract['fit_indices'] + contract['held_indices'])
        assert not set(contract['held_indices']).intersection(contract['fit_indices'])


def test_stopping_targets_never_change_selector_or_teacher(fast_main, sample):
    n = fast_main
    x, y, _ = sample
    p = n.validate_recipe({'graph_mode': 'learned', 'selector_epochs': 2,
        'residual_max_epochs': 1, 'residual_min_epochs': 0})
    args = (x[:72], y[:72], x[72:], p, 7, np.arange(72))
    _, a = n._stage(*args, stop_y=y[72:])
    _, b = n._stage(*args, stop_y=y[72:]*2)
    assert a['main_state_before'] == b['main_state_before']
    assert a['graph_selection']['state_sha256'] == b['graph_selection']['state_sha256']
    assert a['selected_edges'] == b['selected_edges']
