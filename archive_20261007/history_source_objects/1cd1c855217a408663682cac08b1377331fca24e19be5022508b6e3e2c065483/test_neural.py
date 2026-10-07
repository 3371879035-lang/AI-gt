import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest


def test_module_exists():
    assert Path(__file__).with_name('neural.py').is_file(), 'Topology transfer adapter is not implemented'


@pytest.fixture
def n():
    spec = importlib.util.spec_from_file_location('r15_test', Path(__file__).with_name('neural.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def data():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(90, 10))
    y = np.column_stack([500*np.exp(.03*x[:, 1]), 100*np.exp(.1*x[:, 0]*x[:, 2])])
    return x, y, x[:4].copy()


def config(n, transfer):
    return n.validate_recipe(dict(topology_transfer=transfer, graph_mode='learned',
        selector_epochs=2, residual_max_epochs=2, residual_min_epochs=1, residual_patience=1))


@pytest.fixture
def fast(n, monkeypatch):
    original = n._load_base
    def load():
        module = original()
        fit = module._fit_main
        def short(x, y, p, seed, ids):
            q = copy.deepcopy(p)
            q['main_recipe'].update(epochs=2, min_epochs=1, patience=1, eval_every=1)
            return fit(x, y, q, seed, ids)
        module._fit_main = short
        return module
    monkeypatch.setattr(n, '_load_base', load)
    return n


def test_refit_replays_real_frozen_r14_exactly(n, data):
    x, y, xe = data
    recipe = config(n, 'refit')
    names = recipe['main_recipe']['input_features']
    a, ma = n.fit_predict(recipe, x, y, xe, 5, names)
    old = n._load_base()
    b, mb = old.fit_predict({k: v for k, v in recipe.items() if k != 'topology_transfer'}, x, y, xe, 5, names)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ma['train_predictions'], mb['train_predictions'])
    assert ma['residual_state_sha256'] == mb['residual_state_sha256']
    assert ma['selected_edges'] == mb['selected_edges']
    assert ma['inner']['curve'] == mb['inner']['curve']


def test_frozen_graph_keeps_inner_edges_and_full_teacher_rows(fast, data):
    x, y, xe = data
    p = config(fast, 'freeze_inner')
    _, m = fast.fit_predict(p, x, y, xe, 5, p['main_recipe']['input_features'])
    assert m['selected_edges'] == m['inner']['selected_edges']
    assert m['selected_edge_names'] == m['inner']['selected_edge_names']
    assert m['source_graph_training_indices'] == m['inner_train_indices']
    assert not set(m['source_graph_training_indices']) & set(m['inner_stop_indices'])
    assert not m['final_graph_refit_on_all_training_rows']
    assert m['main']['main_training_indices'] == list(range(len(x)))
    assert m['discarded_final_graph_selection']['training_indices'] == list(range(len(x)))
    assert m['discarded_final_graph_selection']['optimizer_steps'] > 0
    assert m['residual_selected_epochs'] == m['inner']['residual_selected_epochs']
    assert m['graph_selection']['selected_edges'] == m['selected_edges']
    assert sorted(i for c in m['crossfit_contract'] for i in c['held_indices']) == list(range(len(x)))
    assert m['main_state_before'] == m['main_state_after']


def test_same_work_executed_before_the_graph_override(fast, data):
    x, y, xe = data
    outputs = []
    for transfer in ('refit', 'freeze_inner'):
        p = config(fast, transfer)
        _, m = fast.fit_predict(p, x, y, xe, 5, p['main_recipe']['input_features'])
        outputs.append(m)
    control, child = outputs
    assert control['main_state_before'] == child['main_state_before']
    assert control['residual_initial_parameter_sha256'] == child['residual_initial_parameter_sha256']
    assert control['residual_supervision_anchor_sha256'] == child['residual_supervision_anchor_sha256']
    assert control['inner']['curve'] == child['inner']['curve']
    assert control['graph_selection']['state_sha256'] == child['discarded_final_graph_selection']['state_sha256']
    assert control['graph_selection']['selected_edges'] == child['discarded_final_graph_selection']['selected_edges']
    assert control['selector_optimizer_steps_executed'] == child['selector_optimizer_steps_executed']
    assert control['optimizer_steps'] == child['optimizer_steps']


def test_eval_perturbation_cannot_change_child_fit(fast, data):
    x, y, xe = data
    p = config(fast, 'freeze_inner')
    names = p['main_recipe']['input_features']
    a, ma = fast.fit_predict(p, x, y, xe, 5, names)
    b, mb = fast.fit_predict(p, x, y, np.concatenate([xe, xe*9]), 5, names)
    np.testing.assert_array_equal(a, b[:len(xe)])
    assert ma['selected_edges'] == mb['selected_edges']
    assert ma['residual_state_sha256'] == mb['residual_state_sha256']
    assert ma['discarded_final_graph_selection']['state_sha256'] == mb['discarded_final_graph_selection']['state_sha256']
    assert ma['inner']['curve'] == mb['inner']['curve']


def test_r14_contract_remains_strict(n):
    with pytest.raises(ValueError):
        n.validate_recipe({'topology_transfer': 'unknown'})
    with pytest.raises(ValueError):
        n.validate_recipe({'edge_budget': 4})
    with pytest.raises(ValueError):
        n.validate_recipe({'anything': 1})
