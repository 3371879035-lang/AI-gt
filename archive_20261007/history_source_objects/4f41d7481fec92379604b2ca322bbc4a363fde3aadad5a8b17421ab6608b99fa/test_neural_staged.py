import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('staged_neural', Path(__file__).resolve().parents[1] / 'neural.py')
neural = importlib.util.module_from_spec(spec)
spec.loader.exec_module(neural)


def fixture():
    rng = np.random.default_rng(24)
    x = rng.normal(size=(48, 3))
    y = np.column_stack([300 + 10*x[:, 0], 100 + 6*x[:, 1]])
    return x, y, rng.normal(size=(8, 3))


def recipe(**changes):
    return dict(family='additive_neural', additive_attention=True, width=8, depth=1,
        attention_width=8, attention_depth=1, max_epochs=3, min_epochs=1,
        patience=2, batch_size=16, dropout=.15, main_warmup_epochs=3,
        freeze_main_after_warmup=True, **changes)


def stage_recipe():
    p = neural.validate_recipe(recipe())
    p.update(_input_indices=[0,1,2], _network_names=['a','b','c'], _pair_indices=[])
    return p


def test_frozen_main_retains_weights_while_attention_learns(monkeypatch):
    import torch
    torch.set_num_threads(1)
    x, y, xe = fixture()
    models = []
    original = neural._build_net
    def build(*args):
        model = original(*args)
        models.append(model)
        return model
    monkeypatch.setattr(neural, '_build_net', build)
    p = stage_recipe()
    initial, a = neural._stage(x, y, xe, p, 19, ['a','b','c'], np.arange(len(x)), fixed_epochs=0)
    final, b = neural._stage(x, y, xe, p, 19, ['a','b','c'], np.arange(len(x)), fixed_epochs=2)
    for first, second in zip(models[0].main.parameters(), models[1].main.parameters()):
        assert torch.equal(first, second)
        assert not second.requires_grad
        assert second.grad is None
    assert any(not torch.equal(first, second) for first, second in zip(models[0].attention.parameters(), models[1].attention.parameters()))
    np.testing.assert_allclose(initial, a['main_eval_predictions'])
    np.testing.assert_allclose(a['main_eval_predictions'], b['main_eval_predictions'])
    assert not np.allclose(initial, final)
    assert a['actual_epochs'] == 3 and a['post_warmup_epochs'] == 0
    assert b['actual_epochs'] == 5 and b['post_warmup_epochs'] == 2
    assert b['warmup_optimization_steps'] == 9 and b['optimization_steps'] == 15
    assert a['teacher_eval_predictions'] is None
    assert a['main_train_predictions'].shape == y.shape


def test_warmup_inner_and_final_ignore_outer_eval_distribution():
    x, y, xe = fixture()
    a, ma = neural.fit_predict(recipe(), x, y, xe, seed=19)
    _, mb = neural.fit_predict(recipe(), x, y, xe * 100, seed=19)
    assert ma['inner'] == mb['inner']
    assert ma['warmup_curve'] == mb['warmup_curve']
    np.testing.assert_array_equal(ma['main_train_predictions'], mb['main_train_predictions'])
    assert ma['actual_epochs'] == ma['inner']['best_epochs'] + 3
    assert ma['inner']['warmup_epochs'] == 3


def test_zero_warmup_defaults_are_identical():
    x, y, xe = fixture()
    base = recipe()
    del base['main_warmup_epochs']
    del base['freeze_main_after_warmup']
    a, ma = neural.fit_predict(base, x, y, xe, seed=19)
    b, mb = neural.fit_predict(dict(base, main_warmup_epochs=0, freeze_main_after_warmup=False), x, y, xe, seed=19)
    np.testing.assert_array_equal(a, b)
    assert ma['inner'] == mb['inner']
    assert ma['actual_epochs'] == ma['post_warmup_epochs']


@pytest.mark.parametrize('changes', [
    {'main_warmup_epochs': -1}, {'main_warmup_epochs': 401},
    {'main_warmup_epochs': 1.5}, {'main_warmup_epochs': True},
    {'freeze_main_after_warmup': 1},
    {'main_warmup_epochs': 0, 'freeze_main_after_warmup': True},
    {'additive_attention': False, 'main_warmup_epochs': 3},
])
def test_invalid_staged_recipes_rejected(changes):
    p = recipe()
    p.update(changes)
    with pytest.raises(ValueError):
        neural.validate_recipe(p)
