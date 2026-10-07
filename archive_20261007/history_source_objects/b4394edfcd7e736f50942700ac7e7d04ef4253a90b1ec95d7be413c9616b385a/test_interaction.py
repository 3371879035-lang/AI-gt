import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


model = load(HERE / 'interaction.py', 'interaction_under_test')


def recipe(**changes):
    p = dict(family='additive_neural', additive_attention=True,
        width=8, depth=1, attention_width=8, attention_depth=1,
        attention_graph='declared_pairs', attention_pooling='token_norm',
        pair_names=[['a', 'b']], input_features=['a', 'b', 'c'],
        max_epochs=3, min_epochs=1, patience=2, main_warmup_epochs=2,
        freeze_main_after_warmup=True, dropout=0., batch_size=16,
        main_pair_effects=False, interaction_centering='anchored_mean')
    p.update(changes)
    return p


def built(**changes):
    p = model.validate_recipe(recipe(**changes))
    p.update(_input_indices=[0, 1, 2], _network_names=['a', 'b', 'c'], _pair_indices=[(0, 1)])
    net = model._build_net(3, p).double().eval()
    net.attention.set_reference(np.array([[.4, .8, 1.2], [.6, 1.2, 1.8]]))
    with torch.no_grad():
        net.attention.head.weight.normal_()
    return net


def fixture():
    rng = np.random.default_rng(44)
    x = rng.normal(size=(60, 3))
    y = np.column_stack([300+5*x[:, 0], 100+6*x[:, 1]+3*x[:, 0]*x[:, 1]])
    return x, y, rng.normal(size=(9, 3))


def test_anchored_function_cancels_axes_but_keeps_interaction_and_gradients():
    torch.set_num_threads(1)
    torch.manual_seed(61)
    net = built()
    ref = net.attention.interaction_reference.detach()
    axes = ref.expand(4, 3).clone()
    for j in range(3):
        axes[j+1, j] += 2.
    torch.testing.assert_close(net.attention(axes), torch.zeros((4, 2), dtype=torch.float64), rtol=0, atol=1e-12)
    joint = ref[None].clone()
    joint[:, :2] += 2.
    output = net.attention(joint)
    assert output.abs().max().item() > 1e-6
    output.square().sum().backward()
    assert net.attention.feature_weight.grad.abs().max().item() > 1e-8
    assert not net.attention.interaction_reference.requires_grad


def test_main_network_has_only_univariate_channels_in_both_controls():
    a = built()
    b = built(interaction_centering='off')
    assert a.main.pairs == b.main.pairs == []
    assert a.main.channels == b.main.channels == 3
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())


def test_disconnected_feature_does_not_change_centered_interaction():
    torch.manual_seed(33)
    net = built()
    x = torch.randn(4, 3, dtype=torch.float64)
    changed = x.clone()
    changed[:, 2] += 30.
    torch.testing.assert_close(net.attention(x), net.attention(changed), rtol=0, atol=1e-12)


def test_outer_eval_perturbation_cannot_change_reference_or_learning():
    x, y, xe = fixture()
    p = recipe()
    pred, ma = model.fit_predict(p, x, y, xe, seed=44, feature_names=['a', 'b', 'c'])
    reverse, mb = model.fit_predict(p, x, y, xe[::-1], seed=44, feature_names=['a', 'b', 'c'])
    _, mc = model.fit_predict(p, x, y, xe*1000, seed=44, feature_names=['a', 'b', 'c'])
    np.testing.assert_allclose(pred[::-1], reverse, rtol=1e-6)
    assert ma['inner'] == mb['inner'] == mc['inner']
    np.testing.assert_array_equal(ma['train_predictions'], mc['train_predictions'])
    assert ma['interaction_reference'] == mc['interaction_reference']
    assert ma['interaction_reference_fit_rows'] == len(x)
    assert ma['inner']['interaction_reference_fit_rows'] == len(ma['inner_train_indices'])
    pre = model.Preprocess().fit(x)
    np.testing.assert_allclose(ma['interaction_reference'], pre.transform(x).mean(axis=0), atol=1e-7)
    assert ma['actual_epochs'] == ma['inner']['best_epochs']+p['main_warmup_epochs']
    assert np.isfinite(pred).all() and (pred > 0).all()


def test_default_off_numerically_preserves_frozen_old_model():
    old_path = HERE.parent / 'overnight_dream_20260927/neural.py'
    assert hashlib.sha256(old_path.read_bytes()).hexdigest() == model.FROZEN_SOURCE['sha256']
    old = load(old_path, 'frozen_original_neural')
    x, y, xe = fixture()
    p = recipe()
    p.pop('main_pair_effects')
    p.pop('interaction_centering')
    a, ma = old.fit_predict(p, x, y, xe, seed=14, feature_names=['a', 'b', 'c'])
    b, mb = model.fit_predict(p, x, y, xe, seed=14, feature_names=['a', 'b', 'c'])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ma['train_predictions'], mb['train_predictions'])
    assert ma['inner']['curve'] == mb['inner']['curve']
    assert model._legacy().__file__ == old._legacy().__file__


@pytest.mark.parametrize('changes', [
    {'interaction_centering': 'anova'}, {'interaction_centering': True},
    {'main_pair_effects': True}, {'main_pair_effects': 0},
    {'dropout': .1}, {'additive_attention': False},
])
def test_invalid_structure_recipe_rejected(changes):
    with pytest.raises(ValueError):
        model.validate_recipe(recipe(**changes))


def test_reference_required_before_centered_attention_inference():
    net = built()
    net.attention.reference_fit_rows = 0
    with pytest.raises(RuntimeError, match='reference'):
        net.attention(torch.zeros((2, 3), dtype=torch.float64))
