import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

spec = importlib.util.spec_from_file_location('graph_neural', Path(__file__).resolve().parents[1] / 'neural.py')
neural = importlib.util.module_from_spec(spec)
spec.loader.exec_module(neural)


def recipe(**changes):
    p = dict(family='direct_attention', width=8, depth=2, dropout=0.,
        max_epochs=3, min_epochs=1, patience=2, batch_size=16,
        pair_names=[['b', 'a']], attention_graph='declared_pairs', attention_pooling='token_norm')
    p.update(changes)
    return p


def prepared(**changes):
    p = neural.validate_recipe(recipe(**changes))
    # Reordered selected feature coordinates; these are not original-table IDs.
    p.update(_input_indices=[3, 1, 4], _network_names=['b', 'a', 'c'], _pair_indices=[(0, 1)])
    return p


def test_disconnected_token_invariance_and_allowed_edge_effect():
    torch.set_num_threads(1)
    torch.manual_seed(22)
    model = neural._build_net(4, prepared()).eval()
    x = torch.randn(3, 4)
    original = model.encode_tokens(x)
    changed = x.clone()
    changed[:, 2] += 50  # Unpaired original feature has self-only edges.
    disconnected = model.encode_tokens(changed)
    torch.testing.assert_close(original[:, [0, 1, 3]], disconnected[:, [0, 1, 3]], rtol=0, atol=0)
    assert not torch.allclose(original[:, 2], disconnected[:, 2])
    changed = x.clone()
    changed[:, 1] += 5
    connected = model.encode_tokens(changed)
    assert not torch.allclose(original[:, 0], connected[:, 0])
    torch.testing.assert_close(original[:, 2], connected[:, 2], rtol=0, atol=0)
    assert model.attention_mask.dtype == torch.bool
    assert 'attention_mask' in dict(model.named_buffers())


@pytest.mark.parametrize('hybrid', [False, True])
def test_product_links_teacher_isolation_and_edge_metadata(hybrid):
    p = prepared(family='additive_neural' if hybrid else 'residual_attention',
        teacher_kind='v16', additive_attention=hybrid)
    count = 5 if hybrid else 6
    model = neural._build_net(count, p).eval()
    attn = model.attention if hybrid else model
    allowed = ~attn.attention_mask
    assert bool(allowed[0, 1]) and bool(allowed[1, 0])
    for teacher in (3, 4):
        assert int(allowed[teacher].sum()) == 1
        assert int(allowed[:, teacher].sum()) == 1
    assert int(allowed[2].sum()) == 1
    if not hybrid:
        assert allowed[5].tolist() == [True, True, False, False, False, True]
        assert attn.graph_metadata['attention_product_links'] == [{'token': 5, 'sources': [0, 1]}]
    else:
        assert attn.graph_metadata['attention_product_links'] == []
    assert attn.graph_metadata['attention_allowed_directed_edges'] == count + (2 if hybrid else 6)
    torch.manual_seed(44)
    x = torch.randn(2, count)
    y = x.clone()
    y[:, 3:5] += 100
    first, second = attn.encode_tokens(x), attn.encode_tokens(y)
    isolated = [0, 1, 2] if hybrid else [0, 1, 2, 5]
    torch.testing.assert_close(first[:, isolated], second[:, isolated], rtol=0, atol=0)


def test_full_path_matches_original_unmasked_computation_exactly():
    p = prepared(attention_graph='full', attention_pooling='post_norm')
    torch.manual_seed(22)
    model = neural._build_net(4, p).eval()
    # Nonzero heads test the representation as well as the default zero output.
    with torch.no_grad():
        model.head.weight.normal_()
        model.skip.weight.normal_()
    x = torch.randn(3, 4)
    h = x[:, :, None] * model.feature_weight + model.feature_bias
    previous = model.head(model.norm(model.blocks(h).mean(dim=1))) + model.skip(x)
    torch.testing.assert_close(model(x), previous, rtol=0, atol=0)
    assert model.attention_mask is None
    assert model.graph_metadata['attention_allowed_directed_edges'] == 16
    without = dict(p)
    without.pop('attention_graph')
    without.pop('attention_pooling')
    torch.manual_seed(31)
    implicit = neural._build_net(4, without)
    torch.manual_seed(31)
    explicit = neural._build_net(4, p)
    assert set(implicit.state_dict()) == set(explicit.state_dict())
    for key, value in implicit.state_dict().items():
        torch.testing.assert_close(value, explicit.state_dict()[key], rtol=0, atol=0)


def test_sparse_fit_outer_eval_cannot_change_training_or_epoch_selection():
    rng = np.random.default_rng(52)
    x = rng.normal(size=(48, 5))
    xe = rng.normal(size=(7, 5))
    y = np.column_stack([300 + 8*x[:, 3], 100 + 5*x[:, 1]])
    p = recipe(input_features=['b', 'a', 'c'])
    names = ['unused', 'a', 'other', 'b', 'c']
    a, ma = neural.fit_predict(p, x, y, xe, seed=33, feature_names=names)
    b, mb = neural.fit_predict(p, x, y, xe[::-1], seed=33, feature_names=names)
    _, mc = neural.fit_predict(p, x, y, xe*100, seed=33, feature_names=names)
    np.testing.assert_allclose(a[::-1], b, rtol=1e-6)
    assert ma['inner'] == mb['inner'] == mc['inner']
    np.testing.assert_array_equal(ma['train_predictions'], mc['train_predictions'])
    assert ma['actual_pair_indices'] == [[0, 1]]
    assert ma['attention_product_links'] == [{'token': 3, 'sources': [0, 1]}]
    assert ma['attention_allowed_directed_edges'] == 10


@pytest.mark.parametrize('changes', [
    {'attention_graph': 'bogus'}, {'attention_graph': True},
    {'pair_names': None}, {'pair_names': []},
    {'family': 'additive_neural', 'additive_attention': False},
    {'attention_pooling': 'post_norm'}, {'attention_pooling': 'bogus'},
    {'family': 'additive_neural', 'additive_attention': False, 'attention_graph': 'full'},
])
def test_invalid_attention_graph_recipes_rejected(changes):
    with pytest.raises(ValueError):
        neural.validate_recipe(recipe(**changes))


def test_internal_graph_cannot_connect_teacher_as_feature():
    p = prepared(family='residual_attention', teacher_kind='v16')
    p['_pair_indices'] = [(0, 3)]
    with pytest.raises(ValueError, match='original network features'):
        neural._build_net(6, p)


def test_token_readout_is_additive_between_disconnected_components():
    torch.manual_seed(190)
    p = prepared(family='additive_neural', additive_attention=True)
    model = neural._build_net(3, p).attention.double().eval()
    with torch.no_grad():
        model.head.weight.normal_()
        model.feature_weight.mul_(5.)
    x = torch.randn(3, 3, dtype=torch.float64)
    def mixed_difference(i, j):
        a, b, ab = x.clone(), x.clone(), x.clone()
        a[:, i] += 2
        b[:, j] += 3
        ab[:, i] += 2
        ab[:, j] += 3
        return model(ab) - model(a) - model(b) + model(x)
    torch.testing.assert_close(mixed_difference(0, 2), torch.zeros((3, 2), dtype=torch.float64), rtol=0, atol=1e-12)
    assert mixed_difference(0, 1).abs().max().item() > 1e-5


def test_full_graph_allows_token_norm_control():
    p = prepared(attention_graph='full')
    torch.manual_seed(21)
    model = neural._build_net(4, p).eval()
    with torch.no_grad():
        model.head.weight.normal_()
    x = torch.randn(3, 4)
    expected = model.head(model.norm(model.encode_tokens(x)).mean(dim=1)) + model.skip(x)
    torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
