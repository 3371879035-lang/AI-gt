"""Training-only midpoint constraint and exact zero-control tests."""
from pathlib import Path
import importlib.util

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent


def load(path, name):
    assert path.exists(), 'New local interpolation consistency module is missing'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def current():
    return load(HERE / 'attention_routing_consistency.py', 'v8_attention_consistency_test')


def parent():
    return load(HERE.parent / 'structural_dream_20260927_r24_relation_control/relations.py', 'r24_parent_consistency_test')


def recipe(weight=1):
    return dict(epochs=4, min_epochs=4, patience=10, eval_every=1, width=4, depth=1,
                batch_size=16, backbone='additive', input_features=['a', 'b', 'c', 'spout_no'],
                pair_names=[['a', 'b'], ['b', 'c'], ['c', 'spout_no']],
                interaction_kind='product_augmented', relation_mode='vector_attention',
                relation_pair_count=3, routing_consistency_weight=weight)


def data():
    rng = np.random.default_rng(120)
    x = rng.normal(size=(40, 4)); x[:, 3] = np.arange(40) % 2
    y = np.column_stack([60. + x[:, 0], 80. + 7. * x[:, 0] + 2. * x[:, 1] ** 2])
    return x, y, x[:5] + [0.1, 0.2, 0.3, 0.]


def test_neighbor_excludes_self_respects_spout_and_singletons():
    m = current()
    x = np.array([[0., 1.], [2., 1.], [6., 1.], [.1, 2.], [.2, 2.], [9., 3.]])
    found = m.fit_neighbors(x, 1)
    np.testing.assert_array_equal(found['index'], [1, 0, 1, 4, 3, -1])
    np.testing.assert_array_equal(found['center'], x.mean(0))
    np.testing.assert_array_equal(found['scale'], x.std(0))
    repeated = np.array([[1., 0.], [1., 0.], [1., 0.]])
    np.testing.assert_array_equal(m.fit_neighbors(repeated, 1)['index'], [1, 0, 0])


def test_js_gradient_uses_midpoint_routing_not_detached_endpoint_distributions():
    m = current()
    middle = torch.tensor([[[[.7,.2,.1]]]], requires_grad=True)
    left = torch.tensor([[[[.1,.3,.6]]]], requires_grad=True)
    right = torch.tensor([[[[.3,.5,.2]]]], requires_grad=True)
    penalty = m.routing_js_penalty(middle, left, right)
    target=np.array([.2,.4,.4]);mid=np.array([.7,.2,.1]);mixture=(target+mid)/2
    expected=.5*np.sum(mid*np.log(mid/mixture)+target*np.log(target/mixture))
    assert penalty.item()==pytest.approx(expected,abs=1e-7)
    assert 0 <= penalty.item() <= np.log(2)
    penalty.backward()
    assert middle.grad.abs().sum() > 0
    assert left.grad is None and right.grad is None


def test_routing_matches_existing_mha_weights_without_changing_architecture():
    m,old=current(),parent();x,y,_=data();p=m.validate_recipe(recipe(1))
    network=m._model(4,y,[1],p,91);parent_p={k:v for k,v in p.items() if k!='routing_consistency_weight'}
    original=old._model(4,y,[1],parent_p,91)
    assert {k:tuple(v.shape) for k,v in network.state_dict().items()}=={k:tuple(v.shape) for k,v in original.state_dict().items()}
    for key,value in network.state_dict().items():assert torch.equal(value,original.state_dict()[key])
    attention=network.backbone.relation_attention;tokens=torch.randn(5,3,p['width'])
    probabilities=m.routing_probabilities(attention,tokens)
    _,reference=attention(tokens,tokens,tokens,need_weights=True,average_attn_weights=False)
    torch.testing.assert_close(probabilities,reference,rtol=1e-6,atol=1e-7)
    assert probabilities.shape==(5,1,3,3)
    torch.testing.assert_close(probabilities.sum(-1),torch.ones(5,1,3))
    values=torch.tensor(x,dtype=torch.float32)
    torch.testing.assert_close(network(values),original(values),rtol=0,atol=0)


def test_routing_penalty_reaches_qk_without_imposing_output_head_curvature():
    m=current();x,y,_=data();p=m.validate_recipe(recipe(1));network=m._model(4,y,[1],p,91)
    a=torch.tensor(x[:10],dtype=torch.float32);b=torch.tensor(x[10:20],dtype=torch.float32)
    left=network.backbone.routing(a);right=network.backbone.routing(b);mid=network.backbone.routing((a+b)/2)
    loss=m.routing_js_penalty(mid,left,right);loss.backward()
    gradients=network.backbone.relation_attention.in_proj_weight.grad;w=p['width']
    assert gradients[:2*w].abs().sum()>0
    assert gradients[2*w:].abs().sum()==0
    assert network.median_head.weight.grad is None
    assert network.backbone.relation_attention.out_proj.weight.grad is None
    assert not hasattr(m,'curvature_penalty')


def test_invalid_routing_distributions_are_rejected():
    m=current();p=torch.tensor([[[[.2,.3,.5]]]])
    with pytest.raises(ValueError,match='probabilit'):m.routing_js_penalty(p*2,p,p)


@pytest.mark.parametrize('explicit', [False, True])
def test_zero_control_exactly_reproduces_parent_without_rng_drift(explicit):
    m, old = current(), parent(); x, y, q = data()
    p = recipe(0); old_p = {k: v for k, v in p.items() if k != 'routing_consistency_weight'}
    if not explicit: p.pop('routing_consistency_weight')
    a, ma = m.fit_predict(p, x, y, q, seed=91, feature_names=['a', 'b', 'c', 'spout_no'])
    b, mb = old.fit_predict(old_p, x, y, q, seed=91, feature_names=['a', 'b', 'c', 'spout_no'])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ma['train_predictions'], mb['train_predictions'])
    for key in ('fitted_state_sha256', 'curve', 'preprocessing_mean', 'preprocessing_scale', 'selected_epochs'):
        assert ma[key] == mb[key]
        assert ma['inner'][key] == mb['inner'][key]
    assert ma['routing_consistency_weight'] == 0 and ma['routing_consistency_active'] is False


def test_inner_stop_cannot_affect_training_neighbors_or_transform():
    m = current(); x, y, q = data(); p = m.validate_recipe(recipe())
    infer_a, a = m._stage(x[:30], y[:30], [1], p, 91, stop_x=x[30:], stop_y=y[30:])
    changed = x[30:].copy(); changed[:, :3] += 1e5; changed[:, 3] = 999
    infer_b, b = m._stage(x[:30], y[:30], [1], p, 91, stop_x=changed, stop_y=y[30:] + 100.)
    for key in ('neighbor_indices', 'neighbor_fit_sha256', 'preprocessing_mean', 'preprocessing_scale', 'fitted_state_sha256'):
        assert a[key] == b[key]
    assert a['neighbor_fit_rows'] == 30
    np.testing.assert_array_equal(infer_a(q), infer_b(q))


def test_query_batch_invariance_and_inner_fit_only_neighbors():
    m = current(); x, y, q = data(); p = recipe()
    names = ['a', 'b', 'c', 'spout_no']
    a, ma = m.fit_predict(p, x, y, q, 91, names)
    b, mb = m.fit_predict(p, x, y, np.vstack([q, np.full((3, 4), 1e4)]), 91, names)
    np.testing.assert_array_equal(a, b[:len(q)])
    np.testing.assert_array_equal(ma['train_predictions'], mb['train_predictions'])
    assert ma['fitted_state_sha256'] == mb['fitted_state_sha256']
    inner_ids = np.asarray(ma['inner_train_indices'])
    neighbors = np.asarray(ma['inner']['neighbor_indices'])
    assert len(neighbors) == len(inner_ids) == 32
    assert set(inner_ids).isdisjoint(ma['inner_stop_indices'])
    valid = neighbors >= 0
    assert np.all(neighbors[valid] != np.flatnonzero(valid))
    np.testing.assert_array_equal(x[inner_ids[valid], 3], x[inner_ids[neighbors[valid]], 3])
    assert ma['neighbor_fit_rows'] == 40
    assert ma['routing_consistency_active'] is True
    assert ma['actual_fit_count']==2
    assert ma['actual_fit_count_is_lower_bound'] is False
    assert ma['synthetic_midpoints_are_labeled_data'] is False
    assert any(row['train_routing_consistency_penalty'] > 0 for row in ma['inner']['curve'][1:])
    assert all('train_total_objective' in row for row in ma['inner']['curve'])
    with pytest.raises(TypeError): m.fit_predict(p, x, y, q, y_eval=y[:len(q)])


@pytest.mark.parametrize('weight', [-1, 0.2, float('nan'), True])
def test_only_frozen_zero_or_one_routing_consistency_weight_allowed(weight):
    with pytest.raises(ValueError): current().validate_recipe(recipe(weight))


def test_active_constraint_requires_spout_and_attention():
    m = current(); p = recipe(); p['input_features'] = ['a', 'b', 'c', 'd']
    p['pair_names'] = [['a', 'b'], ['b', 'c'], ['c', 'd']]
    with pytest.raises(ValueError, match='spout'): m.validate_recipe(p)
    p = recipe(); p['relation_mode'] = 'global_attention'
    with pytest.raises(ValueError, match='Attention|attention'): m.validate_recipe(p)


def test_enabled_constraint_rejects_no_eligible_neighbor():
    m = current(); x, y, _ = data(); x[:, 3] = np.arange(len(x))
    with pytest.raises(ValueError, match='neighbor'):
        m._stage(x, y, [1], m.validate_recipe(recipe()), 91, epochs=1)
