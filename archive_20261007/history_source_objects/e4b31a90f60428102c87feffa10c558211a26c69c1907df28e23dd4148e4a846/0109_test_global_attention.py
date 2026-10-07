from pathlib import Path
import importlib.util
import numpy as np
import pytest
import torch

HERE=Path(__file__).resolve().parent

def load(path,name):
    assert path.exists(), 'R24 global routing implementation absent'
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def current():return load(HERE/'relations.py','r24_test')
def previous():return load(HERE.parent/'structural_dream_20260927_r23_relations/relations.py','r23_reference')

def recipe(mode):
    return dict(relation_mode=mode,relation_pair_count=0 if mode=='scalar' else 3,
        epochs=3,min_epochs=1,patience=2,eval_every=1,width=4,depth=1,batch_size=16,
        backbone='additive',input_features=['a','b','c','d'],
        pair_names=[['a','b'],['b','c'],['c','d']],interaction_kind='product_augmented')

def data():
    rng=np.random.default_rng(3);x=rng.normal(size=(40,4))
    y=np.exp(rng.normal(size=(40,2))*.1+4)
    return x,y,x[:4]+.2

def test_global_weights_are_sample_independent_values_still_change_and_gradients_flow():
    m=current();torch.manual_seed(34)
    attention=torch.nn.MultiheadAttention(4,1,batch_first=True)
    logits=torch.nn.Parameter(torch.zeros(3,3));tokens=torch.randn(5,3,4,requires_grad=True)
    out,weights=m.global_relation_attention(tokens,attention,logits)
    changed,other=m.global_relation_attention(tokens+torch.randn_like(tokens),attention,logits)
    assert torch.equal(weights,other)
    assert torch.equal(weights[0],weights[-1])
    assert torch.allclose(weights.sum(-1),torch.ones(5,3))
    assert not torch.allclose(out,changed)
    out.square().sum().backward()
    assert logits.grad is not None and logits.grad.abs().sum()>0
    assert tokens.grad is not None and tokens.grad.abs().sum()>0
    assert attention.in_proj_weight.grad[-4:].abs().sum()>0
    assert attention.in_proj_weight.grad[:8].abs().sum()==0
    assert attention.out_proj.weight.grad.abs().sum()>0

def test_shared_parameters_initialize_identically_to_sample_attention():
    m=current();x,y,_=data()
    sample=m._model(4,y,[1],m.validate_recipe(recipe('vector_attention')),91)
    shared=m._model(4,y,[1],m.validate_recipe(recipe('global_attention')),91)
    for name,value in sample.state_dict().items():
        assert torch.equal(value,shared.state_dict()[name]),name
    assert torch.equal(shared.backbone.global_relation_logits,torch.zeros(3,3))

@pytest.mark.parametrize('mode',['scalar','vector_attention'])
def test_frozen_r23_modes_remain_exact(mode):
    m=current();old=previous();x,y,q=data();p=recipe(mode)
    a,ma=m.fit_predict(p,x,y,q,91,['a','b','c','d'])
    b,mb=old.fit_predict(p,x,y,q,91,['a','b','c','d'])
    assert np.array_equal(a,b)
    assert np.array_equal(ma['train_predictions'],mb['train_predictions'])
    assert ma['fitted_state_sha256']==mb['fitted_state_sha256']

def test_global_fit_uses_training_only_and_query_batching_cannot_change_output():
    m=current();x,y,q=data();p=recipe('global_attention')
    a,ma=m.fit_predict(p,x,y,q,91,['a','b','c','d'])
    b,mb=m.fit_predict(p,x,y,np.vstack([q,np.full((3,4),20.)]),91,['a','b','c','d'])
    assert np.array_equal(a,b[:len(q)])
    assert ma['fitted_state_sha256']==mb['fitted_state_sha256']
    assert np.array_equal(ma['train_predictions'],mb['train_predictions'])
    assert np.isfinite(b).all() and (b>0).all()
    with pytest.raises(TypeError):m.fit_predict(p,x,y,q,y_eval=y[:len(q)])

def test_global_mode_requires_three_explicit_relation_pairs():
    m=current();p=recipe('global_attention');p['relation_pair_count']=2
    with pytest.raises(ValueError):m.validate_recipe(p)
