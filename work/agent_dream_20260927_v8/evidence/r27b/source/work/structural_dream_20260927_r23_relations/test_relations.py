from pathlib import Path
import importlib.util
import numpy as np
import pytest

HERE=Path(__file__).resolve().parent
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def test_relation_tokens_keep_factor_identity():
    import torch
    m=load('r23',HERE/'relations.py')
    a=torch.tensor([[1.,4.],[2.,2.]])
    tokens=m.pair_coordinates(a,[(0,1)])
    assert tokens.shape==(2,1,4)
    assert tokens[0,0,2]==tokens[1,0,2]
    assert not torch.equal(tokens[0],tokens[1])

@pytest.mark.parametrize('mode',['vector_sum','vector_attention'])
def test_query_independence_and_attention_parameters(mode):
    m=load('r23',HERE/'relations.py');rng=np.random.default_rng(7)
    x=rng.normal(size=(40,4));y=np.exp(rng.normal(size=(40,2))*.1+4)
    p=dict(relation_mode=mode,epochs=4,min_epochs=2,patience=2,eval_every=1,width=4,depth=1,
        backbone='additive',input_features=['a','b','c','d'],pair_names=[['a','b'],['c','d']],
        interaction_kind='product_augmented',relation_pair_count=2,batch_size=16)
    pred,meta=m.fit_predict(p,x,y,x[:3],23,['a','b','c','d'])
    _,other=m.fit_predict(p,x,y,x[:3]+40,23,['a','b','c','d'])
    assert meta['fitted_state_sha256']==other['fitted_state_sha256']
    np.testing.assert_array_equal(meta['train_predictions'],other['train_predictions'])
    assert np.isfinite(pred).all() and (pred>0).all()

def test_scalar_control_exact_parent():
    m=load('r23',HERE/'relations.py');old=load('old',HERE.parent/'structural_dream_20260927_r03_confirm/distribution.py')
    rng=np.random.default_rng(3);x=rng.normal(size=(40,3));y=np.exp(rng.normal(size=(40,2))*.1+4)
    p=dict(epochs=4,min_epochs=2,patience=2,eval_every=1,width=4,depth=1,batch_size=16)
    a,ma=m.fit_predict(p,x,y,x[:2],7,['a','b','c']);b,mb=old.fit_predict(p,x,y,x[:2],7,['a','b','c'])
    np.testing.assert_array_equal(a,b);assert ma['fitted_state_sha256']==mb['fitted_state_sha256']

def test_unknown_and_missing_pair_configuration_rejected():
    m=load('r23',HERE/'relations.py')
    with pytest.raises(ValueError):m.validate_recipe(dict(relation_mode='vector_attention'))
    with pytest.raises(ValueError):m.validate_recipe(dict(relation_mode='mystery'))
