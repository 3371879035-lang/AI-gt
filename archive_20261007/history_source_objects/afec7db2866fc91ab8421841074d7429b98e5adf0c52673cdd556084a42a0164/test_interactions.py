import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT=Path(__file__).parents[1]
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
d=load(ROOT/'distribution.py','r03_model')
old=load(ROOT.parent/'structural_dream_20260927_r02/distribution.py','r02_model')

def recipe(kind):
    return dict(backbone='additive',input_features=['a','b','c'],pair_names=[['a','b']],interaction_kind=kind,
                width=8,depth=2,epochs=8,min_epochs=3,patience=3,eval_every=1)
def data():
    rng=np.random.default_rng(17);x=rng.normal(size=(80,3));e=rng.normal(size=(9,3))
    y=np.exp(np.c_[5+.1*x[:,2],4+.1*x[:,0]+.1*np.sin(x[:,0]+x[:,1])])
    return x,y,e

def test_original_product_exact_fit_reproduction():
    x,y,e=data();p=recipe('product');a,ma=d.fit_predict(p,x,y,e,seed=22,feature_names=['a','b','c'])
    p.pop('interaction_kind');b,mb=old.fit_predict(p,x,y,e,seed=22,feature_names=['a','b','c'])
    np.testing.assert_array_equal(a,b)
    assert ma['fitted_state_sha256']==mb['fitted_state_sha256']

@pytest.mark.parametrize('kind',['product','product_augmented'])
def test_outer_features_never_change_fit_or_stopping(kind):
    x,y,e=data();a,ma=d.fit_predict(recipe(kind),x,y,e,seed=22,feature_names=['a','b','c'])
    b,mb=d.fit_predict(recipe(kind),x,y,np.vstack([e,e*30]),seed=22,feature_names=['a','b','c'])
    np.testing.assert_array_equal(a,b[:len(e)])
    assert ma['fitted_state_sha256']==mb['fitted_state_sha256'] and ma['inner']==mb['inner']
    assert not set(ma['inner_train_indices']) & set(ma['inner_stop_indices'])

@pytest.mark.parametrize('kind',['bivariate','pair_attention'])
def test_pair_is_local_and_distinguishes_equal_products(kind):
    _,y,_=data();p=d.validate_recipe(recipe(kind));m=d._model(3,y,[1],p,22)
    control=d._model(3,y,[1],d.validate_recipe(recipe('product')),22)
    for key in ('input_weight','input_bias'):
        torch.testing.assert_close(getattr(m.backbone,key),getattr(control.backbone,key),rtol=0,atol=0)
    x=torch.tensor([[1.,2.,0.],[2.,1.,0.],[1.,2.,99.]])
    a=m.backbone(x);b=control.backbone(x)
    torch.testing.assert_close(a[0,-1],a[2,-1],rtol=0,atol=0)
    torch.testing.assert_close(b[0,-1],b[1,-1],rtol=0,atol=0)
    assert not torch.allclose(a[0,-1],a[1,-1])
    loss=a[:,-1].square().sum();loss.backward()
    assert torch.isfinite(m.backbone.pair_weight.grad).all()
    if kind=='pair_attention':assert m.backbone.pair_scores.grad.abs().sum()>0

def test_reject_missing_pairs_and_unknown_kind():
    with pytest.raises(ValueError):d.validate_recipe(dict(recipe('bivariate'),pair_names=[]))
    with pytest.raises(ValueError):d.validate_recipe(recipe('unknown'))

def test_augmented_starts_exactly_as_product_but_can_learn_new_coordinates():
    x,y,_=data()
    a=d._model(3,y,[1],d.validate_recipe(recipe('product')),22)
    b=d._model(3,y,[1],d.validate_recipe(recipe('product_augmented')),22)
    tx=torch.tensor(x,dtype=torch.float32)
    torch.testing.assert_close(a.backbone(tx),b.backbone(tx),rtol=0,atol=0)
    torch.testing.assert_close(a(tx),b(tx),rtol=0,atol=0)
    b.backbone(tx)[:,-1].square().sum().backward()
    assert b.backbone.coordinate_weight.grad.abs().sum()>0
