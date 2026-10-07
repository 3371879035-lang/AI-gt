import importlib.util
from pathlib import Path
import numpy as np
import torch

def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

HERE=Path(__file__).resolve().parent
child=load('r18',HERE/'neural.py')
parent=load('r17',HERE.parent/'structural_dream_20260927_r17_roots/neural.py')

def test_initial_affine_preserves_parent_and_slopes_receive_gradient():
    recipe=dict(family='soft_tree',shared=False)
    a=parent.tree_model(5,parent.validate_recipe(recipe),123,np.zeros((6,2)))
    b=child.tree_model(5,child.validate_recipe({**recipe,'leaf_affine':True}),123,np.zeros((6,2)))
    x=torch.randn(20,5)
    torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
    b(x).sum().backward()
    assert b.slopes.grad is not None and float(b.slopes.grad.abs().sum())>0

def test_no_affine_exact_parent_fit_and_eval_boundary():
    rng=np.random.default_rng(11);x=rng.normal(size=(60,5));y=np.exp([6.,4.]+x[:,:2]*.1)
    recipe=dict(family='soft_tree',shared=False,epochs=2,min_epochs=1,eval_every=1)
    a,am=parent.fit_predict(recipe,x,y,x[:5],seed=123)
    b,bm=child.fit_predict(recipe,x,y,x[:5],seed=123)
    np.testing.assert_array_equal(a,b)
    assert am['fitted_state_sha256']==bm['fitted_state_sha256']
    _,m1=child.fit_predict({**recipe,'leaf_affine':True},x,y,x[:5],seed=123)
    _,m2=child.fit_predict({**recipe,'leaf_affine':True},x,y,x[:5]+2,seed=123)
    assert m1['fitted_state_sha256']==m2['fitted_state_sha256']
