import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch

s=importlib.util.spec_from_file_location('r16',Path(__file__).with_name('neural.py'))
n=importlib.util.module_from_spec(s);s.loader.exec_module(n)

def sample():
    rng=np.random.default_rng(12);names=n.MAIN['input_features'];x=rng.normal(size=(70,len(names)))
    x[:,names.index('spout_no')]=np.tile([1.,2.],35)
    y=np.column_stack([500+3*x[:,0],130+2*x[:,1]])
    return x,y,names

def test_control_recipe_bound_and_unknown_rejected():
    assert n.validate_recipe({'mechanism':'control'})['main_recipe']==n.MAIN
    with pytest.raises(ValueError):n.validate_recipe({'mechanism':'bigger'})
    with pytest.raises(ValueError):n.validate_recipe({'main_recipe':{**n.MAIN,'epochs':1}})

def test_links_same_initial_value_and_gradient_positive():
    z=torch.zeros(1,requires_grad=True);median=torch.tensor([130.])
    output=n.softplus_link(z,median);output.sum().backward()
    torch.testing.assert_close(output,median)
    torch.testing.assert_close(z.grad,median)
    assert (n.softplus_link(torch.tensor([-25.,25.]),median)>0).all()

def test_group_gate_train_centering_unknown_fallback_and_relabel():
    train=np.array([1.,1.,1.,2.])
    a=n.group_gate(torch.tensor(train),1.,.75)
    assert abs(float(a.mean()))<1e-9
    assert float(n.group_gate(torch.tensor([3.]),1.,.75))==0

def test_zero_initialized_condition_reproduces_main_and_gradients_activate():
    x,y,names=sample();p=n.MAIN.copy();center=x.mean(0);scale=x.std(0)
    base=n.private_parent()._model(len(names),y,[1],p,5)
    model=n.wrap_model(base,'spout_channels',x,p)
    tx=torch.tensor((x-center)/scale,dtype=torch.float32)
    assert torch.equal(base(tx),model(tx))
    model(tx).sum().backward()
    assert model.delta_weight.grad is not None and torch.abs(model.delta_weight.grad).sum()>0
    assert model.delta_weight.numel()==6*p['width']

@pytest.mark.parametrize('mechanism',['control','softplus','spout_offset','spout_channels'])
def test_eval_perturbation_does_not_change_fit_state(mechanism,monkeypatch):
    # Shorten only the private stage implementation in this test, not the recipe.
    original=n.private_parent
    def tiny():
        m=original();stage=m._stage
        def shortened(x,y,cols,p,seed,**kw):
            p={**p,'epochs':2,'min_epochs':1,'eval_every':1}
            return stage(x,y,cols,p,seed,**kw)
        m._stage=shortened;return m
    monkeypatch.setattr(n,'private_parent',tiny)
    x,y,names=sample();pred,a=n.fit_predict({'mechanism':mechanism},x,y,x[:4],seed=5,feature_names=names)
    other=x[:4].copy();other[:,0]+=10
    _,b=n.fit_predict({'mechanism':mechanism},x,y,other,seed=5,feature_names=names)
    assert a['fitted_state_sha256']==b['fitted_state_sha256']
    assert a['inner']==b['inner'] and pred.shape==(4,2) and np.all(pred>0)
