import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

spec=importlib.util.spec_from_file_location('joint_under_test',Path(__file__).resolve().parents[1]/'joint.py')
joint=importlib.util.module_from_spec(spec)
spec.loader.exec_module(joint)


def small(**changes):
    p=dict(width=8,rank=3,max_epochs=5,min_epochs=2,patience=2,batch_size=16)
    p.update(changes)
    return p


def fixture():
    rng=np.random.default_rng(36)
    x=rng.normal(size=(64,5))
    y=np.column_stack([300+10*x[:,0]+5*x[:,1],100+4*x[:,0]+2*x[:,2]])
    return x,y,rng.normal(size=(9,5))


@pytest.mark.parametrize('architecture',['shared_private','separate'])
def test_eval_distribution_cannot_change_fit_or_inner_choice(architecture):
    x,y,xe=fixture()
    p=small(architecture=architecture)
    pred,a=joint.fit_predict(p,x,y,xe,seed=36)
    rev,b=joint.fit_predict(p,x,y,xe[::-1],seed=36)
    _,c=joint.fit_predict(p,x,y,xe*100,seed=36)
    np.testing.assert_allclose(pred[::-1],rev,rtol=1e-6)
    assert a['inner']==b['inner']==c['inner']
    np.testing.assert_array_equal(a['train_predictions'],c['train_predictions'])
    assert a['actual_epochs']==a['inner']['best_epochs']
    assert set(a['inner_train_indices']).isdisjoint(a['inner_stop_indices'])
    np.testing.assert_allclose(a['inner']['preprocessing_mean'],x[a['inner_train_indices']].mean(axis=0))
    assert np.isfinite(pred).all() and (pred>0).all()
    assert a['training_target_scope']=='both' and a['target_scope']=='iron'


def test_shared_representation_receives_gradients_from_each_target():
    torch.manual_seed(9)
    model=joint._build_net(5,joint.validate_recipe(small()))
    with torch.no_grad():
        for head in model.heads:
            head.weight.normal_()
    x=torch.randn(12,5)
    for target in (0,1):
        model.zero_grad(set_to_none=True)
        model(x)[:,target].square().mean().backward()
        assert sum(v.grad.abs().sum().item() for v in model.shared.parameters())>0
        assert any(v.grad is not None and v.grad.abs().max()>0 for v in model.private[target].parameters())
        assert all(v.grad is None or not torch.any(v.grad) for v in model.private[1-target].parameters())


def test_separate_fixed_epoch_iron_fit_independent_of_time_labels():
    torch.set_num_threads(1)
    x,y,xe=fixture()
    changed=y.copy()
    changed[:,1]=changed[::-1,1]+20*np.sin(np.arange(len(y)))
    p=joint.validate_recipe(small(architecture='separate'))
    a,ma=joint._stage(x,y,xe,p,16,fixed_epochs=4)
    b,mb=joint._stage(x,changed,xe,p,16,fixed_epochs=4)
    np.testing.assert_array_equal(a[:,0],b[:,0])
    np.testing.assert_array_equal(ma['train_predictions'][:,0],mb['train_predictions'][:,0])
    assert not np.allclose(a[:,1],b[:,1])
    # The public API intentionally selects one epoch using BOTH target losses;
    # this fixed-epoch guarantee is not an independent stopping guarantee.


def test_separate_parameter_update_cannot_change_other_forward_output():
    p=joint.validate_recipe(small(architecture='separate'))
    torch.manual_seed(81)
    model=joint._build_net(5,p)
    x=torch.randn(7,5)
    before=model(x).detach().clone()
    with torch.no_grad():
        for parameter in list(model.private[1].parameters())+list(model.heads[1].parameters()):
            parameter.add_(1.)
    after=model(x).detach()
    torch.testing.assert_close(before[:,0],after[:,0],rtol=0,atol=0)
    assert not torch.allclose(before[:,1],after[:,1])


def test_prespecified_parameter_budget_difference_is_reported_not_hidden():
    for d in (5,19,24):
        shared=joint._build_net(d,joint.validate_recipe(dict(architecture='shared_private',width=24,rank=8)))
        separate=joint._build_net(d,joint.validate_recipe(dict(architecture='separate',width=36,rank=8)))
        ns=sum(v.numel() for v in shared.parameters())
        ni=sum(v.numel() for v in separate.parameters())
        assert ns==72*d+706 and ni==72*d+682
        assert ns-ni==24


@pytest.mark.parametrize('changes',[
    {'unknown':1},{'architecture':'residual'},{'width':True},{'width':3},
    {'rank':9},{'target':'latent'},{'target_scope':'other'},
    {'inner_fraction':.8},{'lr':float('nan')},
])
def test_invalid_recipe_rejected(changes):
    with pytest.raises(ValueError):
        joint.validate_recipe(small(**changes))
