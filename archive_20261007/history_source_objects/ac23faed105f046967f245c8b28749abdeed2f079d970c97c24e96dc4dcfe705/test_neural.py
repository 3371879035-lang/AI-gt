import importlib.util
from pathlib import Path
import numpy as np
import pytest

s=importlib.util.spec_from_file_location('r17',Path(__file__).with_name('neural.py'))
n=importlib.util.module_from_spec(s);s.loader.exec_module(n)

def data():
    r=np.random.default_rng(34);x=r.normal(size=(70,5))
    y=np.exp(np.array([6.,4.])+x[:,:2]*.12+.02*r.normal(size=(70,2)))
    return x,y

def test_quadratic_jacobian():
    z=np.array([[.4,-.7],[1.,2.]])
    b,j=n.basis(z,2)
    for k in range(2):
        v=np.zeros_like(z);v[:,k]=1e-6
        numerical=(n.basis(z+v,2)[0]-n.basis(z-v,2)[0])/2e-6
        np.testing.assert_allclose(j[:,:,k],numerical,atol=1e-8)

def test_inverse_linear_matches_analytic_posterior_and_order():
    x,y=data();m=n.Inverse(1).fit(x,y)
    z,diag=m.solve(x[:7]);a=m.coef[1:]
    target=(x[:7]-m.xcenter)/m.xscale-m.coef[0]
    expected=np.linalg.solve(a@m.precision@a.T+m.prior_precision,(target@m.precision@a.T).T).T
    np.testing.assert_allclose(z,expected,atol=1e-10)
    np.testing.assert_allclose(m.predict(x[:7])[0][::-1],m.predict(x[:7][::-1])[0],atol=1e-10)

def test_inverse_quadratic_descent_and_eval_state():
    x,y=data();m=n.Inverse(2).fit(x,y);h=m.state_hash()
    _,a=m.solve(x[:8]);_,b=m.predict(x[:8]+2)
    assert a['max_objective_increase']<=1e-9
    assert m.state_hash()==h

@pytest.mark.parametrize('shared',[True,False])
def test_tree_routes_normalize_and_zero_leaves_equal_linear(shared):
    import torch
    p=n.validate_recipe({'family':'soft_tree','shared':shared,'epochs':2,'min_epochs':1,'eval_every':1})
    model=n.tree_model(5,p,123,np.zeros((6,2)))
    x=torch.randn(9,5);route=model.routes(x)
    torch.testing.assert_close(route.sum(-1),torch.ones_like(route.sum(-1)))
    torch.testing.assert_close(model(x),model.skip(x))
    model(x).sum().backward()
    assert model.leaves.grad is not None and float(model.leaves.grad.abs().sum())>0

@pytest.mark.parametrize('family',['soft_tree','inverse'])
def test_fit_boundary_and_positive_outputs(family):
    x,y=data();p={'family':family,'epochs':2,'min_epochs':1,'eval_every':1}
    pred,a=n.fit_predict(p,x,y,x[:6],seed=123,feature_names=list('abcde'))
    _,b=n.fit_predict(p,x,y,x[:6]+3,seed=123,feature_names=list('abcde'))
    assert pred.shape==(6,2) and np.isfinite(pred).all() and (pred>0).all()
    assert a['fitted_state_sha256']==b['fitted_state_sha256']
    assert a.get('selected_epochs')==b.get('selected_epochs')
    assert a['training_data_sha256']==b['training_data_sha256']
    with pytest.raises(ValueError):n.fit_predict(p,x,y[:4],x[:6])

def test_bad_recipe_rejected():
    for p in ({'family':'old_residual'},{'target_scope':'time'},{'degree':3},{'extra':True}):
        with pytest.raises(ValueError):n.validate_recipe(p)

def test_direct_dual_deployment_does_not_freeze_iron_or_force_blend():
    spec=importlib.util.spec_from_file_location('r17research',Path(__file__).with_name('research.py'))
    r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    raw=np.array([[400.,110.],[420.,100.]])
    base=np.array([[500.,120.],[510.,130.]])
    actual=r.deploy(raw,base,base,'both')
    np.testing.assert_array_equal(actual,raw)
    np.testing.assert_array_equal(base,np.array([[500.,120.],[510.,130.]]))
