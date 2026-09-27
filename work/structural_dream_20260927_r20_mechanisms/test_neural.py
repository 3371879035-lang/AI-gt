import importlib.util
from pathlib import Path
import numpy as np
import pytest

HERE=Path(__file__).resolve().parent
def module():
    s=importlib.util.spec_from_file_location('r20_test_model',HERE/'neural.py')
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def test_triad_anchoring_initialization_and_learning():
    import torch
    m=module();t=m.make_triad([0,1,2],rank=8,seed=123)
    x=torch.randn(20,3)
    assert torch.equal(t(x),torch.zeros(20,1))
    t(x).sum().backward()
    assert t.readout.grad.abs().sum()>0
    with torch.no_grad():t.readout.fill_(.2)
    for j in range(3):
        z=x.clone();z[:,j]=0
        assert torch.equal(t(z),torch.zeros(20,1))

def test_disabled_triad_exact_fit_and_eval_independence():
    m=module();rng=np.random.default_rng(45)
    x=rng.normal(size=(50,3));y=np.exp(rng.normal(size=(50,2))*.1+4)
    names=['upper_press_diff','lower_press_diff','coke_rate']
    recipe=dict(family='distribution_neural',target_scope='time',backbone='additive',
        input_features=names,pair_names=[names[:2]],interaction_kind='product_augmented',
        width=4,depth=1,epochs=3,min_epochs=1,patience=2,eval_every=1)
    p,a=m.fit_predict(dict(family='triad_product',enabled=False,base_recipe=recipe),x,y,x[:6],7,names)
    q,b=m.product.fit_predict(recipe,x,y,x[:6],7,names)
    assert np.array_equal(p,q)
    p,a=m.fit_predict(dict(family='triad_product',enabled=True,base_recipe=recipe),x,y,x[:6],7,names)
    q,b=m.fit_predict(dict(family='triad_product',enabled=True,base_recipe=recipe),x,y,x[:6][::-1]*2,7,names)
    assert a['fitted_state_sha256']==b['fitted_state_sha256']
    assert np.array_equal(a['train_predictions'],b['train_predictions'])

def test_inverse_median_linear_gaussian_and_batch_order():
    m=module();rng=np.random.default_rng(92)
    y=np.exp(rng.normal(size=(180,2))*.1+4)
    x=np.log(y)@np.array([[1.,2.,-.5],[.3,-1.,2.]])+rng.normal(size=(180,3))*.15
    model=m.roots.Inverse(1).fit(x,y)
    pred,meta=m.posterior_median(model,x[:7],grid_size=161)
    exact,_=model.predict(x[:7])
    assert np.max(np.abs(np.log(pred/exact)))<.012
    rev,_=m.posterior_median(model,x[:7][::-1],grid_size=161)
    assert np.allclose(rev[::-1],pred,atol=1e-10)
    assert meta['normalization_error']<1e-12
    assert meta['max_boundary_mass']<.01

def test_recipe_rejects_invalid_scope_and_hidden_fields():
    m=module()
    with pytest.raises(ValueError):m.validate_recipe(dict(family='triad_product',target_scope='both'))
    with pytest.raises(ValueError):m.validate_recipe(dict(family='inverse_median',test_labels=True))
    assert m.validate_recipe(dict(family='oof5_iron'))['target_scope']=='iron'
