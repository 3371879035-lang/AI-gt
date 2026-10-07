import importlib.util
from pathlib import Path
import numpy as np
import pytest

def load_module():
    path=Path(__file__).with_name('max_affine.py')
    assert path.is_file(), 'max-affine implementation is absent'
    spec=importlib.util.spec_from_file_location('r23_max_affine_test',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def arrays():
    rng=np.random.default_rng(91);x=rng.normal(size=(40,3))
    y=np.exp(np.column_stack([3+.3*x[:,0]-.2*x[:,1],4+.2*x[:,2]+.15*x[:,1]]))
    return x,y,x[:5]+.1

def tiny(**kw):return dict(epochs=4,min_epochs=2,patience=3,eval_every=1,batch_size=64,**kw)

def test_max_affine_contains_linear_and_one_piece_is_affine():
    m=load_module()
    import torch
    model=m._model(3,np.array([20.,50.]),8,91)
    with torch.no_grad():
        model.a.weight.zero_();model.a.bias.zero_();model.b.weight.zero_();model.b.bias.zero_()
        model.linear.weight.copy_(torch.tensor([[.1,.2,.3],[-.2,.5,.1]]));model.linear.bias.zero_()
    x=torch.tensor([[1.,2.,3.],[-2.,0.,4.]])
    assert torch.allclose(model.log_forward(x),torch.log(torch.tensor([20.,50.]))+model.linear(x))
    one=m._model(3,np.array([20.,50.]),1,92)
    assert torch.allclose(one.log_forward(x)+one.log_forward(-x),2*one.log_forward(torch.zeros_like(x)),atol=1e-6)

def test_query_change_and_batch_composition_cannot_change_fit():
    m=load_module()
    x,y,q=arrays();p,meta=m.fit_predict(tiny(),x,y,q,seed=91)
    extended=np.vstack([q,np.full((2,3),1e5)])
    p2,meta2=m.fit_predict(tiny(),x,y,extended,seed=91)
    assert np.allclose(p,p2[:len(q)],rtol=1e-6,atol=1e-6)
    assert meta['fitted_state_sha256']==meta2['fitted_state_sha256']
    assert meta['inner']==meta2['inner']
    assert np.isfinite(p2).all() and (p2>0).all()

def test_inner_scaling_and_median_use_fit_rows_only():
    m=load_module()
    x,y,q=arrays();_,meta=m.fit_predict(tiny(),x,y,q,seed=91)
    tr=np.asarray(meta['inner_train_indices']);va=np.asarray(meta['inner_stop_indices'])
    assert set(tr).isdisjoint(va) and sorted([*tr,*va])==list(range(len(x)))
    assert np.allclose(meta['inner']['preprocessing_mean'],x[tr].mean(0))
    assert np.allclose(meta['inner']['target_median'],np.median(y[tr],axis=0))
    assert meta['actual_epochs']==meta['inner']['selected_epochs']==meta['selected_epochs']
    assert len(meta['inner']['curve'])>=2

def test_both_targets_and_features_participate():
    m=load_module()
    x,y,q=arrays();p,meta=m.fit_predict(tiny(),x,y,q,seed=91)
    altered=y.copy();altered[:,0]*=2
    p2,_=m.fit_predict(tiny(),x,altered,q,seed=91)
    # Hard max and MAE are nonsmooth at ties; test target participation, not
    # exact floating-point equivariance under a target unit transformation.
    assert np.allclose(p2[:,0],p[:,0]*2,rtol=.02)
    assert np.allclose(p2[:,1],p[:,1],rtol=1e-5)
    altered=y.copy();altered[:,1]*=3
    p3,_=m.fit_predict(tiny(),x,altered,q,seed=91)
    assert np.allclose(p3[:,1],p[:,1]*3,rtol=.02)
    assert np.allclose(p3[:,0],p[:,0],rtol=1e-5)
    x2=x.copy();x2[:,2]*=-1
    _,meta2=m.fit_predict(tiny(),x2,y,q,seed=91)
    assert meta2['training_data_sha256']!=meta['training_data_sha256']
    assert meta2['fitted_state_sha256']!=meta['fitted_state_sha256']

def test_no_outer_label_api_and_forbidden_features():
    m=load_module()
    x,y,q=arrays()
    with pytest.raises(TypeError):m.fit_predict(tiny(),x,y,q,y_eval=y[:5])
    with pytest.raises(ValueError):m.fit_predict(tiny(),x,y,q,feature_names=['a','tap_iron','c'])
    with pytest.raises(ValueError):m.fit_predict(dict(tiny(),teacher='old'),x,y,q)
    with pytest.raises(ValueError):m.fit_predict(dict(tiny(),pieces=True),x,y,q)
