import importlib.util
from pathlib import Path
import numpy as np
import pytest
spec=importlib.util.spec_from_file_location('crossfit_test',Path(__file__).with_name('neural.py'))
n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n)


def recipe():
    import json
    p=json.loads((Path(__file__).parent.parent/'structural_dream_20260927_r06_exact/CANDIDATES.json').read_text('utf8'))[1]['recipe']
    p.update(anchor_mode='crossfit',residual_arch='attention',residual_max_epochs=2,residual_min_epochs=1,residual_patience=1)
    p['main_recipe'].update(epochs=2,min_epochs=1,patience=1,eval_every=1)
    return n.validate_recipe(p)


def data():
    r=np.random.default_rng(7)
    x=r.normal(size=(90,10));y=np.exp(r.normal(4,.1,size=(90,2)))
    return x,y,x[:4].copy()


def test_crossfit_anchor_never_uses_held_label(monkeypatch):
    x,y,_=data(); p=recipe()
    def fake(x,y,p,seed,ids):
        pred=float(y[:,1].mean())
        meta=dict(main_training_indices=ids.tolist(), main_selection_train_indices=ids[:-1].tolist(),
            main_selection_stop_indices=ids[-1:].tolist(), selected_epochs=1,fitted_state_sha256='stub')
        return None,lambda z: np.full((len(z),1),pred),None,None,meta
    monkeypatch.setattr(n,'_fit_main',fake)
    a,contracts=n._crossfit_anchor(x,y,p,3,np.arange(len(x)))
    held=contracts[0]['held_indices']; changed=y.copy();changed[held,1]*=20
    b,_=n._crossfit_anchor(x,changed,p,3,np.arange(len(x)))
    np.testing.assert_array_equal(a[held],b[held])
    assert sorted(i for f in contracts for i in f['held_indices'])==list(range(len(x)))
    for f in contracts:
        assert not set(f['fit_indices']) & set(f['held_indices'])


def test_real_fit_nested_boundaries_and_eval_batch_invariance():
    x,y,xe=data();p=recipe();names=p['main_recipe']['input_features']
    a,m=n.fit_predict(p,x,y,xe,seed=8,feature_names=names)
    b,m2=n.fit_predict(p,x,y,np.concatenate([xe,np.ones_like(xe)*100]),seed=8,feature_names=names)
    np.testing.assert_array_equal(a,b[:len(xe)])
    assert m['main_state_before']==m['main_state_after']
    assert m['residual_state_sha256']==m2['residual_state_sha256']
    stop=set(m['inner_stop_indices'])
    for f in m['inner']['crossfit_contract']:
        assert not stop.intersection(f['fit_indices']+f['held_indices'])
        assert not set(f['held_indices']).intersection(f['main_selection_stop_indices'])


def test_in_sample_control_matches_previous_source_exactly():
    x,y,xe=data();p=recipe();p['anchor_mode']='in_sample'
    path=Path(__file__).parent.parent/'structural_dream_20260927_r06_exact/neural.py'
    spec=importlib.util.spec_from_file_location('old_exact',path);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    oldp={k:v for k,v in p.items() if k in old.DEFAULTS}
    a,_=n.fit_predict(p,x,y,xe,seed=8,feature_names=p['main_recipe']['input_features'])
    b,_=old.fit_predict(oldp,x,y,xe,seed=8,feature_names=p['main_recipe']['input_features'])
    np.testing.assert_array_equal(a,b)


def test_affine_zero_init_and_small_capacity():
    import torch
    p=recipe();p['residual_arch']='affine'
    model=n._attention(10,p,8)
    assert sum(v.numel() for v in model.parameters())==11
    assert torch.equal(model(torch.randn(5,10)),torch.zeros(5,1))


def test_invalid_crossfit_protocol_rejected():
    p=recipe();p['crossfit_folds']=1
    with pytest.raises(ValueError): n.validate_recipe(p)
