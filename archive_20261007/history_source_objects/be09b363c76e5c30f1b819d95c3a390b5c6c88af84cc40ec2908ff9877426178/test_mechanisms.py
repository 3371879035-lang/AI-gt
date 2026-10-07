import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT=Path(__file__).parents[1]
def load(n):
    sp=importlib.util.spec_from_file_location('r02_'+n,ROOT/(n+'.py'));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
d=load('distribution');p=load('paired')

def sample():
    rng=np.random.default_rng(14);x=rng.normal(size=(75,3));y=np.exp(np.c_[5+.1*x[:,0],4+.1*x[:,1]+.03*x[:,0]*x[:,2]])
    return x,y,rng.normal(size=(11,3))

def quantile(mode):
    return dict(backbone='additive',input_features=['a','b','c'],pair_names=[['a','c']],width=8,depth=2,
                epochs=8,min_epochs=3,patience=3,eval_every=1,mode=mode)

def test_additive_auxiliary_median_initialization_matches():
    x,y,_=sample();a=d._model(3,y,[1],d.validate_recipe(quantile('median_mae')),9)
    b=d._model(3,y,[1],d.validate_recipe(quantile('auxiliary_quantiles')),9)
    for key,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[key],rtol=0,atol=0)
    out=b(torch.tensor(x,dtype=torch.float32)).detach().numpy()
    assert np.all(out[:,:,0]<=out[:,:,1]) and np.all(out[:,:,1]<=out[:,:,2])

def test_additive_eval_invariance_and_non_crossing():
    x,y,e=sample();r=quantile('auxiliary_quantiles')
    a,ma=d.fit_predict(r,x,y,e,seed=14,feature_names=['a','b','c'])
    b,mb=d.fit_predict(r,x,y,np.vstack([e,e*7]),seed=14,feature_names=['a','b','c'])
    np.testing.assert_array_equal(a,b[:len(e)])
    assert ma['fitted_state_sha256']==mb['fitted_state_sha256']
    q=ma['eval_quantiles'][:,1]
    assert np.all(q[:,0]<=q[:,1]) and np.all(q[:,1]<=q[:,2])
    assert ma['inner']==mb['inner']

def test_feature_projection_and_unknowns():
    x,y,e=sample()
    r=quantile('median_mae');a,m=d.fit_predict(r,x,y,e,seed=14,feature_names=['a','b','c'])
    b,n=d.fit_predict(r,np.c_[x,x[:,0]*999],y,np.c_[e,e[:,0]*1000],seed=14,feature_names=['a','b','c','unused'])
    np.testing.assert_array_equal(a,b)
    with pytest.raises(ValueError):d.validate_recipe(dict(r,unknown=True))
    with pytest.raises(ValueError):d.validate_recipe(dict(r,pair_names=[['a','missing']]))

def teacher_stub(x,y,e,names):
    # Stable train-dependent predictor, cheap enough for row isolation tests.
    z=np.log(y);coef=np.linalg.lstsq(np.c_[np.ones(len(x)),x],z,rcond=None)[0]
    return np.exp(np.c_[np.ones(len(e)),e]@coef)

def paired(mode):
    return dict(mode=mode,folds=3,width=8,epochs=6,min_epochs=3,patience=3)

def test_teacher_correction_and_stopping_rows_are_disjoint(monkeypatch):
    x,y,e=sample();monkeypatch.setattr(p,'_teacher',teacher_stub)
    out,m=p.fit_predict(paired('matched'),x,y,e,seed=11,feature_names=['a','b','c'])
    coverage=[]
    for trace in m['pair_traces']:
        a=set(trace['teacher_train_indices']);b=set(trace['corrector_train_indices'])
        it=set(trace['inner_train_indices']);iv=set(trace['inner_stop_indices'])
        assert not a&b and not it&iv and it|iv==b and a|b==set(range(len(x)))
        assert trace['teacher_used_for_deployment']=='same_fit'
        coverage+=list(b)
    assert sorted(coverage)==list(range(len(x))) and (out>0).all()

def test_matched_and_shift_fit_identical_correctors(monkeypatch):
    x,y,e=sample();monkeypatch.setattr(p,'_teacher',teacher_stub)
    a,ma=p.fit_predict(paired('matched'),x,y,e,seed=11,feature_names=['a','b','c'])
    b,mb=p.fit_predict(paired('full_refit_shift'),x,y,e,seed=11,feature_names=['a','b','c'])
    assert ma['pair_curves']==mb['pair_curves']
    assert ma['teacher_fits']==3 and mb['teacher_fits']==4
    assert np.max(np.abs(a-b))>1e-6

def test_pair_eval_never_changes_fit_or_epochs(monkeypatch):
    x,y,e=sample();monkeypatch.setattr(p,'_teacher',teacher_stub)
    a,ma=p.fit_predict(paired('matched'),x,y,e,seed=11,feature_names=['a','b','c'])
    b,mb=p.fit_predict(paired('matched'),x,y,np.vstack([e,e*7]),seed=11,feature_names=['a','b','c'])
    np.testing.assert_array_equal(a,b[:len(e)])
    assert ma['pair_curves']==mb['pair_curves'] and ma['pair_traces']==mb['pair_traces']

def test_teacher_only_never_fits_corrector(monkeypatch):
    x,y,e=sample();monkeypatch.setattr(p,'_teacher',teacher_stub)
    monkeypatch.setattr(p,'_corrector',lambda *a,**k:pytest.fail('Corrector must not run'))
    out,m=p.fit_predict(paired('teacher_bag'),x,y,e,feature_names=['a','b','c'])
    assert m['actual_epochs']==0 and m['pair_curves']==[]
    np.testing.assert_array_equal(out,m['teacher_eval_predictions'])
