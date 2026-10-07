import copy
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('honest_test',Path(__file__).with_name('neural.py'))
n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n)


def inputs():
    rng=np.random.default_rng(12)
    x=rng.normal(size=(150,10));y=np.exp(rng.normal(4,.1,size=(150,2)))
    path=Path(__file__).parent.parent/'structural_dream_20260927_r07_crossfit/CANDIDATES.json'
    p=json.loads(path.read_text('utf8'))[1]['recipe']
    p.update(expert_mode='paired_attention',residual_max_epochs=2,residual_min_epochs=1,residual_patience=1)
    p['main_recipe'].update(epochs=2,min_epochs=1,patience=1,eval_every=1)
    return x,y,x[:3],p


def test_main_labels_disjoint_from_residual_and_main_remains_frozen():
    x,y,xe,p=inputs()
    _,m=n.fit_predict(p,x,y,xe,seed=3,feature_names=p['main_recipe']['input_features'])
    cover=[]
    for e in m['experts']:
        fit=set(e['main_fit_indices']);held=set(e['residual_indices']);cover+=e['residual_indices']
        assert not fit&held and fit|held==set(range(len(x)))
        assert set(e['main_selection_train_indices'])|set(e['main_selection_stop_indices'])==fit
        assert not set(e['residual_inner_fit_indices'])&set(e['residual_inner_stop_indices'])
        assert set(e['residual_inner_fit_indices'])|set(e['residual_inner_stop_indices'])==held
        assert e['main_state_before']==e['main_state_after']
    assert sorted(cover)==list(range(len(x)))


def test_prediction_batch_not_used_for_learning():
    x,y,xe,p=inputs();names=p['main_recipe']['input_features']
    a,ma=n.fit_predict(p,x,y,xe,seed=3,feature_names=names)
    b,mb=n.fit_predict(p,x,y,np.concatenate([xe,xe*50]),seed=3,feature_names=names)
    np.testing.assert_array_equal(a,b[:len(xe)])
    assert [e['residual']['state_sha256'] for e in ma['experts']]==[e['residual']['state_sha256'] for e in mb['experts']]


def test_zero_residual_equals_paired_main_control(monkeypatch):
    x,y,xe,p=inputs();names=p['main_recipe']['input_features'];original=n._residual_fit
    def zero(*args,**kwargs):
        kwargs['epochs']=0
        return original(*args,**kwargs)
    monkeypatch.setattr(n,'_residual_fit',zero)
    a,_=n.fit_predict(p,x,y,xe,seed=3,feature_names=names)
    q=copy.deepcopy(p);q['expert_mode']='main_only'
    b,_=n.fit_predict(q,x,y,xe,seed=3,feature_names=names)
    np.testing.assert_array_equal(a,b)


def test_main_does_not_use_its_residual_holdout_labels():
    x,y,xe,p=inputs();p['expert_mode']='main_only';names=p['main_recipe']['input_features']
    _,a=n.fit_predict(p,x,y,xe,seed=3,feature_names=names)
    changed=y.copy();changed[a['experts'][0]['residual_indices'],1]*=5
    _,b=n.fit_predict(p,x,changed,xe,seed=3,feature_names=names)
    assert a['experts'][0]['main_state_before']==b['experts'][0]['main_state_before']


def test_bad_recipe_and_small_data_rejected():
    x,y,xe,p=inputs();q=copy.deepcopy(p);q['expert_mode']='pick_best_expert'
    with pytest.raises(ValueError):n.validate_recipe(q)
    with pytest.raises(ValueError):n.fit_predict(p,x[:80],y[:80],xe,feature_names=p['main_recipe']['input_features'])
