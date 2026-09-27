import importlib.util
from pathlib import Path
import numpy as np
import pytest

BASE=Path(__file__).resolve().parents[1]

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

n=load(BASE/'neural.py','stop_new')
old=load(BASE.parent/'structural_dream_20260927_r04/neural.py','stop_old')

def inputs():
    rng=np.random.default_rng(52)
    x=rng.normal(size=(70,3));y=np.column_stack([500+10*x[:,0],120+3*x[:,1]+2*x[:,0]*x[:,2]])
    return x,y,rng.normal(size=(5,3))

def recipe():
    return dict(family='additive_neural',width=8,depth=1,max_epochs=4,min_epochs=1,patience=2,
                dropout=0.,target='log',target_scope='time',batch_size=64,
                pair_names=[['a','c']],pair_mode='product_augmented',input_features=['a','b','c'],
                additive_attention=True,attention_width=8,attention_depth=1,attention_graph='declared_pairs',
                attention_pooling='token_norm',main_warmup_epochs=2,freeze_main_after_warmup=False)

def test_single_reproduces_old():
    x,y,xe=inputs();p=recipe()
    a,ma=old.fit_predict(p,x,y,xe,seed=91,feature_names=['a','b','c'])
    b,mb=n.fit_predict(dict(p,inner_stop_repeats=1),x,y,xe,seed=91,feature_names=['a','b','c'])
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(ma['train_predictions'],mb['train_predictions'])
    assert ma['inner']['curve']==mb['inner']['curve']

def test_median_refit_and_eval_isolation():
    x,y,xe=inputs();p=dict(recipe(),inner_stop_repeats=3)
    a,ma=n.fit_predict(p,x,y,xe,seed=91,feature_names=['a','b','c'])
    b,mb=n.fit_predict(p,x,y,xe*100,seed=91,feature_names=['a','b','c'])
    np.testing.assert_array_equal(ma['train_predictions'],mb['train_predictions'])
    assert ma['inner_stop_epochs']==mb['inner_stop_epochs']
    assert len(ma['inner_stop_curves'])==3
    assert ma['selected_epoch']==int(np.median(ma['inner_stop_epochs']))
    assert ma['post_warmup_epochs']==ma['selected_epoch']
    assert ma['actual_epochs']==2+ma['selected_epoch']
    assert ma['fit_count']==4
    sets=[]
    for contract in ma['inner_stop_contracts']:
        tr=set(contract['train_indices']);va=set(contract['stop_indices'])
        assert tr.isdisjoint(va) and tr|va==set(range(len(x)))
        sets.append(tuple(contract['stop_indices']))
    assert len(set(sets))==3
    assert not np.array_equal(a,b)

@pytest.mark.parametrize('value',[0,2,4,True])
def test_reject_unsupported_partition_counts(value):
    with pytest.raises(ValueError): n.validate_recipe(dict(recipe(),inner_stop_repeats=value))
