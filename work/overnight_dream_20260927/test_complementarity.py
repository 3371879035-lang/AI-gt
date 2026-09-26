import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('night_complementarity_under_test',Path(__file__).with_name('complementarity.py'))
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)

def recipe(mode='global'):
    return dict(family='crossfit_complementarity',calibration_mode=mode,
                neural_recipe=dict(family='additive_neural',target_scope='time',teacher_kind='none',width=8,depth=1,max_epochs=4,min_epochs=2,patience=2))

@pytest.mark.parametrize('bad',[dict(bogus=1),dict(folds=2),dict(folds=True),dict(folds=3.0),dict(baseline_seed=-1),dict(target_scope='both'),dict(calibration_mode='outer_best')])
def test_strict_schema(bad):
    with pytest.raises(ValueError):c.validate_recipe(dict(recipe(),**bad))

def test_nested_schema():
    p=recipe();p['neural_recipe']['unknown']=1
    with pytest.raises(ValueError):c.validate_recipe(p)
    p=recipe();p['neural_recipe']['target_scope']='both'
    with pytest.raises(ValueError):c.validate_recipe(p)

@pytest.mark.parametrize('offsets',[[],[0,1],[0,1,1],[0,1,2,3],[0,1,-1],[0,1,10001],[0,True,2],[0,1.,2],(0,),None])
def test_seed_offset_schema(offsets):
    with pytest.raises(ValueError):c.validate_recipe(dict(recipe(),expert_seed_offsets=offsets))

def test_schema_accepts_five_and_single_default_identity():
    a=c.validate_recipe(recipe());b=c.validate_recipe(dict(recipe(),folds=3,expert_seed_offsets=[0]))
    assert a==b
    assert c.validate_recipe(dict(recipe(),folds=5,expert_seed_offsets=[0,11,10000]))['folds']==5

def test_exact_mae_solution_and_degenerate():
    rng=np.random.default_rng(11)
    for _ in range(20):
        b=rng.uniform(80,150,60);e=b+rng.normal(0,10,60);y=b+rng.normal(0,8,60)
        a=c.optimal_alpha(y,b,e)
        grid=np.linspace(0,1,1001)
        assert np.mean(np.abs(y-(b+a*(e-b))))<=np.abs(y[:,None]-(b[:,None]+grid[None]*(e-b)[:,None])).mean(axis=0).min()+1e-10
    assert c.optimal_alpha(np.ones(4),np.ones(4),np.ones(4))==0
    assert c.optimal_alpha(np.ones(3)*4,np.ones(3),np.ones(3)*2)==1
    assert c.optimal_alpha(np.ones(3)*.5,np.ones(3),np.ones(3)*2)==0

def test_bin_boundaries_and_empty_bin():
    b=np.ones(8)*100;e=b+np.arange(8);y=b+.3*(e-b)
    cal=c.fit_calibration(y,b,e,'disagreement_bins')
    assert cal['boundary']==pytest.approx(.035)
    assert cal['alphas']==pytest.approx([.3,.3])
    pred,alpha=c.apply_calibration(b,e,cal);np.testing.assert_allclose(pred,y)
    cal=c.fit_calibration(b,b,b,'disagreement_bins');assert cal['counts']==[8,0]
    assert cal['alphas']==[0,0]

@pytest.mark.parametrize('mode',['global','disagreement_bins','fixed_half'])
def test_eval_invariance_crossfit_exclusion_and_json(monkeypatch,mode):
    x=np.arange(48*3,dtype=float).reshape(48,3);y=np.c_[200+x[:,1],90+x[:,2]];xe=np.arange(15,dtype=float).reshape(5,3)*.1
    calls=[]
    def base(tx,ty,ex,seed,feature_names):
        calls.append(('base',set(tx[:,0]),set(ex[:,0])))
        return np.tile(ty.mean(axis=0),(len(ex),1))+ex[:,[0]]*.1,dict(seed=seed)
    def expert(rec,tx,ty,ex,seed,feature_names):
        calls.append(('expert',set(tx[:,0]),set(ex[:,0])))
        return np.tile(np.median(ty,axis=0),(len(ex),1))+ex[:,[0]]*.3,dict(seed=seed,train_predictions=np.ones_like(ty))
    monkeypatch.setattr(c,'_fit_baseline',base);monkeypatch.setattr(c,'_fit_neural',expert)
    pred,meta=c.fit_predict(recipe(mode),x,y,xe,seed=8,feature_names=['a','b','c'])
    if mode!='fixed_half':
        for _,tr,va in calls[:6]:assert tr.isdisjoint(va)
        trace=meta['calibration_trace'];allva=[]
        for t in trace:
            assert set(t['train_indices']).isdisjoint(t['valid_indices']);allva.extend(t['valid_indices'])
        assert sorted(allva)==list(range(len(x)))
        assert meta['baseline_cold_refits']==4
    else:assert len(calls)==2 and meta['calibration']['oof_calibration_skipped']
    altered=np.concatenate([xe[::-1],np.full((1,3),99999.)])
    p2,m2=c.fit_predict(recipe(mode),x,y,altered,seed=8,feature_names=['a','b','c'])
    np.testing.assert_allclose(p2[:len(xe)],pred[::-1]);assert meta['calibration']==m2['calibration']
    json.dumps({k:v for k,v in meta.items() if not isinstance(v,np.ndarray)},allow_nan=False)
    assert 'NOT out-of-fold' in meta['train_predictions_kind']

@pytest.mark.parametrize('folds,mode',[(3,'global'),(5,'global'),(5,'disagreement_bins'),(3,'fixed_half')])
def test_ensemble_mean_baseline_count_and_all_members_crossfit(monkeypatch,folds,mode):
    x=np.arange(60*3,dtype=float).reshape(60,3);y=np.c_[200+x[:,1],90+x[:,2]]
    xe=np.ones((4,3))*-.3;calls=[]
    def base(tx,ty,ex,seed,feature_names):
        calls.append(('base',seed,set(tx[:,0]),set(ex[:,0])))
        return np.tile(ty.mean(axis=0),(len(ex),1)),dict(seed=seed)
    def expert(rec,tx,ty,ex,seed,feature_names):
        calls.append(('expert',seed,set(tx[:,0]),set(ex[:,0])))
        out=np.tile(ty.mean(axis=0),(len(ex),1))+seed*.2+ex[:,[0]]*.01
        return out,dict(actual_epochs=seed,inner=dict(best_epochs=seed),train_predictions=np.ones_like(ty))
    monkeypatch.setattr(c,'_fit_baseline',base);monkeypatch.setattr(c,'_fit_neural',expert)
    p=dict(recipe(mode),folds=folds,expert_seed_offsets=[0,11,29])
    pred,meta=c.fit_predict(p,x,y,xe,seed=8,feature_names=['a','b','c'])
    stages=1 if mode=='fixed_half' else folds+1
    assert len([v for v in calls if v[0]=='base'])==stages
    assert len([v for v in calls if v[0]=='expert'])==stages*3
    assert meta['baseline_cold_refits']==stages and meta['neural_cold_refits']==stages*3
    assert meta['expert_actual_seeds']==[8,19,37]
    expected=np.tile(y.mean(axis=0),(len(xe),1))+np.mean([8,19,37])*.2+xe[:,[0]]*.01
    np.testing.assert_allclose(meta['expert_eval'],expected,rtol=0,atol=1e-12)
    assert meta['actual_epochs']==8 and meta['inner']==dict(best_epochs=8)
    assert 'ONLY FIRST MEMBER' in meta['inner_curve_scope']
    assert meta['seed_disagreement_eval']['rms_time_about_ensemble_minutes']==pytest.approx(np.std(np.array([8,19,37])*.2))
    for stage in range(stages-1):
        group=calls[stage*4:(stage+1)*4]
        assert [v[0] for v in group]==['base','expert','expert','expert']
        for _,_,tr,va in group:assert tr.isdisjoint(va)
        assert all(v[2:]==group[0][2:] for v in group)
    altered=np.concatenate([xe[::-1],np.ones((2,3))*999])
    pred2,meta2=c.fit_predict(p,x,y,altered,seed=8,feature_names=['a','b','c'])
    np.testing.assert_allclose(pred2[:len(xe)],pred[::-1])
    assert meta['calibration']==meta2['calibration']
    assert meta['full_neural']['expert_members']==meta2['full_neural']['expert_members']
    json.dumps({k:v for k,v in meta.items() if not isinstance(v,np.ndarray)},allow_nan=False)

def test_default_single_member_prediction_identity(monkeypatch):
    x=np.arange(48*3,dtype=float).reshape(48,3);y=np.c_[200+x[:,1],90+x[:,2]];xe=np.ones((4,3))
    def base(tx,ty,ex,seed,feature_names):return np.tile(ty.mean(0),(len(ex),1)),{}
    def expert(rec,tx,ty,ex,seed,feature_names):return np.tile(ty.mean(0),(len(ex),1))+ex[:,[0]]*.3,dict(actual_epochs=3,inner=dict(best_epochs=3))
    monkeypatch.setattr(c,'_fit_baseline',base);monkeypatch.setattr(c,'_fit_neural',expert)
    pred,meta=c.fit_predict(recipe('fixed_half'),x,y,xe,seed=8,feature_names=['a','b','c'])
    bp,_=base(x,y,xe,260926,None);ep,_=expert({},x,y,xe,8,None)
    expected=bp.copy();expected[:,1]=bp[:,1]+.5*(ep[:,1]-bp[:,1])
    np.testing.assert_array_equal(pred,expected)
    assert meta['full_neural']['expert_aggregation']=='single_member'
    assert meta['seed_disagreement_eval']['rms_time_about_ensemble_minutes']==0
