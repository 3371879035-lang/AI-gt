import importlib.util
from pathlib import Path
import numpy as np
import pytest
s=importlib.util.spec_from_file_location('r19',Path(__file__).with_name('oof5.py'))
n=importlib.util.module_from_spec(s);s.loader.exec_module(n)

def test_convex_mae_coefficient_and_no_change():
    y=np.array([10.,20.,30.]);base=np.array([8.,16.,24.]);candidate=np.array([12.,24.,36.])
    assert n.weight(y,base,candidate)==pytest.approx(.5)
    assert n.weight(y,base,base)==0
    assert n.weight(y,y,candidate)==0
    assert n.weight(y,base,base-2)==0

def test_legacy_dataframe_contract_requires_nonfeature_id():
    x=np.arange(12,dtype=float).reshape(6,2);y=np.ones((6,2))*10
    frame=n.baseline_frame(x,['a','b'],y)
    assert frame.sample_id.is_unique
    actual=frame.drop(columns=['sample_id','tap_iron','tap_time_len'])
    assert actual.columns.tolist()==['a','b']
    np.testing.assert_array_equal(actual.to_numpy(),x)
    query=n.baseline_frame(x,['a','b'])
    assert 'tap_iron' not in query and 'tap_time_len' not in query

def test_training_oof_isolation_and_eval_independence(monkeypatch):
    calls=[]
    def baseline(x,y,names):
        fit=set(x[:,0]);calls.append(fit)
        return lambda xe:np.column_stack([100+xe[:,0]*.1,np.full(len(xe),120.)])
    def tree(x,y,xe,seed,names):
        return np.column_stack([99+xe[:,0]*.2,np.full(len(xe),120.)]),dict(
                train_predictions=np.column_stack([99+x[:,0]*.2,np.full(len(x),120.)]),fitted_state_sha256='fake',selected_epochs=0)
    monkeypatch.setattr(n,'fit_baseline',baseline);monkeypatch.setattr(n,'fit_tree',tree)
    x=np.arange(120,dtype=float).reshape(60,2);y=np.column_stack([100+x[:,0]*.15,np.full(60,120.)])
    a,m=n.fit_predict({'mode':'oof_mix'},x,y,x[:4],seed=123,feature_names=['a','b'])
    _,m2=n.fit_predict({'mode':'oof_mix'},x,y,x[:4]+10,seed=123,feature_names=['a','b'])
    assert m['alpha']==m2['alpha'] and m['fitted_state_sha256']==m2['fitted_state_sha256']
    assert len(m['oof_parts'])==5
    assert m['baseline_pipeline_fits']==6 and m['tree_pipeline_fits']==12
    seen=[]
    for k,part in enumerate(m['oof_parts']):
        tr,va=part['train'],part['valid'];assert not set(tr)&set(va)
        assert calls[k]==set(x[tr,0]);seen+=va
    assert sorted(seen)==list(range(len(x)))
    assert (a>0).all() and a.shape==(4,2)
    assert m['oof_baseline'].shape==(60,2) and m['oof_candidate'].shape==(60,2)
