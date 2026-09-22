import sys,pathlib,io,zipfile,json
import numpy as np,pandas as pd,pytest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from v2io import load_v2,metrics,export
from learnerclean import FEATURES,PredictiveReconciler,join_tables
from models import Views,choose_blend,apply_blend
from test_models import data
BASE=pathlib.Path(__file__).resolve().parents[1]

def test_train_validation_separation():
 p=json.loads((BASE/'docs'/'splits.json').read_text());D=set(p['development']);H=set(p['confirmation'])
 assert not D&H and len(D|H)==2754
 for f in p['folds']:
    assert not set(f['train'])&set(f['val']);assert not H&set(f['train']);assert not H&set(f['val'])
    assert set(f['train'])|set(f['val'])==D

def test_no_id_or_label_features():
 x,y=data();x['tap_iron']=y[:,0]
 with pytest.raises(ValueError):Views().fit(x)

def test_conditional_self_diagonal_zero():
 x,y=data();c=PredictiveReconciler().fit(x[FEATURES].to_numpy())
 assert np.max(np.abs(np.diag(c.W_)))==0
 for tr,va in c.calibration_folds_:assert len(set(tr)&set(va))==0

def test_zero_reconcile_is_identity():
 x,y=data();a=x[FEATURES].to_numpy();c=PredictiveReconciler(lam=0.).fit(a)
 np.testing.assert_allclose(c.transform(a)['clean'],a,atol=1e-12)

def test_raw_features_unchanged():
 x,y=data();v=Views().fit(x)
 np.testing.assert_array_equal(v.get(x,'raw')[:,:21],x[FEATURES].to_numpy())

def test_training_statistics_ignore_eval():
 x,y=data();v=Views().fit(x.iloc[:35]);old=v.coder.center_.copy();before=v.physics.medians_.copy()
 zz=x.iloc[35:].copy();zz['oxygen']*=1000
 v.get(zz,'physics')
 np.testing.assert_array_equal(v.coder.center_,old);pd.testing.assert_series_equal(before,v.physics.medians_)

def test_sample_permutation_invariance():
 x,y=data();v=Views().fit(x);idx=np.random.default_rng(4).permutation(len(x))
 np.testing.assert_allclose(v.get(x.iloc[idx],'pc_physics'),v.get(x,'pc_physics')[idx],atol=1e-9)

def test_wrong_id_join_rejected():
 s=pd.DataFrame({'sample_id':['a','b'],'spout_no':[1,2]});f=pd.DataFrame({'sample_id':['a','c'],'q':[1,2]})
 with pytest.raises(ValueError):join_tables(s,f,False)

def test_feature_row_reorder_safe():
 s=pd.DataFrame({'sample_id':['a','b'],'spout_no':[1,2]});f=pd.DataFrame({'sample_id':['b','a'],'q':[9.,8.]})
 d=join_tables(s,f,False);assert d.q.tolist()==[8.,9.]

def test_metric_uses_total_not_sample_percent():
 y=np.array([[1.,1.],[9.,9.]]);p=np.array([[2.,2.],[9.,9.]])
 assert metrics(y,p)['wmape_iron']==pytest.approx(.1)

def test_negative_result_rejected(tmp_path):
 with pytest.raises(ValueError):export(['R2S2_TEST_A'],np.array([[-1.,2.]]),tmp_path/'bad.zip')

def test_deterministic_export(tmp_path):
 ids=['R2S2_TEST_A'];p=np.array([[2.,3.]])
 export(ids,p,tmp_path/'a.zip');export(ids,p,tmp_path/'b.zip')
 assert (tmp_path/'a.zip').read_bytes()==(tmp_path/'b.zip').read_bytes()
