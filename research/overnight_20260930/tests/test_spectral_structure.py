import sys
from pathlib import Path
import joblib
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from input_views import TaskSplineView,TaskSpectralView
from alternative import fit_predict,TAIL
import worker,models


def test_pair_rank_is_restricted_without_changing_main_blocks(tmp_path):
    rng=np.random.default_rng(771);x=rng.normal(size=(90,4));q=rng.normal(size=(12,4))
    cfg={'signal_indices':[0,1,2],'signal_pairs':[[0,1]]}
    dense=TaskSplineView(cfg).fit(x);smooth=TaskSpectralView(cfg).fit(x)
    for key in ['main_0','main_1','main_2']:
        np.testing.assert_array_equal(dense.transform(q)[:,dense.groups[key]],smooth.transform(q)[:,smooth.groups[key]])
    assert len(smooth.groups['pair_0'])==36
    assert len(dense.groups['pair_0'])>36
    before=smooth.transform(q)
    np.testing.assert_array_equal(before,smooth.transform(np.r_[q,np.full((1,4),1e8)])[:len(q)])
    path=tmp_path/'view.joblib';joblib.dump(smooth,path)
    np.testing.assert_array_equal(before,joblib.load(path).transform(q))


def test_direct_spectral_model_preserves_saved_inference_and_fit_boundary(tmp_path):
    rng=np.random.default_rng(772);names=['total_press_diff','upper_press_diff','lower_press_diff']+TAIL
    x=rng.normal(size=(96,len(names)));x[:,names.index('spout_no')]=np.arange(96)%2
    y=np.exp(4.8+.07*x[:,0]+.04*x[:,5]*x[:,6])
    cfg={'family':'robust_log_spline','loss':'squared','interaction_basis':'low_frequency'}
    out=fit_predict(cfg,x[:72],y[:72],x[72:],names,iterations=0)
    assert out['model'].transform_manifest()['pair_dimensions']==[36,36,36]
    path=tmp_path/'model.joblib';joblib.dump(out['model'],path)
    np.testing.assert_array_equal(out['prediction'],joblib.load(path).predict(x[72:]))
    np.testing.assert_allclose(out['prediction'],out['model'].predict(np.r_[x[72:],np.zeros((1,len(names)))])[:24],rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize('attention',[False,True])
def test_spectral_worker_PC_fit_keeps_iron_and_saved_transform(attention,tmp_path):
    rng=np.random.default_rng(773);x=rng.normal(size=(64,4));y=np.c_[100+x[:,0],40+2*x[:,1]];p=y+.2
    cfg=dict(family='group_attention_pc' if attention else 'predictive_coding',group_attention=attention,
             input_view='task_spectral_blocks',signal_indices=[0,1,2],signal_pairs=[[0,1]],
             dim=8,heads=2,depth=1,hidden=0,pc_steps=3,raw_skip=False,zero_init_output=True,
             learning_role='direct_time',teacher_pretrain=False,max_epochs=5,min_epochs=1,
             eval_every=5,evaluate_epoch_zero=True,task_weights=[0,1],aux_weight=0.)
    f=worker.fit(models,cfg,19,x[:48],y[:48],p[:48],x[48:],y[48:],p[48:],ROOT)
    pred=worker.predict_fit(f,x[48:],p[48:])
    np.testing.assert_array_equal(pred[:,0],p[48:,0])
    path=tmp_path/'view.joblib';joblib.dump(f['scaler'],path)
    np.testing.assert_array_equal(f['scaler'].transform(x[48:]),joblib.load(path).transform(x[48:]))
