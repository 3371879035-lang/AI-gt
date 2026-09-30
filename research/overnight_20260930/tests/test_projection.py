import sys
from pathlib import Path
import joblib
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from projection import ResidualProjectionView
import structural_alternatives,models,worker


@pytest.mark.parametrize('kind',['pca','sliced_moments'])
def test_fit_only_projection_reload_and_query_independence(kind,tmp_path):
    rng=np.random.default_rng(681);x=rng.normal(size=(90,9));t=x[:,0]*x[:,1];q=rng.normal(size=(12,9))
    v=ResidualProjectionView({'projection_kind':kind}).fit(x,t);pred=v.transform(q)
    np.testing.assert_allclose(pred,v.transform(np.r_[q,np.full((1,9),1e7)])[:12],rtol=1e-12,atol=1e-12)
    p=tmp_path/'projection.joblib';joblib.dump(v,p)
    np.testing.assert_array_equal(pred,joblib.load(p).transform(q))
    assert pred.shape==(12,4) and sum(map(len,v.groups.values()))==4
    if kind=='pca':
        changed=ResidualProjectionView({'projection_kind':kind}).fit(x,t[::-1])
        np.testing.assert_array_equal(pred,changed.transform(q))


def test_zero_residual_uses_parent_exactly_and_model_is_deployable(tmp_path):
    rng=np.random.default_rng(682);names=structural_alternatives.PHYSICAL
    x=rng.normal(size=(96,len(names)));p=np.c_[400+3*x[:,0],120+2*x[:,1]]
    config={'family':'projection_residual','target_index':1,'projection_kind':'sliced_moments'}
    result=structural_alternatives.fit_predict(config,x[:72],p[:72],p[:72],x[72:],p[72:],names,1,selection_y=p[72:])
    np.testing.assert_array_equal(result['prediction'],p[72:])
    assert not result['selected_settings']['enabled']
    path=tmp_path/'model.joblib';joblib.dump(result['model'],path)
    np.testing.assert_array_equal(result['prediction'],joblib.load(path).predict(x[72:],p[72:]))


@pytest.mark.parametrize('attention',[False,True])
def test_projection_worker_uses_training_residual_only(attention):
    rng=np.random.default_rng(683);x=rng.normal(size=(64,9));p=np.c_[400+3*x[:,0],120+2*x[:,1]]
    y=p.copy();y[:,1]+=1.5*x[:,2]*x[:,3]
    cfg=dict(family='group_attention_pc' if attention else 'predictive_coding',group_attention=attention,
             input_view='residual_projection',projection_kind='sliced_moments',
             learning_role='log_time_ratio',dim=8,heads=2,depth=1,hidden=0,raw_skip=False,
             pc_steps=3,zero_init_output=True,residual_offset='zero',teacher_pretrain=False,
             max_epochs=5,min_epochs=1,eval_every=5,evaluate_epoch_zero=True,task_weights=[0,1],aux_weight=0.)
    f=worker.fit(models,cfg,12,x[:48],y[:48],p[:48],x[48:],y[48:],p[48:],ROOT)
    out=worker.predict_fit(f,x[48:],p[48:]);np.testing.assert_array_equal(out[:,0],p[48:,0])
    assert f['scaler'].manifest()['output_dimensions']==4
    np.testing.assert_allclose(out,worker.predict_fit(f,np.r_[x[48:],np.zeros((1,9))],np.r_[p[48:],[[400,120]]])[:16],rtol=1e-6,atol=1e-6)
