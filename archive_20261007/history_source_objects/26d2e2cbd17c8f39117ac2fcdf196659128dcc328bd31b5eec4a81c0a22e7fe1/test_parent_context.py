from pathlib import Path
import sys
import numpy as np
import joblib
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from input_views import ParentContextView
import worker,models


def setup():
    rng=np.random.default_rng(812);x=rng.normal(size=(72,6))
    p=np.column_stack([100.+x[:,1],40.+2*x[:,0]])
    y=p.copy();y[:,1]*=np.exp(.02*x[:,1])
    cfg=dict(family='group_attention_pc',group_attention=True,dim=8,hidden=0,
             raw_skip=False,zero_init_output=True,pc_steps=3,task_weights=[0,1],
             input_view='parent_context',learning_role='log_time_ratio',residual_offset='zero',
             feature_groups={'a':[0,1],'b':[2,3],'c':[4,5]},max_epochs=5,eval_every=5,
             evaluate_epoch_zero=True)
    return x,p,y,cfg


def test_parent_view_query_independence_and_serialization(tmp_path):
    x,p,y,cfg=setup();view=ParentContextView(cfg).fit(x[:48],p[:48])
    expected=view.transform(x[48:],p[48:])
    changed_x=np.vstack([x[48:],np.full((1,6),1e5)])
    changed_p=np.vstack([p[48:],[[1e5,1e5]]])
    assert np.array_equal(expected,view.transform(changed_x,changed_p)[:-1])
    path=tmp_path/'view.joblib';joblib.dump(view,path)
    assert np.array_equal(expected,joblib.load(path).transform(x[48:],p[48:]))
    changed=p[48:].copy();changed[:,1]*=2
    assert not np.array_equal(expected,view.transform(x[48:],changed))


def test_zero_epoch_log_correction_exactly_preserves_parent():
    x,p,y,cfg=setup()
    fit=worker.fit(models,cfg,91,x[:48],y[:48],p[:48],x[48:],y[48:],p[48:],ROOT,epochs=0)
    assert np.array_equal(fit['select_pred'],p[48:])


def test_log_conditioned_training_and_reload_are_consistent():
    x,p,y,cfg=setup()
    fit=worker.fit(models,cfg,91,x[:48],y[:48],p[:48],x[48:],y[48:],p[48:],ROOT,epochs=5)
    before=worker.predict_fit(fit,x[48:],p[48:])
    assert np.isfinite(before).all() and (before>0).all()
    assert np.array_equal(before[:,0],p[48:,0])
    restored=models.make_model(fit['model'].config,len(fit['scaler'].mean_))
    restored.load_state_dict(fit['model'].state_dict());fit['model']=restored
    assert np.array_equal(before,worker.predict_fit(fit,x[48:],p[48:]))
    after=worker.predict_fit(fit,x[48:],p[48:])
    np.testing.assert_allclose(before,after,rtol=0,atol=0)

