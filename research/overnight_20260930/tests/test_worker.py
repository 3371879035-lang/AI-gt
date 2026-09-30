import importlib.util
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import models
import worker


def test_training_is_deterministic_and_zero_weight_target_inherits_parent():
    rng=np.random.default_rng(15)
    x=rng.normal(size=(72,6));parent=np.tile([100.,40.],(72,1))
    y=parent.copy();y[:,1]+=2*x[:,0]+.4*x[:,1]*x[:,2]
    config={"family":"linear","task_weights":[0.,1.],"aux_weight":0,"max_epochs":10,"eval_every":5,"batch_size":24}
    first=worker.fit(models,config,772,x[:48],y[:48],parent[:48],x[48:],y[48:],parent[48:],ROOT)
    second=worker.fit(models,config,772,x[:48],y[:48],parent[:48],x[48:],y[48:],parent[48:],ROOT)
    assert np.array_equal(first["select_pred"],second["select_pred"])
    assert np.array_equal(first["select_pred"][:,0],parent[48:,0])
    assert first["epochs"]==second["epochs"]


def test_saved_state_and_transform_reproduce_prediction():
    rng=np.random.default_rng(16);x=rng.normal(size=(64,6));p=np.tile([90.,30.],(64,1));y=p+.7*x[:,:2]
    cfg={"family":"t2_interaction","feature_groups":[[0,1],[2,3],[4,5]],"task_weights":[0,1],"aux_weight":0,"max_epochs":5,"eval_every":5}
    f=worker.fit(models,cfg,771,x[:48],y[:48],p[:48],x[48:],y[48:],p[48:],ROOT)
    expected=worker.predict_fit(f,x[48:],p[48:])
    restored=models.make_model(cfg,6);restored.load_state_dict(f["model"].state_dict());f["model"]=restored
    assert np.array_equal(expected,worker.predict_fit(f,x[48:],p[48:]))
    final=worker.fit(models,cfg,771,x[:48],y[:48],p[:48],x[:1],y[:1],p[:1],ROOT,epochs=5)
    assert all("select" not in r for r in final["curves"])


def test_zero_epoch_refit_really_inherits_parent_without_training():
    rng=np.random.default_rng(99);x=rng.normal(size=(48,6));p=np.tile([100.,50.],(48,1));y=p+rng.normal(size=(48,2))
    cfg={"family":"predictive_coding","feature_groups":[[0,1],[2,3],[4,5]],"pc_steps":3,
         "zero_init_output":True,"residual_offset":"zero","task_weights":[0,1],"max_epochs":240}
    final=worker.fit(models,cfg,123,x[:32],y[:32],p[:32],x[32:],y[32:],p[32:],ROOT,epochs=0)
    assert final["epochs"]==0 and final["curves"]==[]
    assert np.array_equal(final["select_pred"],p[32:])


def test_direct_time_ignores_parent_time_but_preserves_iron():
    rng=np.random.default_rng(177)
    x=rng.normal(size=(64,6));y=np.column_stack([np.full(64,100.),40.+2*x[:,0]])
    first=np.tile([90.,10.],(64,1));second=np.tile([90.,999.],(64,1))
    cfg={"family":"linear","learning_role":"direct_time","zero_init_output":True,
         "task_weights":[0.,1.],"max_epochs":10,"eval_every":5}
    a=worker.fit(models,cfg,182,x[:48],y[:48],first[:48],x[48:],y[48:],first[48:],ROOT)
    b=worker.fit(models,cfg,182,x[:48],y[:48],second[:48],x[48:],y[48:],second[48:],ROOT)
    assert np.array_equal(a['select_pred'],b['select_pred'])
    assert np.array_equal(a['select_pred'][:,0],first[48:,0])
    pred=worker.predict_fit(a,x[48:],second[48:])
    assert np.array_equal(pred,a['select_pred'])


def test_teacher_stage_uses_teacher_selection_not_true_selection_labels():
    rng=np.random.default_rng(912);x=rng.normal(size=(64,6))
    parent=np.column_stack([np.full(64,90.),40.+2*x[:,0]])
    y=parent+rng.normal(size=(64,2))*.5
    cfg={'family':'linear','learning_role':'direct_time','teacher_pretrain':True,'max_distill_epochs':10,
         'max_epochs':0,'eval_every':5,'evaluate_epoch_zero':True,'task_weights':[0,1],'zero_init_output':True}
    a=worker.fit(models,cfg,178,x[:48],y[:48],parent[:48],x[48:],y[48:],parent[48:],ROOT)
    b=worker.fit(models,cfg,178,x[:48],y[:48],parent[:48],x[48:],y[48:]+50,parent[48:],ROOT)
    assert a['distill_epochs']==b['distill_epochs'] and a['distill_epochs']>0
    assert np.array_equal(a['select_pred'],b['select_pred'])
    final=worker.fit(models,cfg,178,x[:48],y[:48],parent[:48],x[:1],y[:1],parent[:1],ROOT,epochs=0,distill_epochs=a['distill_epochs'])
    assert all('teacher_selection_normalized_mse' not in r for r in final['distill_curves'])
