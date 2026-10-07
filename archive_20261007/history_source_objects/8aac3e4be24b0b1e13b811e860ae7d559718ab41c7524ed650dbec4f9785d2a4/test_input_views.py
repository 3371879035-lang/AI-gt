import sys
from pathlib import Path
import joblib
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from input_views import TaskSplineView
import models
import worker


def config(attention=True,rate=.25):
    return dict(family='group_attention_pc' if attention else 'predictive_coding',
                group_attention=attention,input_view='task_spline_blocks',
                signal_indices=[0,1,2],signal_pairs=[[0,1]],dim=8,hidden=0,
                pc_steps=3,raw_skip=False,zero_init_output=True,
                learning_role='direct_time',auxiliary_rate_weight=rate,
                teacher_pretrain=True,max_distill_epochs=5,max_epochs=5,
                evaluate_epoch_zero=True,eval_every=5,task_weights=[0,1])


def test_view_is_frozen_under_query_outliers_and_serialization(tmp_path):
    rng=np.random.default_rng(981);x=rng.normal(size=(64,4));q=rng.normal(size=(8,4))
    view=TaskSplineView(config()).fit(x)
    before=view.transform(q)
    joined=view.transform(np.row_stack([q,np.full((1,4),1e6)]))[:8]
    np.testing.assert_allclose(before,joined,rtol=0,atol=0)
    path=tmp_path/'view.joblib';joblib.dump(view,path)
    assert np.array_equal(before,joblib.load(path).transform(q))
    assert set(sum(view.groups.values(),[]))==set(range(before.shape[1]))


def test_group_attention_PC_has_task_gradient_and_query_batch_independence():
    torch.set_num_threads(1);torch.manual_seed(19)
    rng=np.random.default_rng(21);x=rng.normal(size=(64,4))
    view=TaskSplineView(config()).fit(x)
    cfg=config();cfg['feature_groups']=view.groups;cfg['zero_init_output']=False
    model=models.make_model(cfg,len(view.mean_))
    t=torch.tensor(view.transform(x[:8]),dtype=torch.float32)
    model(t)[:,1].square().mean().backward()
    assert any(p.grad is not None and torch.any(p.grad!=0) for p in model.decoders.parameters())
    assert any(p.grad is not None and torch.any(p.grad!=0) for p in model.group_attention.parameters())
    model.eval()
    with torch.no_grad():
        together=model(t);separate=torch.cat([model(t[i:i+1]) for i in range(len(t))])
    torch.testing.assert_close(together,separate,rtol=1e-5,atol=1e-6)


def test_full_rate_fit_reload_inherits_iron_and_never_uses_query_labels(tmp_path):
    rng=np.random.default_rng(918);x=rng.normal(size=(64,4))
    y=np.column_stack([100.+x[:,1],40.+2*x[:,0]])
    p=np.column_stack([99.+x[:,1],40.+1.8*x[:,0]])
    cfg=config()
    f=worker.fit(models,cfg,19,x[:48],y[:48],p[:48],x[48:],y[48:],p[48:],ROOT)
    assert np.array_equal(f['select_pred'][:,0],p[48:,0])
    pred=worker.predict_fit(f,x[48:],p[48:])
    changed=p[48:].copy();changed[:,1]*=100
    assert np.array_equal(pred,worker.predict_fit(f,x[48:],changed))
    path=tmp_path/'view.joblib';joblib.dump(f['scaler'],path)
    restored=models.make_model(f['model'].config,len(f['scaler'].mean_))
    restored.load_state_dict(f['model'].state_dict())
    f.update(model=restored,scaler=joblib.load(path))
    assert np.array_equal(pred,worker.predict_fit(f,x[48:],p[48:]))
    assert any(torch.any(head.weight!=0) for head in restored.task_heads)

