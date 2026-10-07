import importlib.util
from pathlib import Path
import numpy as np
import pytest

HERE=Path(__file__).resolve().parent
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def test_mixture_objective_and_gradient():
    import torch
    m=load('r22',HERE/'neural.py')
    pred=torch.tensor([[7.],[13.]],requires_grad=True)
    y=torch.tensor([[10.],[10.]])
    teacher=torch.tensor([[15.],[5.]])
    value=m.normalized_loss(pred,y,torch.tensor([10.]),teacher,'mixture')
    assert value.item()==pytest.approx(.1)
    value.backward()
    assert pred.grad.numpy().ravel()==pytest.approx([.025,-.025])

def test_expert_mode_exact_legacy_and_query_independence():
    m=load('r22',HERE/'neural.py')
    old=load('old',HERE.parent/'structural_dream_20260927_r03_confirm/distribution.py')
    rng=np.random.default_rng(31);x=rng.normal(size=(45,3));y=np.exp(rng.normal(size=(45,2))*.1+4)
    base=dict(epochs=5,min_epochs=2,patience=2,eval_every=1,width=4,depth=1,batch_size=16)
    expected,em=old.fit_predict(base,x,y,x[:3],17,['a','b','c'])
    recipe=dict(mode='expert',base_recipe=base)
    pred,meta=m.fit_predict(recipe,x,y,x[:3],17,['a','b','c'])
    changed,cm=m.fit_predict(recipe,x,y,x[:3]+100,17,['a','b','c'])
    np.testing.assert_array_equal(pred,expected)
    assert meta['fitted_state_sha256']==em['fitted_state_sha256']==cm['fitted_state_sha256']

def test_stop_only_uses_mixture_stopping_but_expert_training():
    import torch
    m=load('r22',HERE/'neural.py');torch.set_num_threads(1)
    rng=np.random.default_rng(7);x=rng.normal(size=(32,2));y=np.exp(rng.normal(size=(32,2))*.1+4)
    p=m.distribution.validate_recipe(dict(epochs=4,min_epochs=4,eval_every=1,width=3,depth=1,batch_size=16))
    teacher=np.full((32,1),70.)
    _,a=m.distribution._stage(x,y,[1],p,9,stop_x=x,stop_y=y,teacher_train=teacher,teacher_stop=teacher,selection_objective='mixture')
    _,b=m.distribution._stage(x,y,[1],p,9,stop_x=x,stop_y=y)
    assert a['fitted_state_sha256']==b['fitted_state_sha256']
    for row in a['curve']:
        assert row['inner_stop_normalized_mae']==row['inner_stop_mixture_normalized_mae']
        assert row['inner_stop_normalized_mae']==pytest.approx(np.mean(row['inner_stop_target_normalized_mae']))
    assert a['selected_epochs']==min(a['curve'],key=lambda r:r['inner_stop_mixture_normalized_mae'])['epoch']

def test_modes_and_missing_teacher_fail_closed():
    m=load('r22',HERE/'neural.py')
    with pytest.raises(ValueError):m.validate_recipe(dict(mode='guess'))
    with pytest.raises(ValueError):m.validate_recipe(dict(mode='blend_loss'))
    with pytest.raises(ValueError):m.validate_recipe(dict(mode='stop_only',fold='dev0',base_recipe=dict(target_scope='both')))

@pytest.mark.parametrize('mode',['stop_only','blend_loss'])
def test_query_values_cannot_change_training(mode,monkeypatch):
    from types import SimpleNamespace
    m=load('r22',HERE/'neural.py');rng=np.random.default_rng(31)
    x=rng.normal(size=(40,3));y=np.exp(rng.normal(size=(40,2))*.1+4)
    order=np.random.default_rng(17).permutation(40);stop,fit=order[:8],order[8:]
    pack=dict(full_oof=np.full(40,56.),inner_fit_oof=np.full(32,56.),inner_stop=np.full(8,56.),inner_fit_idx=fit,inner_stop_idx=stop)
    monkeypatch.setattr(m,'load',lambda *args:SimpleNamespace(load_pack=lambda repo,fold,seed,xx,yy,names:(pack,dict(fake=True))))
    base=dict(epochs=4,min_epochs=2,patience=2,eval_every=1,width=4,depth=1,batch_size=16)
    recipe=dict(mode=mode,fold='dev0',base_recipe=base)
    _,a=m.fit_predict(recipe,x,y,x[:2],17,['a','b','c'])
    _,b=m.fit_predict(recipe,x,y,x[:2]+19,17,['a','b','c'])
    assert a['fitted_state_sha256']==b['fitted_state_sha256']
    np.testing.assert_array_equal(a['train_predictions'],b['train_predictions'])
    assert a['inner']['selection_objective']=='mixture'
    assert a['inner']['training_objective']==('mixture' if mode=='blend_loss' else 'expert')
