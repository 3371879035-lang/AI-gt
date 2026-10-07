import importlib.util
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent/'structural_dream_20260927_r13_children'

def load(name):
    assert (ROOT/(name+'.py')).exists()
    s=importlib.util.spec_from_file_location('_child_'+name,ROOT/(name+'.py'))
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def test_six_roles_increase_teacher_share_without_leakage():
    m=load('memory');roles=m.cross_roles(180,7,6);seen=[]
    for t,b,q in roles:
        assert len(t)==120 and len(b)==30 and len(q)==30
        assert not set(t)&set(b) and not set(t)&set(q) and not set(b)&set(q)
        assert set(t)|set(b)|set(q)==set(range(180))
        seen.extend(q)
    assert sorted(seen)==list(range(180))

def test_shuffle_control_preserves_marginals_and_pretraining_budget():
    m=load('masked');x=np.random.default_rng(9).normal(size=(72,4))
    q=m.shuffle_columns(x,9)
    assert np.array_equal(np.sort(q,axis=0),np.sort(x,axis=0))
    assert not np.array_equal(q,x)
    r=dict(pretrain=True,linear_skip=True,pretrain_epochs=2,width=8)
    _,a=m.pretrain_encoder(x,m.validate_recipe(r),9)
    _,b=m.pretrain_encoder(x,m.validate_recipe({**r,'shuffle_pretrain':True}),9)
    assert len(a['reconstruction_curve'])==len(b['reconstruction_curve'])==2
    assert a['encoder_sha256']!=b['encoder_sha256']

def test_child_skip_eval_isolation():
    m=load('masked');x=np.random.default_rng(9).normal(size=(72,4))
    y=np.column_stack([400+10*x[:,0],120+3*x[:,1]])
    r=dict(pretrain=True,linear_skip=True,shuffle_pretrain=True,epochs=4,min_epochs=2,patience=2,pretrain_epochs=2,width=8)
    _,a=m.fit_predict(r,x,y,x[:3],seed=8)
    _,b=m.fit_predict(r,x,y,x[:3]+99,seed=8)
    assert a['fitted_state_sha256']==b['fitted_state_sha256']
    assert np.array_equal(a['train_predictions'],b['train_predictions'])
