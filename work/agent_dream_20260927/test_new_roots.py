"""Behavioral isolation checks for the next two research mechanisms."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

HERE=Path(__file__).resolve().parent
MODELS=HERE.parent/'structural_dream_20260927_r12_roots'

def module(name):
    path=MODELS/(name+'.py')
    assert path.exists(), 'new root implementation missing'
    spec=importlib.util.spec_from_file_location('_test_'+name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def data():
    x=np.random.default_rng(9).normal(size=(72,4))
    y=np.column_stack([400+10*x[:,0],120+3*x[:,1]])
    return x,y,np.zeros((5,4))

def test_memory_roles_exclude_query_labels_and_self_neighbors():
    m=module('memory')
    roles=m.cross_roles(72,7)
    seen=[]
    for teacher,bank,query in roles:
        assert not set(teacher)&set(query) and not set(bank)&set(query) and not set(teacher)&set(bank)
        assert len(teacher)+len(bank)+len(query)==72
        seen.extend(query)
    assert sorted(seen)==list(range(72))
    x=np.arange(12,dtype=float).reshape(6,2)
    ix,dist=m.neighbors(x,x,2,query_ids=np.arange(6),bank_ids=np.arange(6))
    assert all(i not in ix[i] for i in range(6))
    assert np.isfinite(dist).all()

@pytest.mark.parametrize('pretrain',[False,True])
def test_masked_eval_inputs_never_change_fitted_state(pretrain):
    m=module('masked');x,y,xe=data()
    r=dict(pretrain=pretrain,target_scope='time',width=8,epochs=4,min_epochs=2,patience=2,pretrain_epochs=2,batch_size=32)
    p,a=m.fit_predict(r,x,y,xe,seed=8)
    q,b=m.fit_predict(r,x,y,xe+77,seed=8)
    assert a['fitted_state_sha256']==b['fitted_state_sha256']
    assert a['inner']['selected_epochs']==b['inner']['selected_epochs']
    assert np.array_equal(a['train_predictions'],b['train_predictions'])
    assert np.isfinite(p).all() and (p>0).all()

def test_masked_pretraining_parameters_independent_of_labels():
    m=module('masked');x,y,_=data()
    recipe=m.validate_recipe(dict(pretrain=True,width=8,pretrain_epochs=2))
    a=m.pretrain_encoder(x,recipe,11)
    b=m.pretrain_encoder(x,recipe,11)
    assert a[1]['encoder_sha256']==b[1]['encoder_sha256']
    assert a[1]['reconstruction_curve'] and 'y' not in __import__('inspect').signature(m.pretrain_encoder).parameters

def test_memory_retrieval_is_query_batch_independent():
    m=module('memory');x,y,xe=data()
    a,d=m.neighbors(xe,x,8)
    for i in range(len(xe)):
        ai,di=m.neighbors(xe[i:i+1],x,8)
        assert np.array_equal(a[i],ai[0]) and np.allclose(d[i],di[0],rtol=0,atol=1e-12)


def test_memory_full_fit_eval_inputs_do_not_change_state():
    import json
    m=module('memory')
    q=json.loads((MODELS.parent/'structural_dream_20260927_r03_submission/MANIFEST.json').read_text())['recipe']
    q.update(epochs=2,min_epochs=1,patience=1,eval_every=1)
    names=q['input_features'];x=np.random.default_rng(15).normal(size=(180,len(names)))
    y=np.column_stack([400+10*x[:,0],120+3*x[:,1]])
    recipe=dict(main_recipe=q,epochs=2,min_epochs=1,patience=1,eval_every=1,neighbors=4)
    _,a=m.fit_predict(recipe,x,y,x[:3],seed=9,feature_names=names)
    pred,b=m.fit_predict(recipe,x,y,x[:3]+33,seed=9,feature_names=names)
    assert a['fitted_state_sha256']==b['fitted_state_sha256']
    assert np.array_equal(a['train_predictions'],b['train_predictions'])
    assert np.isfinite(pred).all() and (pred>0).all()
    assert a['inner']['selected_epochs']==b['inner']['selected_epochs']
    for role in a['roles']:
        assert not set(role['teacher'])&set(role['query'])
        assert not set(role['bank'])&set(role['query'])
