from pathlib import Path
import importlib.util,sys
import numpy as np
import pytest
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))

def mod(name):
    spec=importlib.util.find_spec(name)
    assert spec is not None, f'{name} implementation missing'
    return __import__(name)

def test_scope_preserves_inactive_target_and_input():
    c=mod('contracts');p=np.array([[10.,20.],[11.,21.]]);old=p.copy();q=np.array([22.,23.])
    z=c.compose(p,q,'time');assert np.array_equal(z[:,0],old[:,0]);assert np.array_equal(p,old)
    z=c.compose(p,q,'iron');assert np.array_equal(z[:,1],old[:,1])
    with pytest.raises(ValueError):c.compose(p,np.array([np.nan,1.]),'time')
    with pytest.raises(ValueError):c.compose(p,q,'bogus')

def test_nested_parent_training_excludes_stop_and_outer_validation():
    c=mod('contracts');tr=np.arange(100);va=np.arange(100,125);d=c.parent_splits(tr,va,123)
    it=set(d['inner_train']);stop=set(d['inner_stop']);assert it.isdisjoint(stop) and it|stop==set(tr)
    coverage=[]
    for j in d['jobs']:
        fit=set(j['fit']);query=set(j['query']);assert fit.isdisjoint(query);assert fit<=set(tr)
        if j['role']=='inner_oof':
            assert fit<=it and query<=it and fit.isdisjoint(stop);coverage.extend(j['query'])
        if j['role']=='inner_stop':assert fit==it and query==stop
    assert sorted(coverage)==sorted(it)
    with pytest.raises(ValueError):c.parent_splits(tr,[99,100],123)

def test_deadline_and_unknown_replay():
    c=mod('contracts')
    assert not c.allowed_to_start('2026-09-30T00:01:00+00:00')
    assert c.allowed_to_start('2026-09-29T16:00:00+00:00')
    r=c.replay([{'id':'unknown','delta':None,'seconds':2.},{'id':'known','delta':0.1,'seconds':5.}],3.)
    assert r['best_delta'] is None and r['completed']==[]

def test_model_precision_energy_and_query_independence():
    m=mod('models');import torch
    torch.set_num_threads(1);torch.manual_seed(7)
    groups=[[0,1,2],[3,4],[5,6],[7]]
    net=m.PCModel(8,groups,attention=True,steps=5).double()
    x=torch.randn(9,8,dtype=torch.float64);base=torch.ones(9,dtype=torch.float64)*100
    p,aux=net(x,base)
    assert torch.equal(p,base), 'zero output must be exact parent'
    w=aux['weights'];assert torch.all(w>=.5) and torch.all(w<=2.5)
    assert torch.allclose(w.sum(1),torch.full((9,),4.,dtype=torch.float64))
    assert torch.all(aux['energy_path'][:,1:]<=aux['energy_path'][:,:-1]+1e-10)
    with torch.no_grad():net.head.weight.fill_(.03)
    p,aux=net(x,base);q,_=net(x.flip(0),base)
    assert torch.allclose(p,q.flip(0),atol=1e-10,rtol=0)
    single,_=net(x[:1],base[:1]);assert torch.allclose(p[:1],single,atol=1e-10,rtol=0)
    loss=(p-102).abs().mean()+aux['energy_path'][:,-1].mean()*.001
    loss.backward();assert all(torch.isfinite(a.grad).all() for a in net.parameters() if a.grad is not None)

def test_fit_state_not_changed_by_query():
    m=mod('models');import torch
    torch.set_num_threads(1);torch.manual_seed(12)
    net=m.PCModel(8,[[0,1],[2,3],[4,5],[6,7]],attention=False,steps=2)
    before={k:v.clone() for k,v in net.state_dict().items()}
    net(torch.randn(8,8),torch.ones(8)*100)
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in before.items())

def test_infer_zero_head_preserves_float64_parent_exactly():
    m=mod('models');import torch
    torch.manual_seed(3);net=m.PCModel(8,[[0,1],[2,3],[4,5],[6,7]],steps=0)
    x=np.ones((3,8));base=np.array([100.1234567891,99.1234561234,111.987654321])
    p,_=m.infer(net,x,base)
    assert np.array_equal(p,base), 'float32 parent roundtrip must not introduce a fake delta'

def test_latent_inference_uses_partial_not_encoder_total_derivatives():
    m=mod('models');import torch
    torch.manual_seed(8);net=m.PCModel(8,[[0,1],[2,3],[4,5],[6,7]],steps=1).double()
    x=torch.randn(3,8,dtype=torch.float64)
    z1=net.enc1(x);z2=net.enc2(z1)
    state=torch.cat([z1,z2],1);prior=z2.detach();w=net.weights(x)
    # Fixed-state derivative must agree with numerical finite differences.
    assert hasattr(net,'state_energy'), 'independent latent coordinate energy missing'
    grad=torch.autograd.grad(net.state_energy(x,state,prior,w).sum(),state)[0]
    for j in (0,8):
        step=torch.zeros_like(state);step[0,j]=1e-5
        fd=(net.state_energy(x,state+step,prior,w).sum()-net.state_energy(x,state-step,prior,w).sum())/2e-5
        assert torch.allclose(grad[0,j],fd,atol=1e-7,rtol=1e-6)

def test_parent_composition_uses_blended_mdv2_not_raw_residual():
    m=mod('parents');b=np.array([[100.,200.],[110.,220.]])
    raw=np.array([[999.,240.],[999.,260.]])
    experts=np.tile(np.array([180.,210.])[:,None],(1,6))
    p=m.assemble_parent(b,raw,experts)
    assert np.array_equal(p[:,0],b[:,0])
    assert np.allclose(p[:,1],.5*(.75*b[:,1]+.25*raw[:,1])+.5*experts.mean(1))

def test_task_fit_rows_and_query_rows_cannot_overlap():
    m=mod('parents')
    with pytest.raises(ValueError):m.validate_task({'fit':[1,2,3],'query':[3,4]})
    with pytest.raises(ValueError):m.validate_task({'fit':[1,1,2],'query':[4,5]})

def test_request_is_bounded_and_protects_both_pc_lines():
    m=mod('study')
    r={'generation':0,'seeds':[2026093001,2026093002], 'arms':[
        {'id':'pc5','config':{'attention':False,'steps':5},'hypothesis':'test latent refinement'},
        {'id':'apc5','config':{'attention':True,'steps':5},'hypothesis':'test bounded error attention'}]}
    m.validate_request(r)
    with pytest.raises(ValueError):m.validate_request(dict(r,generation=99))
    with pytest.raises(ValueError):m.validate_request(dict(r,arms=r['arms'][:1]))

def test_next_generation_requires_real_hashed_feedback_and_model_edit(tmp_path):
    m=mod('study');c=mod('contracts')
    assert hasattr(m,'validate_lineage'), 'feedback-consumption gate missing'
    records=[]
    for f in ('dev0','dev1'):
        p=tmp_path/'reports'/f'g00_{f}.json';c.write(p,{'generation':0,'fold':f,'status':'completed','source_sha256':{'models.py':'oldmodel'}})
        records.append({'path':str(p.relative_to(tmp_path)),'sha256':c.sha(p)})
    req={'generation':1,'based_on':records,'structural_change':'change task-state coupling, not width','feedback_review':{'observed':'energy improves but Time does not','decision':'test new state prior'}}
    m.validate_lineage(req,tmp_path,'newmodel')
    with pytest.raises(ValueError):m.validate_lineage(req,tmp_path,'oldmodel')
    (tmp_path/records[0]['path']).write_text('{}')
    with pytest.raises(ValueError):m.validate_lineage(req,tmp_path,'newmodel')
