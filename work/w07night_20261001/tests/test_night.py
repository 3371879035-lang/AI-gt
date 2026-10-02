import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def test_time_contract_single_source():
    from night import allowed
    d='2026-10-02T22:00:00+08:00'
    assert allowed(d,'2026-10-02T21:59:59+08:00')
    assert not allowed(d,d)
    assert not allowed(d,'2026-10-02T14:00:00+00:00')
    with pytest.raises(ValueError):allowed(d,'2026-10-02T13:00:00')


def test_w07_index_formula_and_baseline_lineage():
    from night import combine
    x=np.arange(76,dtype=float).reshape(4,19)+100
    b=np.array([110.,120.,130.,140.]);base=list(range(7));top=[7,8,5,9,10,6,11,12,13,14,15,16,0,17,18,2]
    raw=combine(b,x,base,top)
    assert np.array_equal(raw,.35*b+.15*x[:,base].mean(1)+.5*x[:,top].mean(1))
    with pytest.raises(ValueError):combine(b,x[:,:18],base,top)


def test_calibration_and_composition():
    from night import calibrate,compose
    fit=np.array([10.,20.]);ref=np.array([9.,17.]);q=np.array([30.,40.])
    out,c=calibrate(fit,ref,q);assert c==2 and np.array_equal(out,q-2)
    p=np.array([[123.123456789,50.],[120.,55.]])
    cp=compose(p,p[:,1]);assert np.array_equal(cp,p)
    with pytest.raises(ValueError):compose(p,np.array([np.nan,3]))


def test_parent_rows_exclude_stop_and_outer():
    from night import validate_job
    validate_job({'fit':[1,2],'query':[3]},[1,2,3,4],[1,2],role='inner_oof')
    with pytest.raises(ValueError):validate_job({'fit':[1,3],'query':[4]},[1,2,3,4],[1,2],role='inner_oof')
    with pytest.raises(ValueError):validate_job({'fit':[1,2],'query':[2]},[1,2],[1,2],role='outer')


def _components(parent,x):
    p=np.asarray(parent,float);x=np.asarray(x,float)
    d1=.02*np.tanh(x[:,0]);d2=.015*np.tanh(x[:,1]);d3=-(.35*d1+.15*d2)/.5
    c=p[:,None]*(1+np.column_stack([d1,d2,d3]))
    assert np.allclose(c@np.array([.35,.15,.5]),p,rtol=0,atol=1e-10)
    return c


def test_component_mixture_zero_state_exact_parent_and_positive_weights():
    import torch
    from model import ConditionalMixerPC
    torch.set_num_threads(1);torch.manual_seed(42)
    m=ConditionalMixerPC(8,[[0,1],[2,3],[4,5],[6,7]],attention=False).double().eval()
    x=torch.randn(7,8,dtype=torch.double);p=torch.ones(7,dtype=torch.double)*100
    c=torch.tensor(_components(p.numpy(),x.numpy()),dtype=torch.double)
    r,a=m(x,c,p,steps=0)
    assert torch.allclose(r,torch.zeros_like(r),atol=1e-8,rtol=0)
    assert torch.allclose(a['weights'].sum(1),torch.ones(7,dtype=torch.double),atol=1e-8,rtol=0)
    assert (a['weights']>0).all()


def test_conditional_state_inference_and_parameters_fixed():
    import torch
    from model import ConditionalMixerPC
    torch.set_num_threads(1);torch.manual_seed(7)
    m=ConditionalMixerPC(8,[[0,1],[2,3],[4,5],[6,7]],attention=True).double().eval()
    # Make the latent state observable by the disagreement decoder without
    # changing model parameters during free inference.
    with torch.no_grad():m.decoder[-1].weight[:,4:].fill_(.15)
    x=torch.randn(7,8,dtype=torch.double);p=torch.ones(7,dtype=torch.double)*100;c=torch.tensor(_components(p.numpy(),x.numpy()),dtype=torch.double)
    before={k:v.clone() for k,v in m.state_dict().items()}
    r,a=m(x,c,p,steps=3);rr,_=m(x.flip(0),c.flip(0),p,steps=3)
    assert torch.allclose(r,rr.flip(0),atol=1e-10,rtol=0)
    rs,_=m(x[:1],c[:1],p[:1],steps=3);assert torch.allclose(r[:1],rs,atol=1e-10,rtol=0)
    assert torch.all(a['energy'][:,1:]<=a['energy'][:,:-1]+1e-10)
    assert (a['precision']>=.5).all() and (a['precision']<=2.0).all()
    assert torch.allclose(a['precision'].sum(1),torch.ones(7,dtype=torch.double)*3)
    assert (r.abs()<=.04).all()
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())


def test_target_is_not_an_inference_argument_and_bad_components_rejected():
    import torch,inspect
    from model import ConditionalMixerPC,_validate_components
    assert 'target' not in inspect.signature(ConditionalMixerPC.forward).parameters
    p=np.ones(3)*100;c=np.ones((3,3))*100
    _validate_components(c,p)
    with pytest.raises(ValueError):_validate_components(c+1,p)


def test_actual_fit_roundtrip(tmp_path):
    from model import fit,evaluate,load
    rng=np.random.default_rng(5);x=rng.normal(size=(56,8));p=np.ones(56)*100;c=_components(p,x)
    # A learnable conditional routing signal: feature sign chooses which frozen
    # component is closer to the target; the frozen parent itself stays at 100.
    y=np.where(x[:,0]>0,c[:,0],c[:,2])
    groups=[[0,1],[2,3],[4,5],[6,7]];cfg={'attention':True,'steps':3,'aux':.01}
    m,s=fit(x[:40],y[:40],p[:40],c[:40],groups,cfg,71,epochs=2)
    q,_=evaluate(m,s,x[40:],p[40:],c[40:]);import torch
    torch.save({'weights':m.state_dict(),'state':s},tmp_path/'m.pt')
    m2,s2=load(tmp_path/'m.pt');q2,_=evaluate(m2,s2,x[40:],p[40:],c[40:])
    assert np.array_equal(q,q2) and np.isfinite(q).all()


def test_target_risk_pc_moves_toward_lower_predicted_risk_without_targets():
    import torch,inspect
    from model import ConditionalMixerPC
    torch.set_num_threads(1);torch.manual_seed(19)
    m=ConditionalMixerPC(8,[[0,1],[2,3],[4,5],[6,7]],attention=False,risk_pc=True).double().eval()
    assert 'target' not in inspect.signature(ConditionalMixerPC.forward).parameters
    # Force a deterministic risk ordering; free inference still receives only x/components/parent.
    with torch.no_grad():
        m.risk_head.weight.zero_()
        m.risk_head.bias.copy_(torch.tensor([-2.0,0.0,2.0],dtype=torch.double))
    x=torch.randn(9,8,dtype=torch.double);p=torch.ones(9,dtype=torch.double)*100
    c=torch.tensor(_components(p.numpy(),x.numpy()),dtype=torch.double)
    before={k:v.clone() for k,v in m.state_dict().items()}
    _,a0=m(x,c,p,steps=0);_,a3=m(x,c,p,steps=3)
    assert torch.all(a3['energy'][:,-1] <= a3['energy'][:,0] + 1e-12)
    # Lower predicted risk for component 0 must attract mass relative to component 2.
    assert float((a3['weights'][:,0]-a0['weights'][:,0]).mean()) > 0
    assert float((a3['weights'][:,2]-a0['weights'][:,2]).mean()) < 0
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())


def test_target_risk_fit_checkpoint_roundtrip(tmp_path):
    import torch
    from model import fit,evaluate,load
    rng=np.random.default_rng(17);x=rng.normal(size=(64,8));p=np.ones(64)*100;c=_components(p,x)
    y=np.where(x[:,0]>0,c[:,0],c[:,2])
    groups=[[0,1],[2,3],[4,5],[6,7]]
    cfg={'attention':False,'steps':3,'aux':.01,'risk_pc':True,'risk_aux':.01}
    m,state=fit(x[:48],y[:48],p[:48],c[:48],groups,cfg,91,epochs=2)
    q,a=evaluate(m,state,x[48:],p[48:],c[48:])
    assert 'risk' in a and a['risk'].shape==(16,3)
    path=tmp_path/'risk.pt';torch.save({'weights':m.state_dict(),'state':state},path)
    m2,s2=load(path);q2,a2=evaluate(m2,s2,x[48:],p[48:],c[48:])
    assert np.array_equal(q,q2) and np.array_equal(a['risk'],a2['risk'])


def test_common_error_specialist_exact_parent_fallback_and_roundtrip(tmp_path):
    from model import fit_common_error,evaluate_common,save_common,load_common
    rng=np.random.default_rng(31);x=rng.normal(size=(80,8));p=np.ones(80)*100;c=_components(p,x)
    # Shared error not representable by choosing one component alone.
    y=p*np.exp(.006*np.tanh(x[:,0]+.5*x[:,4]))
    groups=[[0,1],[2,3],[4,5],[6,7]]
    state=fit_common_error(x[:56],y[:56],p[:56],c[:56],groups)
    q0,diag0=evaluate_common(state,x[56:],p[56:],c[56:],alpha=0.0)
    q1,diag1=evaluate_common(state,x[56:],p[56:],c[56:],alpha=1.0)
    assert np.array_equal(q0,p[56:]) and np.isfinite(q1).all()
    assert np.max(np.abs(diag1['log_correction']))<=0.03+1e-12
    path=tmp_path/'common.json';save_common(path,state);state2=load_common(path)
    q2,diag2=evaluate_common(state2,x[56:],p[56:],c[56:],alpha=1.0)
    assert np.array_equal(q1,q2) and np.array_equal(diag1['log_correction'],diag2['log_correction'])


def test_common_error_alpha_selection_can_fallback_exactly():
    from model import select_common_alpha
    y=np.array([100.,100.,100.]);p=np.array([99.,101.,100.])
    bad=np.array([80.,120.,100.])
    a,meta=select_common_alpha(y,p,bad)
    assert a==0.0 and meta['selected_wmape']==meta['parent_wmape']


def test_r09_transfer_exact_zero_and_roundtrip(tmp_path):
    import inspect
    from model import R09TransferResidual,fit_transfer,evaluate_transfer,save_transfer,load_transfer
    rng=np.random.default_rng(41);x=rng.normal(size=(72,8));anchor=np.ones(72)*98.;parent=np.ones(72)*100.
    y=anchor*np.exp(.02*np.tanh(x[:,0]))
    m0=R09TransferResidual(8,41).double()
    state0={'family':'g05_matched_r09_transfer','feature_count':8,'seed':41,'center':x.mean(0).tolist(),'scale':np.maximum(x.std(0),1e-6).tolist(),'gain':.01,'width':16,'transfer_weight':1.0}
    q0,d0=evaluate_transfer(m0,state0,x[:8],anchor[:8],parent[:8])
    assert np.array_equal(q0,parent[:8]) and np.all(d0['additive_correction']==0)
    assert 'target' not in inspect.signature(evaluate_transfer).parameters
    m,st=fit_transfer(x[:56],y[:56],anchor[:56],41,epochs=2)
    q,_=evaluate_transfer(m,st,x[56:],anchor[56:],parent[56:])
    path=tmp_path/'r09.pt';save_transfer(path,m,st);m2,st2=load_transfer(path)
    q2,_=evaluate_transfer(m2,st2,x[56:],anchor[56:],parent[56:])
    assert np.array_equal(q,q2) and np.isfinite(q).all()
