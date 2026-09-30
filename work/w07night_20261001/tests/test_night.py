import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def test_time_contract_single_source():
    from night import allowed
    d='2026-10-01T10:00:00+08:00'
    assert allowed(d,'2026-10-01T09:59:59+08:00')
    assert not allowed(d,d)
    assert not allowed(d,'2026-10-01T02:00:00+00:00')
    with pytest.raises(ValueError):allowed(d,'2026-10-01T01:00:00')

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

def test_conditional_state_inference_and_parameters_fixed():
    import torch
    from model import ConditionalPC
    torch.set_num_threads(1);torch.manual_seed(42)
    m=ConditionalPC(8,[[0,1],[2,3],[4,5],[6,7]],attention=True).double().eval()
    with torch.no_grad():m.decoder.weight[:,-1].fill_(.2)
    x=torch.randn(7,8,dtype=torch.double);p=torch.ones(7,dtype=torch.double)*100
    before={k:v.clone() for k,v in m.state_dict().items()}
    r,a=m(x,p,steps=3); rr,_=m(x.flip(0),p,steps=3)
    assert torch.allclose(r,rr.flip(0),atol=1e-10,rtol=0)
    rs,_=m(x[:1],p[:1],steps=3);assert torch.allclose(r[:1],rs,atol=1e-10,rtol=0)
    assert torch.all(a['energy'][:,1:]<=a['energy'][:,:-1]+1e-10)
    assert (a['precision']>=.5).all() and (a['precision']<=2.5).all()
    assert torch.allclose(a['precision'].sum(1),torch.ones(7,dtype=torch.double)*4)
    assert (r.abs()<=.04).all()
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())

def test_target_is_not_an_inference_argument_and_zero_step_initial_parent():
    import torch,inspect
    from model import ConditionalPC
    assert 'target' not in inspect.signature(ConditionalPC.forward).parameters
    m=ConditionalPC(8,[[0,1],[2,3],[4,5],[6,7]])
    r,_=m(torch.randn(3,8),torch.ones(3)*100,steps=0)
    assert torch.equal(r,torch.zeros_like(r))

def test_actual_fit_roundtrip(tmp_path):
    from model import fit,evaluate,load
    rng=np.random.default_rng(5);x=rng.normal(size=(56,8));p=np.ones(56)*100;y=p*np.exp(.01*x[:,0])
    groups=[[0,1],[2,3],[4,5],[6,7]];cfg={'attention':False,'steps':3,'aux':.01}
    m,s=fit(x[:40],y[:40],p[:40],groups,cfg,71,epochs=2)
    q,_=evaluate(m,s,x[40:],p[40:]);import torch
    torch.save({'weights':m.state_dict(),'state':s},tmp_path/'m.pt')
    m2,s2=load(tmp_path/'m.pt');q2,_=evaluate(m2,s2,x[40:],p[40:])
    assert np.array_equal(q,q2) and np.isfinite(q).all()
