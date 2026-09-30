from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def test_deadline_no_new_after_1800_hard_stop_1900():
    from contracts import check_time
    assert check_time('2026-09-30T17:59:59+08:00',new=True)
    assert not check_time('2026-09-30T18:00:00+08:00',new=True)
    assert check_time('2026-09-30T18:59:59+08:00')
    assert not check_time('2026-09-30T19:00:00+08:00')

def test_target_preservation_and_bad_values():
    from contracts import compose
    p=np.array([[100.123456789,120.987654321],[102.00000002,131.0000004]])
    q=compose(p,np.array([122.,132.]));assert np.array_equal(q[:,0],p[:,0])
    assert np.array_equal(compose(p,p[:,1]),p)
    for bad in ([0.,1.],[np.nan,1.],[1.]):
        with pytest.raises(ValueError):compose(p,np.array(bad))

def test_taskstate_zero_parent_bounds_and_order():
    import torch
    from taskspace import TaskPC
    torch.set_num_threads(1);torch.manual_seed(2)
    m=TaskPC(8,[[0,1],[2,3],[4,5],[6,7]],attention=True,robust=True).double()
    x=torch.randn(11,8,dtype=torch.double);b=torch.full((11,),111.123456789,dtype=torch.double)
    r,a=m(x,b,steps=5)
    assert torch.equal(r,torch.zeros_like(r))
    assert (a['weights']>=.5).all() and (a['weights']<=2.5).all()
    assert torch.allclose(a['weights'].sum(1),torch.full((11,),4.,dtype=torch.double))
    with torch.no_grad():
        for head in m.proposals:head[-1].bias.fill_(.08)
    r,a=m(x,b,steps=5);r2,_=m(x.flip(0),b.flip(0),steps=5)
    assert torch.allclose(r,r2.flip(0),atol=1e-10,rtol=0)
    assert torch.all(a['energy'][:,1:]<=a['energy'][:,:-1]+1e-12)
    assert (r.abs()<=.04).all()
    before={k:v.clone() for k,v in m.state_dict().items()};m(x,b,steps=5)
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())
    loss=r.sum();loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.proposals.parameters())

def test_quadratic_consensus_has_honest_closed_form_control():
    import torch
    from taskspace import consensus
    z=torch.tensor([.005,-.005],dtype=torch.double)
    proposals=torch.tensor([[.02,-.01,.03,.01],[-.02,.01,.0,-.03]],dtype=torch.double)
    w=torch.tensor([[.6,1.4,.8,1.2],[1.,1.,1.,1.]],dtype=torch.double)
    exact=(z+(w*proposals).mean(1))/2
    r,e=consensus(z,proposals,w,steps=60,robust=False)
    assert torch.allclose(r,exact,atol=1e-10,rtol=0)
    assert torch.all(e[:,1:]<=e[:,:-1]+1e-12)

def test_shrinkage_simplex_fits_without_outer_labels():
    from t2 import fit_weights,anchor
    rng=np.random.default_rng(5);p=100+rng.normal(size=(75,7));y=p[:,2]+rng.normal(0,.02,75)
    w,info=fit_weights(p,y,mode='seven')
    assert info['success'] and np.isfinite(w).all()
    assert np.isclose(w.sum(),1) and min(w)>=0 and np.abs(w-anchor()).sum()<=.250001
    assert np.abs(y-p@w).sum()<=np.abs(y-p@anchor()).sum()+1e-5
    w2,_=fit_weights(p,y,mode='blend')
    assert np.allclose(w2[1:],np.repeat((1-w2[0])/6,6))

def test_immutable_pack_checks_leakage_and_integrity(tmp_path):
    from contracts import validate_rows
    validate_rows([1,2,3],[4,5])
    for a,b in [([1,1],[4]),([1,2],[2,4])]:
        with pytest.raises(ValueError):validate_rows(a,b)
