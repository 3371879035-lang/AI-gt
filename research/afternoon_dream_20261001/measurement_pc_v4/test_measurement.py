import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from measurement_model import gaussian_nll,gaussian_map,weighted_median,MeasurementModel,DEFAULT,fit,optimize

def fixture():
    r=np.random.default_rng(12);n=18;q=4;x=r.normal(size=(n,22));y=125+r.normal(size=n);p=y+r.normal(size=n)
    d={'fit_x':x,'fit_y':y,'fit_parent':p,'fit_parts':p[:,None]+r.normal(size=(n,8)),
       'fit_ids':np.arange(n).astype(str),'fit_sizes':np.full(n,12.),'query_x':r.normal(size=(q,22)),
       'query_y':125+r.normal(size=q),'query_parent':125+r.normal(size=q),'query_parts':125+r.normal(size=(q,8)),
       'query_ids':np.arange(100,100+q).astype(str)}
    for k in ('x','y','parent','parts','ids','sizes'):d['aug_'+k]=np.concatenate([d['fit_'+k]]*3)
    d['aug_sizes']=np.r_[np.full(n,12.),np.full(n,9.),np.full(n,14.)];d['reference_prediction']=d['query_parent'].copy()
    return d

class MeasurementChecks(unittest.TestCase):
    def test_correlated_likelihood_matches_full_covariance(self):
        torch.manual_seed(2);diag=torch.rand(5,8,dtype=torch.float64)+.2;shared=torch.rand(5,dtype=torch.float64);error=torch.randn(5,8,dtype=torch.float64)
        cov=torch.diag_embed(diag)+shared[:,None,None]*torch.ones(5,8,8,dtype=torch.float64)
        expected=.5*(torch.einsum('bi,bij,bj->b',error,torch.linalg.inv(cov),error)+torch.linalg.slogdet(cov)[1])
        torch.testing.assert_close(gaussian_nll(error,diag,shared),expected,rtol=1e-9,atol=1e-9)
    def test_map_is_exact_latent_energy_optimum(self):
        c=torch.tensor([[1.,2.,3.]],dtype=torch.float64);d=torch.tensor([[.3,.8,1.]],dtype=torch.float64);shared=torch.tensor([.5],dtype=torch.float64)
        prior=torch.tensor([-.4],dtype=torch.float64);pv=torch.tensor([.7],dtype=torch.float64)
        out,_=gaussian_map(c,d,shared,prior,pv);latent=out.detach().requires_grad_()
        energy=gaussian_nll(c-latent[:,None],d,shared)+.5*(latent-prior).square()/pv
        gradient=torch.autograd.grad(energy.sum(),latent)[0];torch.testing.assert_close(gradient,torch.zeros_like(gradient),rtol=0,atol=1e-9)
    def test_weighted_median_minimizes_laplace_energy(self):
        values=torch.tensor([[5.,-1.,3.,9.]]);weights=torch.tensor([[1.,2.,4.,1.]])
        median=weighted_median(values,weights);energy=((values-median[:,None]).abs()*weights).sum()
        for delta in (-2.,-1.,1.,2.):self.assertGreaterEqual(float(((values-(median+delta)[:,None]).abs()*weights).sum()),float(energy))
    def test_families_heads_train_and_replay(self):
        for family in ('measurement_gate','measurement_attention'):
            for head in ('joint_energy','debiased_median'):
                d=fixture();g=dict(DEFAULT,family=family,head=head,input='observed_contrast');m,r=fit(g,d,71,2);m.mix=1.
                p=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);self.assertTrue(np.isfinite(p).all())
                with tempfile.TemporaryDirectory() as td:
                    path=Path(td)/'m.pkl';m.save(path)
                    np.testing.assert_array_equal(p,MeasurementModel.load(path).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
    def test_query_answer_cannot_affect_measurement_training(self):
        d=fixture();a=MeasurementModel(DEFAULT,d,72);optimize(a,2,seed=72);a.mix=1.
        d['query_y'][:]=1e9;b=MeasurementModel(DEFAULT,d,72);optimize(b,2,seed=72);b.mix=1.
        np.testing.assert_array_equal(a.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']),b.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
    def test_self_query_rejected(self):
        d=fixture();m=MeasurementModel(DEFAULT,d,73)
        with self.assertRaises(ValueError):m.predict(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1],d['fit_ids'][:1])

if __name__=='__main__':unittest.main(verbosity=2)
