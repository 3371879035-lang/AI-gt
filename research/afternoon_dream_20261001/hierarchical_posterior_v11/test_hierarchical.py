import itertools,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from hierarchical_model import DEFAULT,DOMAINS,HierarchicalModel,optimize,posterior
from test_pair import fixture

class HierarchicalChecks(unittest.TestCase):
    def test_primal_dual_solve_and_stationarity(self):
        rng=np.random.default_rng(21);q=torch.tensor(rng.normal(size=(4,16)),dtype=torch.float64);s=torch.tensor(rng.normal(size=(20,16)),dtype=torch.float64);r=torch.tensor(rng.normal(size=20),dtype=torch.float64)
        pred,w,var=posterior(q,s,r);phi=torch.cat([torch.ones((20,1),dtype=s.dtype),s],1);qq=torch.cat([torch.ones((4,1),dtype=q.dtype),q],1);prior=torch.tensor([.01]+[.1]*16,dtype=q.dtype)
        inverse=torch.diag(1/prior);dual=qq@inverse@phi.T@torch.linalg.solve(phi@inverse@phi.T+20*torch.eye(20,dtype=q.dtype),r)
        torch.testing.assert_close(pred,dual,atol=1e-10,rtol=1e-10);gradient=phi.T@(phi@w-r)/20+prior*w;torch.testing.assert_close(gradient,torch.zeros_like(w),atol=1e-10,rtol=0);self.assertTrue((var>=0).all())
    def test_actual_kernel_receives_query_loss_gradients(self):
        s=torch.randn(18,16,requires_grad=True);q=torch.randn(4,16,requires_grad=True);pred,_,_=posterior(q,s,torch.randn(18));pred.square().mean().backward();self.assertGreater(float(s.grad.norm()),0);self.assertGreater(float(q.grad.norm()),0)
    def test_query_labels_and_features_do_not_train_model(self):
        d=fixture();a=HierarchicalModel(DEFAULT,d,22);optimize(a,2,seed=22);d['query_y'][:]=1e9;d['query_x'][:]=1e9;b=HierarchicalModel(DEFAULT,d,22);optimize(b,2,seed=22)
        for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
    def test_all_eight_graphs_replay(self):
        d=fixture()
        for vals in itertools.product(*DOMAINS.values()):
            g=dict(zip(DOMAINS,vals));m=HierarchicalModel(g,d,22);optimize(m,2,seed=22);m.mix=1.;a=m.predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']);self.assertTrue(np.isfinite(a).all())
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'m.pkl';m.save(p);np.testing.assert_array_equal(a,HierarchicalModel.load(p).predict(d['query_x'],d['query_parent'],d['query_parts'],d['query_ids']))
    def test_prediction_does_not_fit_query_batch(self):
        d=fixture();m=HierarchicalModel(DEFAULT,d,22);optimize(m,2,seed=22);a=m.correction(d['query_x'],d['query_parent'],d['query_parts'])
        b=m.correction(d['query_x'][:1],d['query_parent'][:1],d['query_parts'][:1]);np.testing.assert_allclose(a[:1],b,atol=1e-6,rtol=0)
    def test_context_and_fit_identity_boundary(self):
        d=fixture();d['e0_memory_ids'][0]=d['e0_query_ids'][0]
        with self.assertRaises(ValueError):HierarchicalModel(DEFAULT,d,22)

    def test_zero_prior_exactly_reproduces_previous_model(self):
        from posterior_model import PosteriorModel,optimize as old_opt
        d=fixture()
        for family in ['product','attention']:
            for pc in [False,True]:
                a=HierarchicalModel(dict(family='hierarchical_'+family,prior='zero',pc=pc),d,22)
                b=PosteriorModel(dict(family='posterior_'+family,mode='posterior',input='teacher_context',pc=pc),d,22)
                optimize(a,3,seed=22);old_opt(b,3,seed=22)
                for k,v in a.net.state_dict().items():torch.testing.assert_close(v,b.net.state_dict()[k],rtol=0,atol=0)
                np.testing.assert_array_equal(a.correction(d['query_x'],d['query_parent'],d['query_parts']),b.correction(d['query_x'],d['query_parent'],d['query_parts']))
    def test_learned_prior_receives_real_gradients(self):
        d=fixture();m=HierarchicalModel(DEFAULT,d,22);q,s,qr,sr,_=m.episode_tensors[0]
        out,*_=m.decode(q[:3],s,sr);(out-qr[:3]).abs().mean().backward()
        self.assertTrue(any(v.grad is not None and float(v.grad.norm())>0 for v in m.net.head.parameters()))

if __name__=='__main__':unittest.main(verbosity=2)
