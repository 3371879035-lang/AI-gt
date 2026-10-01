import numpy as np
import torch
import test_adaptive_base as basic
from adaptive_model import create,risk_update


class AdaptiveChecks(basic.RiskChecks):
    def net(self,kind='expand',risk='asam'):
        m=create(dict(kind=kind,risk=risk,method='adaptive_t2',rho=.05,max_steps=2))
        m.bind_capsule(self.cap)
        return m

    def test_anisotropic_primary_equation_and_measured_radius(self):
        p=torch.nn.Parameter(torch.tensor([.2,-.3],dtype=torch.float64))
        H=torch.tensor([[.4,.1],[.1,.6]],dtype=torch.float64)
        old=p.detach().clone();g=H@old;scale=old.abs()+.01
        delta=.05*scale.square()*g/torch.linalg.vector_norm(scale*g)
        expected=old-.1*(H@(old+delta))
        info=risk_update([p],torch.optim.SGD([p],lr=.1),lambda:.5*p@H@p,'asam',.05)
        torch.testing.assert_close(p,expected,atol=1e-14,rtol=0)
        self.assertAlmostEqual(info['normalized_neighborhood_radius'],.05,14)
        self.assertNotAlmostEqual(info['perturbation_norm'],.05,8)

    def test_zero_parameter_scale_has_stability_offset(self):
        p=torch.nn.Parameter(torch.zeros(1,dtype=torch.float64));old=p.detach().clone()
        info=risk_update([p],torch.optim.SGD([p],lr=.1),lambda:(p-.2).square().sum(),'asam',.05)
        self.assertGreater(info['perturbation_norm'],0)
        self.assertAlmostEqual(info['normalized_neighborhood_radius'],.05,14)
        self.assertFalse(torch.equal(p,old))

    def test_ASAM_exception_restores_exact(self):
        p=torch.nn.Parameter(torch.tensor([.2,-.3]));old=p.detach().clone();calls=[0]
        def closure():
            calls[0]+=1
            if calls[0]==2:raise RuntimeError('injected')
            return p.square().sum()
        with self.assertRaises(RuntimeError):risk_update([p],torch.optim.AdamW([p],lr=.01),closure,'asam',.05)
        self.assertTrue(torch.equal(p,old))

    def test_normalized_radius_and_old_Iron_in_actual_trainer(self):
        m=self.net();h=m.fit(self.x,self.y,fixed=2,seed=11)
        self.assertAlmostEqual(h['curves'][-1]['epoch_normalized_neighborhood_radius'],.05,7)
        np.testing.assert_array_equal(m.predict(self.q)[:,0],self.q[:,22])
