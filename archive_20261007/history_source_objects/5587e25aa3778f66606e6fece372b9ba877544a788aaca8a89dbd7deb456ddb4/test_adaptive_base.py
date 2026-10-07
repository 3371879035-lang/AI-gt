import copy
import pickle
import unittest
import numpy as np
import torch
from adaptive_model import create, risk_update
from test_warm import tiny_checkpoint


class RiskChecks(unittest.TestCase):
    def setUp(self):
        self.cap = dict(experts=[tiny_checkpoint(s) for s in range(7)],
                        parent_identity='tiny-no-real-data', audit_binding=dict(query_truth_present=False))
        rng = np.random.default_rng(31)
        self.x = rng.normal(size=(40,25)); self.x[:,22:24] = [500,120]; self.x[:,24] = 120
        self.y = self.x[:,22:24].copy(); self.y[:,1] += 1+.2*self.x[:,0]
        self.q = self.x[:5].copy()

    def net(self, kind='expand', risk='sam'):
        m = create(dict(kind=kind, risk=risk, method='risk_t2', rho=.05, max_steps=2))
        m.bind_capsule(self.cap)
        return m

    def test_quadratic_second_gradient_and_radius(self):
        p = torch.nn.Parameter(torch.tensor([.2,-.3], dtype=torch.float64))
        H = torch.tensor([[.4,.1],[.1,.6]],dtype=torch.float64)
        g = H@p.detach(); delta = .05*g/torch.linalg.vector_norm(g)
        expected = p.detach().clone()-.1*(H@(p.detach()+delta))
        o = torch.optim.SGD([p],lr=.1)
        r = risk_update([p],o,lambda:.5*p@H@p,'sam',.05)
        torch.testing.assert_close(p,expected,atol=1e-14,rtol=0)
        self.assertAlmostEqual(r['perturbation_norm'],.05,14)
        self.assertTrue(r['exact_restore'])

    def test_exception_restores_exact_original_parameters(self):
        p = torch.nn.Parameter(torch.tensor([.17,-.321],dtype=torch.float32)); old=p.detach().clone()
        calls=[0]
        def closure():
            calls[0]+=1
            if calls[0]==2: raise RuntimeError('injected second loss failure')
            return p.square().sum()
        with self.assertRaises(RuntimeError):risk_update([p],torch.optim.AdamW([p],lr=.01),closure)
        self.assertTrue(torch.equal(p,old))

    def test_unused_parameter_not_perturbed_or_decayed(self):
        p=torch.nn.Parameter(torch.tensor([.2])); unused=torch.nn.Parameter(torch.tensor([12.]))
        old=unused.detach().clone()
        risk_update([p,unused],torch.optim.AdamW([p,unused],lr=.01,weight_decay=.1),lambda:p.square().sum())
        self.assertTrue(torch.equal(unused,old)); self.assertIsNone(unused.grad)

    def test_zero_gradient_zero_perturbation(self):
        p=torch.nn.Parameter(torch.zeros(2)); r=risk_update([p],torch.optim.SGD([p],lr=.1),lambda:p.square().sum())
        self.assertEqual(r['perturbation_norm'],0); self.assertTrue(torch.equal(p,torch.zeros(2)))

    def test_rho_zero_exact_single_adamw(self):
        a=torch.nn.Parameter(torch.tensor([.12,-.32])); b=torch.nn.Parameter(a.detach().clone())
        ao=torch.optim.AdamW([a],lr=.003,weight_decay=.003); bo=torch.optim.AdamW([b],lr=.003,weight_decay=.003)
        for _ in range(3):
            risk_update([a],ao,lambda:a.square().sum(),'sam',0)
            bo.zero_grad(); b.square().sum().backward();torch.nn.utils.clip_grad_norm_([b],1);bo.step()
        self.assertTrue(torch.equal(a,b))

    def test_two_step_matches_two_ordinary_updates(self):
        a=torch.nn.Parameter(torch.tensor([.12,-.32])); b=torch.nn.Parameter(a.detach().clone())
        ao=torch.optim.AdamW([a],lr=.003,weight_decay=.003); bo=torch.optim.AdamW([b],lr=.003,weight_decay=.003)
        r=risk_update([a],ao,lambda:a.square().sum(),'two_step')
        for _ in range(2):
            bo.zero_grad(); b.square().sum().backward();torch.nn.utils.clip_grad_norm_([b],1);bo.step()
        self.assertTrue(torch.equal(a,b));self.assertEqual(r['optimizer_steps'],2)

    def test_zero_epoch_retains_full_parent_pair(self):
        for kind in ('continue','expand'):
            m=self.net(kind);m.fit(self.x,self.y,fixed=0,seed=11)
            np.testing.assert_array_equal(m.predict(self.q),self.q[:,22:24])

    def test_sam_actual_updates_and_frozen_reference(self):
        m=self.net();h=m.fit(self.x,self.y,fixed=2,seed=11)
        self.assertGreater(h['curves'][-1]['mean_expert_delta_RMS'],0)
        self.assertGreater(h['curves'][-1]['new_state_norm'],0)
        self.assertTrue(h['curves'][-1]['all_perturbations_restored_exact'])
        self.assertTrue(all(not p.requires_grad for p in m.references.parameters()))
        self.assertTrue(torch.equal(m.references[0].par('median_head.weight'),self.cap['experts'][0]['state_dict']['median_head.weight']))

    def test_fixed_physically_ignores_selection(self):
        class Poison:
            def __iter__(self): raise AssertionError('Query labels accessed')
        a=self.net();b=self.net()
        a.fit(self.x,self.y,fixed=2,seed=11,selection=Poison());b.fit(self.x,self.y,fixed=2,seed=11)
        np.testing.assert_array_equal(a.predict(self.q),b.predict(self.q))

    def test_selection_targets_never_change_fit_trajectory(self):
        a=self.net();b=self.net()
        ah=a.fit(self.x,self.y,selection=(self.q,self.y[:5]),seed=11)
        bh=b.fit(self.x,self.y,selection=(self.q,self.y[:5]*1.1),seed=11)
        for ac,bc in zip(ah['curves'],bh['curves']):
            for key in ('training','new_state_norm','mean_expert_delta_RMS','cumulative_optimizer_updates'):
                self.assertEqual(ac[key],bc[key])

    def test_iron_exact_and_serialized_model_exact(self):
        m=self.net();m.fit(self.x,self.y,fixed=2,seed=11);p=m.predict(self.q)
        np.testing.assert_array_equal(p[:,0],self.q[:,22])
        np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(m,protocol=5)).predict(self.q))

    def test_capsule_truth_rejected(self):
        bad=copy.deepcopy(self.cap);bad['query_y']=[1]
        with self.assertRaises(ValueError):self.net().bind_capsule(bad)

    def test_seed_replays_new_training_mechanism(self):
        a=self.net();b=self.net();a.fit(self.x,self.y,fixed=2,seed=11);b.fit(self.x,self.y,fixed=2,seed=11)
        np.testing.assert_array_equal(a.predict(self.q),b.predict(self.q))


if __name__=='__main__':unittest.main()
