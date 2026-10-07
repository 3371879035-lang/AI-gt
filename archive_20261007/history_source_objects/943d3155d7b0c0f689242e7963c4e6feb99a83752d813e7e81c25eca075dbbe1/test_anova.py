import importlib.util
import itertools
from pathlib import Path
import pickle
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from anova_model import create,ANOVAPrior,elementary_kernels,recommended_configs


def fixture():
    rng=np.random.default_rng(104)
    x=rng.normal(size=(24,22))
    t=100+3*x[:,0]+4*x[:,1]*x[:,2]
    i=300+3*x[:,4]+.4*(t-100)
    return x,np.column_stack([i,t])


class TestANOVA(unittest.TestCase):
    def test_recommended_configs_are_distinct_json_mechanisms(self):
        import json
        configs=recommended_configs()
        self.assertEqual(len(configs),4)
        self.assertEqual(len({cfg['id'] for cfg in configs}),4)
        self.assertEqual(json.loads(json.dumps(configs)),configs)
        self.assertEqual(configs[0]['method'],'gaussian_control')
        self.assertEqual([c['anova_order'] for c in configs[1:]],[1,2,3])

    def test_actual_gaussian_control_byte_exact(self):
        from robust_kernel_model import GaussianControl
        x,y=fixture()
        cfg=dict(method='gaussian_control',kernel='imq',order=2,coupling='learned',max_steps=100)
        old,new=GaussianControl(cfg),create(cfg)
        old.fit(x,y,fixed=2,selection=(x[:2],y[:2]),seed=4)
        new.fit(x,y,fixed=2,selection={'invalid':None},seed=4)
        np.testing.assert_array_equal(old.predict(x),new.predict(x))

    def test_elementary_polynomials_match_enumeration(self):
        rng=np.random.default_rng(2)
        v=torch.tensor(rng.uniform(.1,.9,size=(3,4,5)),dtype=torch.float64)
        result=elementary_kernels(v,3)
        for order in range(1,4):
            terms=[v[...,list(fields)].prod(-1) for fields in itertools.combinations(range(5),order)]
            expected=torch.stack(terms).mean(0)
            torch.testing.assert_close(result[order-1],expected,atol=1e-12,rtol=1e-12)

    def test_covariance_psd_and_nystrom_psd(self):
        x,y=fixture()
        for order in (1,2,3):
            net=ANOVAPrior(x,{'anova_order':order,'task_ard':True,'inducing':8},0)
            z=net.standard(x)
            k=net.covariance(z,z).detach().numpy()
            self.assertGreaterEqual(np.linalg.eigvalsh(k).min(),-1e-10)
            phi=net.features(z).detach().numpy()
            self.assertGreaterEqual(np.linalg.eigvalsh(phi@phi.T).min(),-1e-10)
            self.assertEqual(len(set(net.landmark_idx.tolist())),8)

    def test_kernel_derivative_finite_difference(self):
        x,y=fixture()
        net=ANOVAPrior(x,{'anova_order':3,'task_ard':True,'inducing':8},0)
        a=net.standard(x[:3])
        b=net.standard(x[3:6])
        objective=net.covariance(a,b).sum()
        objective.backward()
        analytic=float(net.log_length.grad[0])
        original=float(net.log_length.detach()[0])
        with torch.no_grad():
            net.log_length[0]=original+1e-5
            upper=float(net.covariance(a,b).sum())
            net.log_length[0]=original-1e-5
            lower=float(net.covariance(a,b).sum())
            net.log_length[0]=original
        self.assertAlmostEqual(analytic,(upper-lower)/2e-5,places=8)

    def test_fixed_query_blind_and_save_load(self):
        x,y=fixture()
        cfg=dict(anova_order=2,task_ard=True,inducing=8,max_steps=100)
        a,b=create(cfg),create(cfg)
        ra=a.fit(x,y,fixed=2,selection=(x[:4],y[:4]),seed=2)
        rb=b.fit(x,y,fixed=2,selection={'garbage':None},seed=2)
        np.testing.assert_array_equal(a.predict(x),b.predict(x))
        for first,second in zip(a.nets,b.nets):
            np.testing.assert_array_equal(first.landmarks.numpy(),second.landmarks.numpy())
        restored=pickle.loads(pickle.dumps(a))
        np.testing.assert_array_equal(a.predict(x),restored.predict(x))
        self.assertTrue((a.predict(x)>0).all())
        self.assertEqual(ra['steps'],2)

    def test_selection_changes_no_training_trajectory(self):
        x,y=fixture()
        cfg=dict(anova_order=3,task_ard=True,inducing=8,max_steps=10)
        a,b=create(cfg),create(cfg)
        ra=a.fit(x[:18],y[:18],selection=(x[18:],y[18:]),seed=2)
        rb=b.fit(x[:18],y[:18],selection=(1000*x[18:],2*y[18:]),seed=2)
        for u,v in zip(ra['curves'],rb['curves']):
            self.assertEqual(u['fit_marginal_objective'],v['fit_marginal_objective'])
            self.assertEqual(u['training'],v['training'])
            self.assertEqual(u['order_variance'],v['order_variance'])
            self.assertEqual(u['lengthscales'],v['lengthscales'])
        best=max(ra['curves'],key=lambda r:r['selection']['score'])['step']
        self.assertEqual(ra['steps'],best)
        fixed=create(cfg)
        fixed.fit(x[:18],y[:18],fixed=ra['steps'],seed=2)
        np.testing.assert_array_equal(a.predict(x),fixed.predict(x))


if __name__=='__main__':
    unittest.main(verbosity=2)
