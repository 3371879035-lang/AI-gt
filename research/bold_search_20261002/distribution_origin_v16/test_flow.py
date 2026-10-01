import math
import pickle
import unittest
import numpy as np
import torch
from flow_model import (rqs, identity_shape, spline_parameters, BINS, BOUND, DTYPE,
                   DensityNetwork, create, recommended_configs, FitStandardizer)


class FlowChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.v = torch.linspace(-5, 5, 501, dtype=DTYPE)
        self.raw = identity_shape(())+torch.randn(3*BINS-1, dtype=DTYPE)*.3
        rng = np.random.default_rng(7)
        self.x = rng.normal(size=(48, 24)); self.x[:, 22:] = rng.uniform(90, 160, (48, 2))
        self.y = self.x[:, 22:]*np.exp(rng.normal(0, .07, (48, 2)))

    def test_identity_forward(self):
        p, lj = rqs(self.v, identity_shape(()))
        torch.testing.assert_close(p, self.v, atol=2e-15, rtol=0)
        torch.testing.assert_close(lj, torch.zeros_like(lj), atol=2e-15, rtol=0)

    def test_identity_inverse(self):
        p, lj = rqs(self.v, identity_shape(()), True)
        torch.testing.assert_close(p, self.v, atol=2e-15, rtol=0)
        self.assertLess(float(lj.abs().max()), 2e-15)

    def test_roundtrip(self):
        y, a = rqs(self.v, self.raw); x, b = rqs(y, self.raw, True)
        torch.testing.assert_close(x, self.v, atol=2e-13, rtol=0)
        torch.testing.assert_close(a+b, torch.zeros_like(a), atol=2e-13, rtol=0)

    def test_inverse_forward(self):
        z, _ = rqs(self.v, self.raw, True)
        torch.testing.assert_close(rqs(z, self.raw)[0], self.v, atol=2e-13, rtol=0)

    def test_jacobian_autograd(self):
        x = torch.linspace(-2.97, 2.97, 79, dtype=DTYPE, requires_grad=True)
        y, lj = rqs(x, self.raw)
        derivative = torch.autograd.grad(y.sum(), x)[0]
        torch.testing.assert_close(derivative.log(), lj, atol=1e-12, rtol=1e-12)

    def test_inverse_jacobian_autograd(self):
        y = torch.linspace(-2.97, 2.97, 79, dtype=DTYPE, requires_grad=True)
        z, lj = rqs(y, self.raw, True)
        derivative = torch.autograd.grad(z.sum(), y)[0]
        torch.testing.assert_close(derivative.log(), lj, atol=1e-12, rtol=1e-12)

    def test_parameter_gradcheck(self):
        v = torch.tensor([-.47, .18, 1.29], dtype=DTYPE, requires_grad=True)
        raw = self.raw.clone().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda a,b:rqs(a,b)[0], (v,raw), atol=1e-5))

    def test_inverse_parameter_gradcheck(self):
        v = torch.tensor([-.47, .18, 1.29], dtype=DTYPE, requires_grad=True)
        raw = self.raw.clone().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda a,b:rqs(a,b,True)[0], (v,raw), atol=1e-5))

    def test_monotone(self):
        y, _ = rqs(self.v, self.raw)
        self.assertTrue(bool((y.diff() > 0).all()))

    def test_parameters_positive_mass(self):
        w,h,x,y,d = spline_parameters(self.raw)
        self.assertTrue(bool((w>0).all() and (h>0).all() and (d>0).all()))
        self.assertAlmostEqual(float(w.sum()), 6., places=12)
        self.assertAlmostEqual(float(h.sum()), 6., places=12)

    def test_endpoints_tails(self):
        x = torch.tensor([-8., -3., 3., 9.], dtype=DTYPE, requires_grad=True)
        y, lj = rqs(x, self.raw)
        torch.testing.assert_close(y, x, atol=1e-14, rtol=0)
        torch.testing.assert_close(lj, torch.zeros_like(lj), atol=1e-14, rtol=0)

    def test_knot_continuity(self):
        _,_,x,y,_ = spline_parameters(self.raw)
        torch.testing.assert_close(rqs(x,self.raw)[0], y, atol=1e-12, rtol=0)

    def test_density_normalization(self):
        y = torch.linspace(-8,8,16001,dtype=DTYPE)
        z, lj = rqs(y,self.raw,True)
        density = (-.5*z.square()-.5*math.log(2*math.pi)+lj).exp()
        self.assertLess(abs(float(torch.trapezoid(density,y))-1), 2e-5)

    def test_median_CDF(self):
        zero = torch.tensor([0.], dtype=DTYPE)
        median, _ = rqs(zero,self.raw)
        z,_ = rqs(median,self.raw,True)
        self.assertAlmostEqual(float(.5*(1+torch.erf(z/math.sqrt(2)))[0]), .5, places=12)

    def test_batch_broadcast(self):
        value = torch.zeros(7,2,dtype=DTYPE)
        shape = identity_shape((7,2))
        self.assertEqual(rqs(value,shape)[0].shape, (7,2))

    def test_gaussian_shape_limit(self):
        z = torch.zeros(6,22,dtype=DTYPE); target=torch.linspace(-.2,.2,6,dtype=DTYPE)[:,None]
        a=DensityNetwork(1,'gaussian',np.array([.1]),np.array([0.]))
        b=DensityNetwork(1,'shared',np.array([.1]),np.array([0.]))
        torch.testing.assert_close(a.nll(z,target,target),b.nll(z,target,target),atol=1e-12,rtol=0)

    def test_target_jacobian(self):
        n=DensityNetwork(1,'gaussian',np.array([.1]),np.array([0.]))
        z=torch.zeros(2,22,dtype=DTYPE); t=torch.zeros(2,1,dtype=DTYPE)
        torch.testing.assert_close(n.nll(z,t,t+3)-n.nll(z,t,t),t+3)

    def test_shared_shape_not_feature_conditional(self):
        n=DensityNetwork(1,'shared',np.array([.1]),np.array([0.]))
        raw=n.coordinates(torch.randn(5,22,dtype=DTYPE))[2]
        self.assertTrue(torch.equal(raw[0],raw[4]))

    def test_gaussian_has_no_shape_parameters(self):
        n=DensityNetwork(1,'gaussian',np.array([.1]),np.array([0.]))
        self.assertFalse(any('shape' in k for k,_ in n.named_parameters()))

    def test_residual_zero_is_parent(self):
        for cfg in recommended_configs()[:3]:
            m=create(cfg);m.fit(self.x,self.y,fixed=0)
            np.testing.assert_array_equal(m.predict(self.x),self.x[:,22:])

    def test_residual_Iron_exact(self):
        m=create(recommended_configs()[2]);m.fit(self.x,self.y,fixed=4)
        np.testing.assert_array_equal(m.predict(self.x)[:,0],self.x[:,22])

    def test_direct_NaN_parent_fit_and_inference(self):
        x=self.x.copy();x[:,22:]=np.nan
        a=create(recommended_configs()[4]);a.fit(self.x,self.y,fixed=4)
        b=create(recommended_configs()[4]);b.fit(x,self.y,fixed=4)
        np.testing.assert_array_equal(a.predict(self.x),b.predict(x))

    def test_fixed_ignores_unreadable_selection(self):
        class Bomb:
            def __iter__(self): raise AssertionError('Fixed read selection')
        m=create(recommended_configs()[0]);m.fit(self.x,self.y,selection=Bomb(),fixed=4)

    def test_selection_changes_do_not_change_training_curve(self):
        cfg=dict(recommended_configs()[1],max_steps=4)
        a=create(cfg);ha=a.fit(self.x,self.y,selection=(self.x,self.y))
        b=create(cfg);hb=b.fit(self.x,self.y,selection=(self.x,self.y*1.1))
        self.assertEqual([r['training'] for r in ha['curves']],[r['training'] for r in hb['curves']])

    def test_fit_only_preprocessing(self):
        a=FitStandardizer(self.x[:,:22]);before=a.mean.copy()
        a.transform(self.x[:,:22]*1e6)
        np.testing.assert_array_equal(before,a.mean)

    def test_save_load(self):
        m=create(recommended_configs()[1]);m.fit(self.x,self.y,fixed=4)
        np.testing.assert_array_equal(m.predict(self.x),pickle.loads(pickle.dumps(m)).predict(self.x))

    def test_positive_finite(self):
        m=create(recommended_configs()[4]);m.fit(self.x,self.y,fixed=4)
        self.assertTrue(np.isfinite(m.predict(self.x)).all() and (m.predict(self.x)>0).all())

    def test_actual_shape_learning(self):
        m=create(recommended_configs()[2]);h=m.fit(self.x,self.y,fixed=4)
        self.assertGreater(h['curves'][-1]['diagnostics']['shape_parameter_motion'],0)

    def test_selected_checkpoint_is_actual_best(self):
        cfg=dict(recommended_configs()[0],max_steps=4)
        m=create(cfg);h=m.fit(self.x,self.y,selection=(self.x,self.y))
        self.assertEqual(h['steps'],max(h['curves'],key=lambda r:r['selection']['score'])['step'])

    def test_invalid_fit_rejected(self):
        y=self.y.copy();y[0,0]=0
        with self.assertRaises(ValueError):create(recommended_configs()[0]).fit(self.x,y,fixed=0)


if __name__ == '__main__':unittest.main()
