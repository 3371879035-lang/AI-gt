import itertools
import math
import tempfile
from pathlib import Path
import unittest
import numpy as np
from sklearn.base import clone
from sklearn.gaussian_process.kernels import Matern
from sklearn.preprocessing import KernelCenterer
from fit_centered_kernel import FitCenteredKernel
from interaction_kernel import InteractionKernel
import centered_gp as m
from test_interaction_gp import NAMES
ROOT=Path(__file__).resolve().parent

class CenteredContracts(unittest.TestCase):
    def inputs(self):
        rng=np.random.default_rng(33);r=rng.normal(size=(13,4));r[:,-1]=np.arange(len(r))%3
        q=rng.normal(size=(7,4));q[:,-1]=np.arange(len(q))%3
        return r,q
    def kernel(self,r,**kw):
        return FitCenteredKernel(np.array([1.2,2.,.8,1.5]),np.array([.4,.2,.1]),reference=r,**kw)
    def test_centered_products_reference_and_psd(self):
        r,q=self.inputs();allx=np.r_[r,q]
        for marginal in ('rbf','matern32'):
            k=self.kernel(r,marginal=marginal);base=[]
            for j,ell in enumerate(k.length_scale):
                rr,_=k.raw(r[:,j],r[:,j],ell,j==3)
                ref_center=KernelCenterer().fit(rr).transform(rr)/(1-rr.mean())
                actual,_=k.field_covariance(r,r,j,ell)
                np.testing.assert_allclose(actual,ref_center,atol=1e-12)
                self.assertLess(np.abs(actual.mean(0)).max(),1e-12)
                values,_=k.field_covariance(allx,allx,j,ell);base.append(values)
            expected=np.zeros((len(allx),len(allx)))
            for order,weight in enumerate(k.order_weights,1):
                expected+=weight*sum(np.prod([base[j] for j in c],axis=0) for c in itertools.combinations(range(4),order))/math.comb(4,order)
            gram=k(allx);np.testing.assert_allclose(gram,expected,atol=2e-12)
            self.assertGreaterEqual(np.linalg.eigvalsh(gram).min(),-1e-10)
            np.testing.assert_allclose(k.diag(allx),np.diag(gram),atol=2e-12)
            np.testing.assert_allclose(k(q,r),gram[len(r):,:len(r)],atol=1e-12)

    def test_hypergradients_include_center_and_scale(self):
        r,_=self.inputs()
        for marginal in ('rbf','matern32'):
            for centered in (True,False):
                k=self.kernel(r[:8],marginal=marginal,centered=centered)
                _,g=k(r,eval_gradient=True);theta=k.theta
                for j in range(len(theta)):
                    up=theta.copy();down=theta.copy();up[j]+=1e-5;down[j]-=1e-5
                    fd=(k.clone_with_theta(up)(r)-k.clone_with_theta(down)(r))/(2e-5)
                    np.testing.assert_allclose(g[:,:,j],fd,rtol=2e-5,atol=2e-7)

    def test_query_population_isolation_nominal_and_clone(self):
        r,q=self.inputs();k=self.kernel(r);before=k(q,r)
        np.testing.assert_array_equal(k(np.r_[q,q*7],r)[:len(q)],before)
        np.testing.assert_array_equal(clone(k)(q,r),before)
        renamed_r=r.copy();renamed_q=q.copy();codes=np.array([73.,-11.,19.])
        renamed_r[:,-1]=codes[r[:,-1].astype(int)];renamed_q[:,-1]=codes[q[:,-1].astype(int)]
        np.testing.assert_array_equal(self.kernel(renamed_r)(renamed_q,renamed_r),before)

    def test_rough_marginal_matches_official_matern_formula_and_old_rbf_control(self):
        r,q=self.inputs();k=self.kernel(r,centered=False,marginal='matern32')
        a,_=k.raw(q[:,0],r[:,0],k.length_scale[0])
        np.testing.assert_allclose(a,Matern(k.length_scale[0],nu=1.5)(q[:,:1],r[:,:1]),atol=1e-14)
        k=self.kernel(r,centered=False)
        old=InteractionKernel(k.length_scale,k.order_weights)
        np.testing.assert_allclose(k(q,r),old(q,r),rtol=1e-14,atol=1e-14)

    def test_constant_reference_has_finite_zero_centered_field(self):
        r,_=self.inputs();r[:,0]=1.;k=self.kernel(r)
        a,g=k.field_covariance(r,r,0,k.length_scale[0],True)
        np.testing.assert_array_equal(a,np.zeros_like(a));np.testing.assert_array_equal(g,np.zeros_like(g))
        self.assertTrue(np.isfinite(k(r,eval_gradient=True)[1]).all())

    def data(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(23,22));x[:,-1]=np.arange(len(x))%3+1
        y=np.c_[500+20*x[:,3],125+5*x[:,11]+2*x[:,5]*x[:,17]]
        return x,y,y+1

    def test_fitting_reference_and_posterior_ignore_query_and_selection_targets(self):
        x,y,p=self.data();cfg=dict(max_optimizer_iterations=2)
        a=m.fit_predict(cfg,x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selection_y=y[18:])
        b=m.fit_predict(cfg,x[:18],y[:18],p[:18]+1000,x[18:]*20,p[18:]+1000,NAMES,7,selection_y=y[18:]+1e5)
        for aa,bb in zip(a['model'].gps,b['model'].gps):
            np.testing.assert_array_equal(aa.kernel_.theta,bb.kernel_.theta)
            np.testing.assert_array_equal(aa.alpha_,bb.alpha_)
            np.testing.assert_array_equal(aa.kernel_.k1.reference,bb.kernel_.k1.reference)
        q=x[18:].copy();q[:,0]+=9
        np.testing.assert_array_equal(a['model'].predict(q)[:,1],a['prediction'][:,1])
        self.assertEqual(a['selected_settings']['epochs'],1)

    def test_current_fit_refit_additive_and_bitwise_frozen_reload(self):
        x,y,p=self.data();cfg=dict(max_optimizer_iterations=2,max_order=1,marginal='matern32')
        a=m.fit_predict(cfg,x[:16],y[:16],p[:16],x[16:18],p[16:18],NAMES,7,selection_y=y[16:18])
        b=m.fit_predict(cfg,x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selected_settings=a['selected_settings'])
        for gp in b['model'].gps:self.assertEqual(len(gp.kernel_.k1.reference),18)
        self.assertEqual(len(a['model'].gps[0].kernel_.k1.reference),16)
        np.testing.assert_array_equal(b['model'].yc,np.median(np.log(y[:18]),0))
        self.assertTrue((b['prediction']>0).all())
        (ROOT/'.test_temp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'.test_temp') as d:
            path=Path(d)/'model.pt';b['model'].save(path)
            np.testing.assert_array_equal(m.CenteredGPModel.load(path).predict(x[18:]),b['prediction'])
        with self.assertRaisesRegex(ValueError,'never both'):
            m.fit_predict(cfg,x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selection_y=y[18:],selected_settings={'epochs':1})

if __name__=='__main__':unittest.main()
