from pathlib import Path
import tempfile
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
import centered_gp as base
import laplace_kernel as m
from test_interaction_gp import NAMES
ROOT=Path(__file__).resolve().parent

class LaplaceContracts(unittest.TestCase):
    def test_closed_diagonal_solution_and_convergence(self):
        K=np.diag([.2,1.,3.,2.]);r=np.array([-4.,.2,10.,-.1]);v=.7
        with threadpool_limits(limits=1):alpha,trace=m.latent_laplace_map(K,r,v,1000,1e-8)
        expected=np.clip(r,-np.sqrt(2/v)*np.diag(K),np.sqrt(2/v)*np.diag(K))
        np.testing.assert_allclose(K@alpha,expected,atol=3e-7)
        self.assertTrue(trace[-1]['converged'])
        self.assertLess(trace[-2]['primal_residual_norm'],trace[-2]['primal_limit'])
        self.assertLess(trace[-2]['dual_residual_norm'],trace[-2]['dual_limit'])

    def test_actual_outlier_influence_changes_in_synthetic_case(self):
        K=np.ones((5,5));r=np.array([0.,0.,0.,0.,20.]);v=1.
        with threadpool_limits(limits=1):alpha,trace=m.latent_laplace_map(K,r,v,1000,1e-8)
        gaussian=K@np.linalg.solve(K+v*np.eye(5),r)
        self.assertLess(np.abs(K@alpha).max(),1e-5)
        self.assertGreater(gaussian.mean(),3.)
        self.assertTrue(trace[-1]['converged'])
        # This only proves an implemented mechanism, not official outliers or gain.

    def test_general_kernel_KKT_and_callback(self):
        rng=np.random.default_rng(61);A=rng.normal(size=(8,8));K=A@A.T+.5*np.eye(8)
        r=rng.normal(size=8);v=.3;ticks=[]
        with threadpool_limits(limits=1):alpha,trace=m.latent_laplace_map(K,r,v,1500,1e-7,lambda:ticks.append(1))
        self.assertTrue(trace[-1]['converged']);self.assertEqual(len(ticks),trace[-1]['iterations'])
        residual=r-K@alpha;lam=np.sqrt(2/v);active=np.abs(residual)>1e-5
        np.testing.assert_allclose(alpha[active],lam*np.sign(residual[active]),atol=3e-5)
        self.assertLessEqual(np.abs(alpha[~active]).max(initial=0),lam+3e-5)
        self.assertLess(trace[-2]['fit_objective'],lam*np.abs(r).sum())

    def data(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(23,22));x[:,-1]=np.arange(len(x))%3+1
        y=np.c_[500+20*x[:,3],125+5*x[:,11]+2*x[:,5]*x[:,17]]
        return x,y,y+1

    def test_gaussian_control_and_time_only_iron_are_exact(self):
        x,y,p=self.data();cfg=dict(max_optimizer_iterations=2,max_admm_iterations=60)
        a=base.fit_predict(dict(cfg,centered=False,marginal='matern32',max_order=3),x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selection_y=y[18:])
        b=m.fit_predict(dict(cfg,laplace_targets='none'),x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selection_y=y[18:])
        c=m.fit_predict(dict(cfg,laplace_targets='time'),x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selection_y=y[18:])
        np.testing.assert_array_equal(a['prediction'],b['prediction'])
        np.testing.assert_array_equal(a['prediction'][:,0],c['prediction'][:,0])
        for gp,k in zip(a['model'].gps,c['model'].kernels):np.testing.assert_array_equal(gp.kernel_.k1.theta,k.theta)
        self.assertGreater(np.max(np.abs(c['prediction'][:,1]-b['prediction'][:,1])),1e-6)

    def test_query_parent_selection_label_exclusion_and_time_fields(self):
        x,y,p=self.data();cfg=dict(max_optimizer_iterations=2,max_admm_iterations=40)
        a=m.fit_predict(cfg,x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selection_y=y[18:])
        b=m.fit_predict(cfg,x[:18],y[:18],p[:18]+1e4,x[18:]*10,p[18:]+1e4,NAMES,7,selection_y=y[18:]+1e4)
        for aa,bb in zip(a['model'].alphas,b['model'].alphas):np.testing.assert_array_equal(aa,bb)
        for ka,kb in zip(a['model'].kernels,b['model'].kernels):
            np.testing.assert_array_equal(ka.theta,kb.theta);np.testing.assert_array_equal(ka.reference,kb.reference)
        q=x[18:].copy();q[:,0]+=8
        np.testing.assert_array_equal(a['model'].predict(q)[:,1],a['prediction'][:,1])

    def test_refit_rebuild_reload_and_positive_predictions(self):
        x,y,p=self.data();cfg=dict(max_optimizer_iterations=2,max_admm_iterations=40,laplace_targets='dual')
        a=m.fit_predict(cfg,x[:16],y[:16],p[:16],x[16:18],p[16:18],NAMES,7,selection_y=y[16:18])
        b=m.fit_predict(cfg,x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selected_settings=a['selected_settings'])
        for k in b['model'].kernels:self.assertEqual(len(k.reference),18)
        for k in a['model'].kernels:self.assertEqual(len(k.reference),16)
        np.testing.assert_array_equal(b['model'].yc,np.median(np.log(y[:18]),0))
        self.assertTrue(np.isfinite(b['prediction']).all() and (b['prediction']>0).all())
        self.assertEqual(a['selected_settings']['epochs'],1)
        (ROOT/'.test_temp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'.test_temp') as d:
            path=Path(d)/'model.pt';b['model'].save(path)
            np.testing.assert_array_equal(m.LaplaceKernelModel.load(path).predict(x[18:]),b['prediction'])

    def test_domains_and_explicit_cancellation_fail_closed(self):
        K=np.eye(3);r=np.ones(3)
        for variance in (0.,-1.,float('nan')):
            with self.assertRaisesRegex(ValueError,'noise'):m.latent_laplace_map(K,r,variance)
        with self.assertRaisesRegex(ValueError,'Asymmetric'):m.latent_laplace_map(np.triu(np.ones((3,3))),r,1.)
        def cancel():raise RuntimeError('owned stop')
        with self.assertRaisesRegex(RuntimeError,'owned stop'):m.latent_laplace_map(K,r,1.,callback=cancel)
        x,y,p=self.data()
        with self.assertRaisesRegex(ValueError,'never both'):
            m.fit_predict({},x,y,p,x,p,NAMES,7,selection_y=y,selected_settings={'epochs':1})
        with self.assertRaisesRegex(ValueError,'observation'):
            m.fit_predict({'laplace_targets':'unknown'},x,y,p,x,p,NAMES,7,selection_y=y)

if __name__=='__main__':unittest.main()
