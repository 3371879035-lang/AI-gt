import tempfile
from pathlib import Path
import unittest
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from threadpoolctl import threadpool_limits
import coupled_gp as m
from test_interaction_gp import NAMES
ROOT=Path(__file__).resolve().parent

class JointContracts(unittest.TestCase):
    def problem(self,mode='function'):
        rng=np.random.default_rng(43)
        qs=rng.normal(size=(8,4));qs[:,-1]=np.arange(8)%3
        qi=np.c_[qs[:,:-1],rng.normal(size=(8,2)),qs[:,-1]]
        qt=qs.copy();qt[:,0]*=.6
        c=m.JointCovariance(qs,qi,qt,mode);theta=c.initial.copy()
        if mode=='function':theta[c.tail+1]=-.4
        if mode=='noise':theta[c.tail+5]=-.7
        return c,theta,rng.normal(size=16)

    def test_psd_block_covariance_and_negative_correlations(self):
        for mode in ('function','diagonal','noise'):
            c,t,r=self.problem(mode);K,ks,B,N=c.covariance(t)
            self.assertGreater(np.linalg.eigvalsh(K).min(),0)
            self.assertGreater(np.linalg.eigvalsh(B).min(),0)
            self.assertGreater(np.linalg.eigvalsh(N).min(),0)
            np.testing.assert_allclose(K,K.T,atol=1e-14)
            np.testing.assert_allclose(K[:8,8:],B[0,1]*ks+N[0,1]*np.eye(8),atol=1e-14)
            if mode=='function':self.assertLess(B[0,1],0)
            if mode=='noise':self.assertLess(N[0,1],0)

    def test_all_free_analytic_joint_gradients(self):
        with threadpool_limits(limits=1):
            for mode in ('function','diagonal','noise'):
                c,t,r=self.problem(mode);value,g=c.objective(t,r)
                self.assertTrue(np.isfinite(value) and np.isfinite(g).all())
                for j,(lo,hi) in enumerate(c.bounds):
                    if lo==hi:
                        self.assertEqual(g[j],0.);continue
                    up=t.copy();down=t.copy();up[j]+=1e-5;down[j]-=1e-5
                    fd=(c.objective(up,r,False)-c.objective(down,r,False))/2e-5
                    np.testing.assert_allclose(g[j],fd,rtol=2e-4,atol=2e-6)

    def test_diagonal_control_equals_separate_block_solves(self):
        c,t,r=self.problem('diagonal');K,ks,B,N=c.covariance(t)
        np.testing.assert_array_equal(K[:8,8:],np.zeros((8,8)))
        alpha,_,_=c.posterior(t,r)
        independent=np.r_[cho_solve(cho_factor(K[:8,:8],lower=True),r[:8]),
                          cho_solve(cho_factor(K[8:,8:],lower=True),r[8:])]
        np.testing.assert_allclose(alpha,independent,atol=1e-12)

    def test_actual_transfer_not_zero_initialization_lock(self):
        c,t,r=self.problem();t[c.tail+1]=0.
        _,g=c.objective(t,r)
        self.assertGreater(abs(g[c.tail+1]),1e-5)
        # Target-private kernels differ, so observed Iron can change Time's
        # latent posterior even with complete paired fit labels.
        t[c.tail+1]=.4;alpha,B,_=c.posterior(t,r)
        changed=r.copy();changed[:8]+=np.linspace(-1.,2.,8)
        alpha2,_,_=c.posterior(t,changed)
        qs=c.q[0][:2].copy();qs[:,0]+=.4;qt=c.q[2][:2].copy();qt[:,0]+=.2
        shared=c.kernels[0](qs,c.q[0]);private=c.kernels[2](qt,c.q[2])
        time=lambda a:B[0,1]*shared@a[:8]+(B[1,1]*shared+private)@a[8:]
        self.assertGreater(np.max(np.abs(time(alpha2)-time(alpha))),1e-4)

    def test_noise_correlation_is_fit_row_identity_only(self):
        c,t,r=self.problem('noise');K,ks,B,N=c.covariance(t)
        np.testing.assert_allclose(K[:8,8:],N[0,1]*np.eye(8),atol=1e-14)
        self.assertEqual(B[0,1],0.)
        # Posterior function cross-covariance remains zero even for identical
        # query coordinates; observation noise does not enter prediction.
        np.testing.assert_array_equal(B[0,1]*c.kernels[0](c.q[0],c.q[0]),np.zeros((8,8)))
        with self.assertRaisesRegex(ValueError,'Diagonal mixing'):
            t[c.tail+1]=.2;c.covariance(t)

    def data(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(23,22));x[:,-1]=np.arange(len(x))%3+1
        y=np.c_[500+20*x[:,3],125+5*x[:,11]+2*x[:,5]*x[:,17]]
        return x,y,y+1

    def test_fit_parameters_ignore_query_labels_population_and_parent(self):
        x,y,p=self.data();cfg=dict(max_optimizer_iterations=2)
        a=m.fit_predict(cfg,x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selection_y=y[18:])
        b=m.fit_predict(cfg,x[:18],y[:18],p[:18]+10000,x[18:]*10,p[18:]+10000,NAMES,7,selection_y=y[18:]+10000)
        np.testing.assert_array_equal(a['model'].theta,b['model'].theta)
        np.testing.assert_array_equal(a['model'].alpha,b['model'].alpha)
        for ka,kb in zip(a['model'].kernels,b['model'].kernels):
            np.testing.assert_array_equal(ka.reference,kb.reference)
        q=x[18:].copy();q[:,0]+=8
        np.testing.assert_array_equal(a['model'].predict(q)[:,1],a['prediction'][:,1])
        combined=a['model'].predict(np.r_[x[18:],x[18:]*20])[:5]
        np.testing.assert_allclose(combined,a['prediction'],atol=1e-12,rtol=1e-14)

    def test_refit_rebuilds_current_fit_and_exact_frozen_reload(self):
        x,y,p=self.data();cfg=dict(max_optimizer_iterations=2,coupling='noise')
        a=m.fit_predict(cfg,x[:16],y[:16],p[:16],x[16:18],p[16:18],NAMES,7,selection_y=y[16:18])
        b=m.fit_predict(cfg,x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selected_settings=a['selected_settings'])
        self.assertEqual(len(b['model'].alpha),36)
        for k in b['model'].kernels:self.assertEqual(len(k.reference),18)
        for k in a['model'].kernels:self.assertEqual(len(k.reference),16)
        np.testing.assert_array_equal(b['model'].yc,np.median(np.log(y[:18]),0))
        self.assertTrue(np.isfinite(b['prediction']).all() and (b['prediction']>0).all())
        (ROOT/'.test_temp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'.test_temp') as d:
            path=Path(d)/'model.pt';b['model'].save(path)
            np.testing.assert_array_equal(m.CoupledGPModel.load(path).predict(x[18:]),b['prediction'])
        self.assertEqual(a['selected_settings']['epochs'],1)

    def test_protocol_and_label_domains_fail_closed(self):
        x,y,p=self.data();cfg=dict(max_optimizer_iterations=2)
        for yy in (-y,y[:,:1]):
            with self.assertRaisesRegex(ValueError,'targets'):
                m.fit_predict(cfg,x,yy,p,x,p,NAMES,7,selection_y=y)
        with self.assertRaisesRegex(ValueError,'never both'):
            m.fit_predict(cfg,x,y,p,x,p,NAMES,7,selection_y=y,selected_settings={'epochs':1})
        with self.assertRaisesRegex(ValueError,'budget'):
            m.fit_predict({'max_optimizer_iterations':46},x,y,p,x,p,NAMES,7,selection_y=y)

if __name__=='__main__':unittest.main()
