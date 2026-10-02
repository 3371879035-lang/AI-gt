import unittest,tempfile,pathlib,hashlib,json
import numpy as np
from threadpoolctl import threadpool_limits
import spectral_expert_residual as m
import test_member_objective as fxt
from test_conditional_laplace_boost import NAMES,fixture

class SpectralContracts(unittest.TestCase):
    def test_exact_evidence_gradient(self):
        eig=np.array([0.,.1,3.,12.]);proj=np.array([1.,-2.,.4,1.]);theta=np.log([.2,.7])
        _,grad=m.spectral_objective(theta,eig,proj)
        for i in range(2):
            d=np.zeros(2);d[i]=1e-5
            num=(m.spectral_objective(theta+d,eig,proj)[0]-m.spectral_objective(theta-d,eig,proj)[0])/2e-5
            self.assertAlmostEqual(grad[i],num,places=6)

    def test_spectral_coefficients_equal_closed_ridge(self):
        g=np.random.default_rng(2);z=g.normal(size=(25,8));target=g.normal(size=25)
        with threadpool_limits(limits=1):
            beta,trace=m.fit_coefficients(z,target);q=trace[-1]
            direct=q['signal_variance']*z.T@np.linalg.solve(q['signal_variance']*(z@z.T)+q['noise_variance']*np.eye(25),target)
        np.testing.assert_allclose(beta,direct,atol=1e-10)
        self.assertTrue(0<=q['effective_degrees_of_freedom']<=8.000001)

    def test_fit_bound_warm_features_and_self_contained_reload(self):
        f=fxt.JointTests();f.setUp()
        try:
            f.y[:,1]=[5.,6.,8.,10.]
            a=m.fit_predict(f.config,f.x,f.y,f.parent,f.qx,f.qparent,['a','b'],17,selected_settings=m.DEFAULTS)
            self.assertEqual(len(a['model'].features.checkpoints),7)
            self.assertTrue(all(not p.requires_grad for p in a['model'].features.network.parameters()))
            path=f.root/'s.pt';a['model'].save(path)
            for e in f.entries:pathlib.Path(e['checkpoint_path']).unlink()
            pathlib.Path(f.entries[0]['source_path']).unlink()
            np.testing.assert_array_equal(m.SpectralResidualModel.load(path).predict(f.qx,f.qparent),a['prediction'])
        finally:f.tearDown()

    def test_warm_overlap_hash_and_deployment_fail_closed(self):
        f=fxt.JointTests();f.setUp()
        try:
            def call(c):return m.fit_predict(c,f.x,f.y,f.parent,f.qx,f.qparent,['a','b'],17,selected_settings=m.DEFAULTS)
            with self.assertRaisesRegex(ValueError,'overlaps'):call({**f.config,'query_idx':[10,20]})
            path=pathlib.Path(f.entries[0]['metadata_path']);v=json.loads(path.read_text('utf8'));v['fitted_full_data_model_loaded']=True
            path.write_text(json.dumps(v),'utf8');f.entries[0]['metadata_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,'contaminated'):call(f.config)
        finally:f.tearDown()

    def test_query_selection_labels_cannot_fit_spectrum(self):
        x,y,p=fixture(40);c={'representation':'raw'}
        args=(c,x[:30],y[:30],p[:30],x[30:],p[30:],NAMES,14)
        a=m.fit_predict(*args,selection_y=y[30:]);b=m.fit_predict(*args,selection_y=y[30:]+900)
        np.testing.assert_array_equal(a['model'].coefficient,b['model'].coefficient)
        self.assertEqual(a['curves'],b['curves'])
        extended=np.r_[x[30:],np.full((1,22),99.)];ep=np.r_[p[30:],[[500,125]]]
        np.testing.assert_array_equal(a['prediction'],a['model'].predict(extended,ep)[:10])

    def test_raw_current_fit_scaling_parent_and_restore(self):
        x,y,p=fixture(40);c={'representation':'raw'};settings={**m.DEFAULTS,**c}
        a=m.fit_predict(c,x[:30],y[:30],p[:30],x[30:],p[30:],NAMES,14,selected_settings=settings)
        self.assertEqual(a['model'].center,float(np.median(y[:30,1]-p[:30,1])))
        self.assertEqual(a['model'].scale,float(np.std(y[:30,1]-p[:30,1])))
        np.testing.assert_array_equal(a['prediction'][:,0],p[30:,0])
        altered=p[30:].copy();altered[:,1]+=3
        np.testing.assert_allclose(a['model'].predict(x[30:],altered)[:,1]-a['prediction'][:,1],3)
        b=m.fit_predict(c,x[:20],y[:20],p[:20],x[30:],p[30:],NAMES,14,selected_settings=settings)
        self.assertNotEqual(a['model'].center,b['model'].center)

    def test_invalid_budget_and_cancellation(self):
        x,y,p=fixture(40);c={'representation':'raw'}
        with self.assertRaises(ValueError):m.fit_predict(c,x,y,p,x,p,NAMES,14)
        with self.assertRaises(ValueError):m.fit_predict({**c,'max_optimizer_iterations':46},x,y,p,x,p,NAMES,14,selection_y=y)
        def stop():raise RuntimeError('owned stop')
        with self.assertRaisesRegex(RuntimeError,'owned stop'):
            m.fit_predict(c,x,y,p,x,p,NAMES,14,selection_y=y,callback=stop)

if __name__=='__main__':unittest.main()
