import itertools,tempfile
from pathlib import Path
import unittest
import numpy as np
from sklearn.base import clone
import interaction_gp as m
ROOT=Path(__file__).resolve().parent
NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp',
 'coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff',
 'lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg',
 'air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
class InteractionGPContracts(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(22);x=rng.normal(size=(24,22));x[:,-1]=rng.integers(1,4,len(x))
        y=np.c_[500+20*x[:,3],125+5*x[:,11]+2*x[:,5]*x[:,17]];p=y+1
        return x,y,p
    def kernel(self):return m.InteractionKernel(np.array([1.2,2.,.8,1.5]),np.array([.4,.2,.1]))
    def test_kernel_distinct_products_psd_diag_and_cross_shape(self):
        rng=np.random.default_rng(4);x=rng.normal(size=(11,4));x[:,-1]=rng.integers(0,3,len(x));k=self.kernel()
        gram=k(x);base=[]
        for j,ell in enumerate(k.length_scale):
            d=(x[:,j,None]!=x[None,:,j]).astype(float) if j==3 else (x[:,j,None]-x[None,:,j])**2
            base.append(np.exp(-.5*d/ell**2))
        expected=np.zeros_like(gram)
        for order,weight in enumerate(k.order_weights,1):
            combinations=list(itertools.combinations(range(4),order))
            expected+=weight*sum(np.prod([base[i] for i in c],axis=0) for c in combinations)/len(combinations)
        np.testing.assert_allclose(gram,expected,rtol=1e-12,atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(gram).min(),-1e-10)
        np.testing.assert_allclose(np.diag(gram),k.diag(x));np.testing.assert_array_equal(k(x[:3],x[3:]),gram[:3,3:])
    def test_log_parameter_gradients_match_finite_differences(self):
        rng=np.random.default_rng(8);x=rng.normal(size=(7,4));x[:,-1]=rng.integers(0,3,len(x));k=self.kernel();_,g=k(x,eval_gradient=True)
        theta=k.theta
        for i in range(len(theta)):
            up=theta.copy();dn=theta.copy();up[i]+=1e-5;dn[i]-=1e-5
            fd=(k.clone_with_theta(up)(x)-k.clone_with_theta(dn)(x))/(2e-5)
            np.testing.assert_allclose(g[:,:,i],fd,rtol=1e-5,atol=1e-7)
        with self.assertRaisesRegex(ValueError,'same fit covariance'):k(x,x,eval_gradient=True)
    def test_nominal_code_renaming_and_sklearn_clone(self):
        rng=np.random.default_rng(9);x=rng.normal(size=(8,4));x[:,-1]=np.arange(8)%3
        q=x.copy();q[:,-1]=np.array([90.,-4.,13.])[q[:,-1].astype(int)]
        np.testing.assert_array_equal(self.kernel()(x),self.kernel()(q))
        copy=clone(self.kernel());np.testing.assert_array_equal(copy(x),self.kernel()(x))
    def test_target_schema_and_query_changes_cannot_change_fit_posterior(self):
        x,y,p=self.data();c=dict(max_optimizer_iterations=2)
        a=m.fit_predict(c,x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selected_settings={'epochs':1})
        b=m.fit_predict(c,x[:18],y[:18],p[:18],x[18:]*50,p[18:]+1000,NAMES,7,selected_settings={'epochs':1})
        for ga,gb in zip(a['model'].gps,b['model'].gps):
            np.testing.assert_array_equal(ga.kernel_.theta,gb.kernel_.theta);np.testing.assert_array_equal(ga.alpha_,gb.alpha_)
        np.testing.assert_array_equal(a['model'].prep.scale,b['model'].prep.scale)
        self.assertEqual(len(a['model'].field_indices[1]),9)
        q=x[18:].copy();q[:,0]+=30
        np.testing.assert_array_equal(a['model'].predict(q)[:,1],a['prediction'][:,1])
    def test_selection_targets_never_enter_marginal_likelihood(self):
        x,y,p=self.data();c=dict(max_optimizer_iterations=2)
        a=m.fit_predict(c,x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selection_y=y[18:])
        b=m.fit_predict(c,x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selection_y=y[18:]+10000)
        for ga,gb in zip(a['model'].gps,b['model'].gps):np.testing.assert_array_equal(ga.kernel_.theta,gb.kernel_.theta)
        self.assertEqual(a['selected_settings']['epochs'],1)
        with self.assertRaisesRegex(ValueError,'never both'):
            m.fit_predict(c,x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selection_y=y[18:],selected_settings={'epochs':1})
    def test_log_link_positive_and_exact_serialized_posterior(self):
        x,y,p=self.data();(ROOT/'.test_temp').mkdir(exist_ok=True)
        for link in ('identity','log'):
            a=m.fit_predict(dict(max_optimizer_iterations=2,target_link=link),x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selected_settings={'epochs':1})
            self.assertTrue(np.isfinite(a['prediction']).all());self.assertTrue((a['prediction']>0).all())
            np.testing.assert_array_equal(a['model'].predict(x[18:],p[18:]+7),a['prediction'])
            with tempfile.TemporaryDirectory(dir=ROOT/'.test_temp') as d:
                path=Path(d)/'model.pt';a['model'].save(path);loaded=m.InteractionGPModel.load(path)
                np.testing.assert_array_equal(loaded.predict(x[18:]),a['prediction'])
    def test_additive_control_and_current_fit_statistics_are_reconstructed(self):
        x,y,p=self.data()
        a=m.fit_predict(dict(max_optimizer_iterations=2,max_order=1),x[:16],y[:16],p[:16],x[16:18],p[16:18],NAMES,7,selection_y=y[16:18])
        b=m.fit_predict(dict(max_optimizer_iterations=2,max_order=1),x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,7,selected_settings=a['selected_settings'])
        self.assertFalse(np.array_equal(a['model'].prep.scale,b['model'].prep.scale))
        self.assertEqual(b['model'].gps[1].kernel_.k1.max_order,1)
        np.testing.assert_array_equal(b['model'].yc,np.median(y[:18],0))
if __name__=='__main__':unittest.main()
