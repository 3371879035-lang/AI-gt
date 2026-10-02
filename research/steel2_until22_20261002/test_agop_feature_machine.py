import tempfile,unittest
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from agop_feature_machine import DEFAULTS,FitEncoding,FeatureMachine,kernel,kernel_gradient,agop_metric,solve_predictor,fit_predict

NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp',
 'coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff',
 'lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg',
 'air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
ROOT=Path(__file__).resolve().parent

def fixture():
    rng=np.random.default_rng(211);x=rng.normal(size=(64,22));x[:,-1]=rng.choice([2,7],len(x))
    y=np.c_[550+10*x[:,16],np.exp(4.8+.13*x[:,11]-.07*x[:,15]+.05*x[:,4]*x[:,5])]
    p=y.copy();p[:,1]=np.exp(4.8+.11*x[:,11]-.05*x[:,15])
    return x,y,p

class Contracts(unittest.TestCase):
    def setUp(self):self.x,self.y,self.p=fixture()
    def fit(self,c=None,**kw):
        return fit_predict(c or dict(max_iterations=3),self.x[:44],self.y[:44],self.p[:44],
            self.x[44:],self.p[44:],NAMES,123,**kw)
    def test_analytic_laplace_gradient_full_metric_and_self_subgradient(self):
        rng=np.random.default_rng(72);z=rng.normal(size=(8,4));q=rng.normal(size=(3,4))
        A=rng.normal(size=(4,4));M=A@A.T+.2*np.eye(4);alpha=rng.normal(size=len(z));h=2.
        grad=kernel_gradient(q,z,M,h,alpha);fd=np.zeros_like(q);eps=1e-5
        for j in range(q.shape[1]):
            pos=q.copy();neg=q.copy();pos[:,j]+=eps;neg[:,j]-=eps
            fd[:,j]=(kernel(pos,z,M,h)@alpha-kernel(neg,z,M,h)@alpha)/(2*eps)
        np.testing.assert_allclose(grad,fd,rtol=1e-6,atol=1e-8)
        np.testing.assert_array_equal(kernel_gradient(z,z,M,h,np.zeros(len(z))),np.zeros_like(z))
        one=z[:1];np.testing.assert_array_equal(kernel_gradient(one,one,M,h,np.ones(1)),np.zeros_like(one))
    def test_agop_is_actual_gradient_outer_product_with_nominal_block_fixed(self):
        prep=FitEncoding(self.x[:44],NAMES);z=prep.transform(self.x[:44]);M=np.eye(z.shape[1]);h=3.
        alpha,_=solve_predictor(z,self.y[:44,1]/30,M,h,.01)
        g=kernel_gradient(z,z,M,h,alpha)[:,:21];G=g.T@g/len(z);G/=np.diag(G).max()
        full,trace=agop_metric(z,M,h,alpha,'full');diag,_=agop_metric(z,M,h,alpha,'diagonal')
        np.testing.assert_allclose(full[:21,:21],G,atol=1e-10)
        np.testing.assert_allclose(diag[:21,:21],np.diag(np.diag(G)),atol=1e-10)
        self.assertGreater(trace['metric_offdiagonal_frobenius'],.01)
        self.assertGreaterEqual(np.linalg.eigvalsh(full).min(),-1e-8)
        np.testing.assert_array_equal(full[21:,21:],np.eye(full.shape[0]-21))
        np.testing.assert_array_equal(full[:21,21:],np.zeros((21,full.shape[0]-21)))
    def test_krr_linear_solve_and_fixed_identity_mechanism_control(self):
        prep=FitEncoding(self.x[:44],NAMES);z=prep.transform(self.x[:44]);M=np.eye(z.shape[1])
        alpha,trace=solve_predictor(z,self.y[:44,1],M,3.,.01)
        K=kernel(z,z,M,3.);np.fill_diagonal(K,1.)
        np.testing.assert_allclose((K+.01*np.eye(len(z)))@alpha,self.y[:44,1],atol=1e-9)
        self.assertLess(trace['linear_solve_relative_residual'],1e-10)
        fixed,t=agop_metric(z,M,3.,alpha,'identity');np.testing.assert_array_equal(fixed,M)
        a=self.fit(dict(max_iterations=3,metric='identity'),selected_settings={**DEFAULTS,'metric':'identity','max_iterations':3,'epochs':1})
        b=self.fit(dict(max_iterations=3,metric='identity'),selected_settings={**DEFAULTS,'metric':'identity','max_iterations':3,'epochs':3})
        np.testing.assert_array_equal(a['prediction'],b['prediction'])
    def test_query_population_never_changes_encoding_metric_or_fit_support(self):
        c=dict(max_iterations=3);s={**DEFAULTS,**c,'epochs':3};a=self.fit(c,selected_settings=s)
        q=np.r_[self.x[44:],np.full((5,22),1e6)];p=np.r_[self.p[44:],self.p[:5]]
        b=fit_predict(c,self.x[:44],self.y[:44],self.p[:44],q,p,NAMES,123,selected_settings=s)
        for k in ['z','M','coefficient']:np.testing.assert_array_equal(getattr(a['model'],k),getattr(b['model'],k))
        self.assertEqual(a['model'].bandwidth,b['model'].bandwidth)
        np.testing.assert_array_equal(a['prediction'],b['prediction'][:20])
        self.assertEqual(a['model'].prep.levels,[2.,7.])
        np.testing.assert_array_equal(a['prediction'][:,0],self.p[44:,0])
    def test_inner_labels_only_select_iteration_and_refit_rebuilds_fit_stats(self):
        a=self.fit(selection_y=self.y[44:]);b=self.fit(selection_y=self.y[44:]+np.array([0,35]))
        for key in ['fit_time_mae','metric_trace','bandwidth']:
            self.assertEqual([r[key] for r in a['curves']],[r[key] for r in b['curves']])
        refit=fit_predict(dict(max_iterations=3),self.x,self.y,self.p,self.x[:2],self.p[:2],NAMES,123,selected_settings=a['selected_settings'])
        self.assertFalse(np.array_equal(a['model'].prep.center,refit['model'].prep.center))
        self.assertNotEqual(a['model'].bandwidth,refit['model'].bandwidth)
        self.assertEqual(refit['model'].z.shape[0],64)
    def test_residual_zero_exact_parent_physical_link_and_serialization(self):
        c=dict(max_iterations=3,origin='residual',link='physical');s={**DEFAULTS,**c,'epochs':0}
        a=self.fit(c,selected_settings=s);np.testing.assert_array_equal(a['prediction'],self.p[44:])
        b=self.fit(c,selected_settings={**s,'epochs':3})
        with tempfile.TemporaryDirectory(dir=ROOT,prefix='agop_contract_') as td:
            path=Path(td)/'model.pt';b['model'].save(path)
            np.testing.assert_array_equal(FeatureMachine.load(path).predict(self.x[44:],self.p[44:]),b['prediction'])
        parent=self.p[44:].copy();parent[:,1]+=2
        np.testing.assert_allclose(b['model'].predict(self.x[44:],parent)[:,1]-b['prediction'][:,1],2.,atol=1e-12)
    def test_budget_invalid_boundaries_and_callback_stop_fail_closed(self):
        for c in [dict(max_iterations=7),dict(ridge=.001),dict(origin='residual')]:
            with self.assertRaises(ValueError):self.fit(c,selection_y=self.y[44:])
        with self.assertRaises(ValueError):self.fit(selection_y=self.y[44:],selected_settings={**DEFAULTS,'epochs':1})
        with self.assertRaises(ValueError):self.fit(dict(max_iterations=3),selected_settings={**DEFAULTS,'max_iterations':3,'epochs':4})
        def stop():raise RuntimeError('owned session callback')
        with self.assertRaisesRegex(RuntimeError,'owned session'):self.fit(selection_y=self.y[44:],callback=stop)

if __name__=='__main__':
    with threadpool_limits(limits=1):unittest.main()
