import tempfile,unittest
from pathlib import Path
import numpy as np
from rational_equation import equation_solve,physical_objective,fit_predict,RationalEquationModel,DEFAULTS
from test_distribution_forest import NAMES

def data(n=48):
    z=np.linspace(-1,1,n);x=np.zeros((n,22));x[:,0]=z;x[:,-1]=np.arange(n)%2
    target=120+30*(.3+.4*z)/(1+.3*z)
    y=np.c_[500+20*z,target];p=np.c_[np.full(n,501.),np.full(n,121.)]
    return x,y,p

def run(config=None,labels=None,epochs=3,n=48):
    x,y,p=data(n);cfg=config or {};qx=x[:9].copy();qx[:,0]+=.1
    return fit_predict(cfg,x,y,p,qx,p[:9],NAMES,1702,selection_y=labels,
        selected_settings=None if labels is not None else {**DEFAULTS,**cfg,'epochs':epochs})

class Contracts(unittest.TestCase):
    def test_implicit_equation_recovers_ratio_missing_from_polynomial(self):
        z=np.linspace(-1,1,45);b=z[:,None];phi=np.c_[np.ones(len(z)),z,z*z]
        target=(1+.2*z)/(1+.35*z)
        beta,d,status=equation_solve(phi,b,target,np.zeros(1),True,0.)
        np.testing.assert_allclose(beta,[1,.2,0],atol=1e-7);np.testing.assert_allclose(d,[.35],atol=1e-7)
        self.assertLess(status['max_constraint_violation'],1e-7)
        pb,pd,_=equation_solve(phi,b,target,np.zeros(1),False,0.)
        self.assertGreater(float(np.abs(target-phi@pb).mean()),1e-4)

    def test_fixed_denominator_LAD_is_exact_and_outlier_robust(self):
        y=np.array([0.,1.,2.,3.,100.]);phi=np.ones((5,1));b=np.zeros((5,1))
        beta,d,status=equation_solve(phi,b,y,np.zeros(1),False,.01)
        self.assertAlmostEqual(beta[0],2.,8);np.testing.assert_array_equal(d,[0.])
        self.assertAlmostEqual(physical_objective(phi,b,y,beta,d,.01),float(np.abs(y-2).mean()),10)

    def test_actual_ratio_fit_checks_physical_objective_and_positive_domain(self):
        r=run()
        loss=np.array([v['fit_physical_L1_plus_sparsity'] for v in r['curves']])
        self.assertTrue(np.all(np.diff(loss)<=1e-10))
        for v in r['curves']:
            self.assertGreaterEqual(v['denominator_range'][0],.5-1e-6)
            self.assertLessEqual(v['denominator_range'][1],2.+1e-6)
            if v['LP']:self.assertTrue(v['LP']['success'])
        self.assertLess(loss[-1],loss[0]-.1)

    def test_query_population_parent_and_exact_reload(self):
        r=run();m=r['model'];x,y,p=data();qx=x[:9].copy();qx[:,0]+=.1
        other=qx.copy();other[2:,0]=1e6;other[2:,-1]=999
        np.testing.assert_array_equal(m.predict(qx,p[:9])[:2],m.predict(other,p[:9])[:2])
        np.testing.assert_array_equal(r['prediction'][:,0],p[:9,0])
        moved=p[:9].copy();moved[:,1]+=999
        np.testing.assert_array_equal(m.predict(qx,moved)[:,1],r['prediction'][:,1])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt';m.save(path)
            np.testing.assert_array_equal(RationalEquationModel.load(path).predict(qx,p[:9]),r['prediction'])

    def test_inner_labels_only_choose_prefix_not_equation_path(self):
        x,y,p=data();a=run(labels=y[:9]);b=run(labels=y[:9]+40)
        for ra,rb in zip(a['curves'],b['curves']):
            for key in ('fit_physical_L1_plus_sparsity','fit_time_mae','LP','denominator_range'):
                self.assertEqual(ra[key],rb[key])
        np.testing.assert_array_equal(a['model'].features.poly_center,b['model'].features.poly_center)

    def test_refit_moments_and_residual_target_rebuilt(self):
        x,y,p=data();a=run(dict(origin='residual'),epochs=0)
        self.assertAlmostEqual(a['model'].center,float(np.median(y[:,1]-p[:,1])),12)
        subset=fit_predict(dict(origin='residual'),x[9:],y[9:],p[9:],x[:9],p[:9],NAMES,1702,selected_settings=a['selected_settings'])
        self.assertFalse(np.array_equal(subset['model'].features.center,a['model'].features.center))
        self.assertAlmostEqual(subset['model'].center,float(np.median(y[9:,1]-p[9:,1])),12)
        self.assertEqual(subset['curves'][0]['fit_rows'],39)

    def test_budget_domains_protocol_and_owned_cancellation(self):
        with self.assertRaises(ValueError):run(dict(penalty=.02))
        with self.assertRaises(ValueError):run(dict(denominator='unknown'))
        with self.assertRaises(ValueError):run(dict(denominator='fixed'),epochs=2)
        x,y,p=data()
        def stop():raise RuntimeError('owned stop')
        with self.assertRaises(RuntimeError):fit_predict({},x,y,p,x[:9],p[:9],NAMES,17,selection_y=y[:9],callback=stop)
        with self.assertRaises(ValueError):fit_predict({},x,y,p,x[:9],p[:9],NAMES,17)

if __name__=='__main__':unittest.main()
