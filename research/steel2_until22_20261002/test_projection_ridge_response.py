import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from projection_ridge_response import DEFAULTS,RidgeNet,RidgeModel,fit_predict
from test_conditional_median_experts import data
from test_distribution_forest import NAMES
from model_common import threads

def run(c=None,labels=None,query=None,epochs=4):
    x,y,p=data();c={**DEFAULTS,'max_epochs':4,'patience':9,**(c or {})}
    q=x[:7] if query is None else query
    return fit_predict(c,x,y,p,q,p[:len(q)],NAMES,42,selection_y=labels,
        selected_settings=None if labels is not None else {**c,'epochs':epochs})

class Contracts(unittest.TestCase):
    def test_exact_common_initial_readout_and_projection_controls(self):
        threads();rng=np.random.default_rng(8);d=rng.normal(size=(12,3));trend=np.array([.2,.3,.4,.5])
        x=torch.tensor(rng.normal(size=(7,3)),dtype=torch.float32)
        nets=[RidgeNet(trend,d,3,{**DEFAULTS,'mechanism':m}) for m in
              ['learned_projection','fixed_projection','additive_axes','no_curvature']]
        for n in nets:torch.testing.assert_close(n(x),nets[0](x),atol=0,rtol=0)
        self.assertTrue(torch.equal(nets[0].directions,nets[1].directions))
        self.assertFalse(nets[1].directions.requires_grad)
        self.assertFalse(nets[2].directions.requires_grad)
        self.assertTrue(torch.equal(nets[0].directions,nets[3].directions))

    def test_projection_derivative_and_curvature_are_actual(self):
        threads();rng=np.random.default_rng(9);net=RidgeNet(np.zeros(4),rng.normal(size=(12,3)),3,DEFAULTS).double()
        with torch.no_grad():net.coefficients.copy_(torch.tensor(rng.normal(size=(12,13))*.1))
        x=torch.tensor(rng.normal(size=(5,3)),dtype=torch.double)
        net(x).sum().backward();analytic=float(net.directions.grad[0,1]);old=float(net.directions[0,1].detach())
        with torch.no_grad():
            net.directions[0,1]=old+1e-5;a=float(net(x).sum())
            net.directions[0,1]=old-1e-5;b=float(net(x).sum());net.directions[0,1]=old
        self.assertAlmostEqual(analytic,(a-b)/2e-5,places=7)
        coeff=net.coefficients.detach().numpy();expected=np.mean(np.diff(coeff,n=2,axis=1)**2)
        self.assertAlmostEqual(float(net.curvature().detach()),expected,places=12)

    def test_fit_learns_response_and_projection_but_controls_freeze(self):
        x,y,p=data();a=run();d=a['model'].diagnostics(x)
        self.assertGreater(d['mean_projection_motion'],1e-5)
        self.assertGreater(d['coefficient_norm'],1e-4)
        self.assertGreater(d['log_function_correction_mae'],1e-4)
        self.assertGreater(float(a['model'].net.directions.grad.abs().sum()),1e-6)
        b=run({'mechanism':'fixed_projection'});self.assertLess(b['model'].diagnostics(x)['mean_projection_motion'],1e-7)
        c=run({'mechanism':'additive_axes'});self.assertEqual(c['model'].diagnostics(x)['mean_projection_motion'],0)
        unsmooth=run({'mechanism':'no_curvature'})
        self.assertTrue(all(r['curvature_penalty']==0 for r in unsmooth['curves'][1:]))
        self.assertTrue(any(r['curvature_penalty']>0 for r in a['curves'][1:]))

    def test_query_parent_independence_and_exact_reload(self):
        x,y,p=data();r=run();m=r['model'];q=x[:7].copy();changed=q.copy();changed[3:]=1e8
        np.testing.assert_array_equal(m.predict(q,p[:7])[:3],m.predict(changed,p[:7])[:3])
        np.testing.assert_array_equal(r['prediction'][:,0],p[:7,0])
        alt=p[:7].copy();alt[:,1]+=300
        np.testing.assert_array_equal(m.predict(q,alt)[:,1],r['prediction'][:,1])
        r2=run(query=changed)
        for k,v in m.net.state_dict().items():torch.testing.assert_close(v,r2['model'].net.state_dict()[k],atol=0,rtol=0)
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'ridge.pt';m.save(f);restored=RidgeModel.load(f)
            np.testing.assert_array_equal(restored.predict(q,p[:7]),r['prediction'])

    def test_inner_labels_choose_epoch_not_training_and_fit_stats_rebuilt(self):
        x,y,p=data();a=run(labels=y[:7]);b=run(labels=y[:7]+30)
        self.assertEqual([v['training_normalized_physical_L1'] for v in a['curves']],
                         [v['training_normalized_physical_L1'] for v in b['curves']])
        changed=y.copy();changed[:,1]**=1.3
        r=fit_predict({},x,changed,p,x[:7],p[:7],NAMES,42,selected_settings={'epochs':2})
        self.assertAlmostEqual(r['model'].center,float(np.median(np.log(changed[:,1]))))
        self.assertNotEqual(r['model'].scale,a['model'].scale)

    def test_epoch_zero_means_linear_fit_and_domain(self):
        x,y,p=data();r=run(epochs=0)
        self.assertEqual(r['selected_settings']['epochs'],0)
        self.assertEqual(r['model'].diagnostics(x)['log_function_correction_mae'],0)
        self.assertTrue(np.isfinite(r['prediction']).all());self.assertTrue((r['prediction']>0).all())
        self.assertEqual(len(r['curves']),1)

    def test_failclosed_unregistered_budget_and_cancellation(self):
        x,y,p=data()
        for c in ({'mechanism':'other'},{'ridges':24},{'teacher':True},{'curvature':.02}):
            with self.assertRaises(ValueError):run(c)
        def stop():raise RuntimeError('cancel')
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,42,selected_settings={'epochs':2},callback=stop)

if __name__=='__main__':unittest.main()
