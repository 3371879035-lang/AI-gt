import json
import pickle
from pathlib import Path
import unittest
import numpy as np
import torch
from loss_model import create,original_unit_objective,recommended_configs


def fixture():
    rng=np.random.default_rng(413)
    features=rng.normal(size=(30,22))
    base=np.column_stack([300+10*features[:,0],100+3*features[:,11]])
    dt=.025*np.tanh(features[:,15])+ .008*np.tanh(features[:,5]*features[:,17])
    rate=.015*np.tanh(features[:,16])
    y=base*np.exp(np.column_stack([dt+rate,dt]))
    return np.column_stack([features,base]),y


class TestResidualLoss(unittest.TestCase):
    def test_baseline_and_zero_step_exact(self):
        x,y=fixture()
        for mechanism in ['baseline','independent','rate_time']:
            m=create({'mechanism':mechanism})
            history=m.fit(x,y,fixed=0,selection={'bad':None})
            self.assertEqual(history['steps'],0)
            np.testing.assert_array_equal(m.predict(x),x[:,-2:])

    def test_fixed_malformed_selection_and_save_load(self):
        x,y=fixture()
        for mechanism in ['independent','rate_time']:
            a,b=create({'mechanism':mechanism}),create({'mechanism':mechanism})
            a.fit(x,y,fixed=6,selection=(x[:5],y[:5]),seed=1)
            b.fit(x,y,fixed=6,selection={'not_query':None},seed=1)
            np.testing.assert_array_equal(a.predict(x),b.predict(x))
            restored=pickle.loads(pickle.dumps(a))
            np.testing.assert_array_equal(a.predict(x),restored.predict(x))
            self.assertTrue(np.isfinite(a.predict(x)).all())
            self.assertTrue((a.predict(x)>0).all())

    def test_selection_never_changes_fit_graph_or_trajectory(self):
        x,y=fixture()
        a,b=create({'max_steps':8}),create({'max_steps':8})
        ra=a.fit(x[:24],y[:24],selection=(x[24:],y[24:]),seed=2)
        altered=x[24:].copy()
        altered[:,:22]*=1000
        rb=b.fit(x[:24],y[:24],selection=(altered,2*y[24:]),seed=2)
        self.assertEqual(ra['selected_pairs'],rb['selected_pairs'])
        for u,v in zip(ra['curves'],rb['curves']):
            self.assertEqual(u['fit_objective'],v['fit_objective'])
            self.assertEqual(u['training'],v['training'])
            self.assertEqual(u['coefficient_l2'],v['coefficient_l2'])
        best=max(ra['curves'],key=lambda row:row['selection']['score'])['step']
        self.assertEqual(ra['steps'],best)
        refit=create({'max_steps':8})
        refit.fit(x[:24],y[:24],fixed=best,seed=2)
        np.testing.assert_array_equal(a.predict(x),refit.predict(x))

    def test_original_unit_objective_gradient(self):
        target=torch.tensor([[300.,100.],[305.,110.]],dtype=torch.float64)
        pred=torch.tensor([[301.,99.],[303.,111.]],dtype=torch.float64,requires_grad=True)
        eps=.0005*target.mean(0)
        value=original_unit_objective(pred,target,eps)
        value.backward()
        analytic=float(pred.grad[0,0])
        with torch.no_grad():
            plus=pred.detach().clone();minus=pred.detach().clone()
            plus[0,0]+=.0001;minus[0,0]-=.0001
            finite=float((original_unit_objective(plus,target,eps)-original_unit_objective(minus,target,eps))/.0002)
        self.assertAlmostEqual(analytic,finite,places=11)

    def test_coupled_coordinate_and_actual_function_shape_change(self):
        x,y=fixture()
        m=create({'mechanism':'rate_time'})
        result=m.fit(x,y,fixed=10,seed=0)
        phi=m._phi(x)
        with torch.no_grad():
            raw=m.net.raw(phi).numpy()
            p=m.predict(x)
        np.testing.assert_allclose(p[:,0]/x[:,-2],np.exp(raw[:,0]+raw[:,1]),atol=1e-13,rtol=1e-13)
        np.testing.assert_allclose(p[:,1]/x[:,-1],np.exp(raw[:,0]),atol=1e-13,rtol=1e-13)
        self.assertGreater(np.std(p[:,1]/x[:,-1]),1e-5)
        self.assertGreater(result['curves'][-1]['mean_absolute_prediction_change'][1],1e-5)
        self.assertEqual(m.maps[0].fields,[11,15,4,5,17,12,21,10,9,20])

    def test_original_unit_loss_rescaling_and_mechanism_configs(self):
        target=torch.tensor([[300.,100.],[305.,110.]],dtype=torch.float64)
        prediction=target+torch.tensor([[1.,-1.],[-2.,2.]],dtype=torch.float64)
        epsilon=.0005*target.mean(0)
        first=original_unit_objective(prediction,target,epsilon)
        factor=torch.tensor([100.,.01],dtype=torch.float64)
        second=original_unit_objective(prediction*factor,target*factor,epsilon*factor)
        torch.testing.assert_close(first,second,atol=1e-12,rtol=1e-12)
        configs=recommended_configs()
        self.assertEqual(len(configs),3)
        self.assertEqual(json.loads(json.dumps(configs)),configs)
        x,y=fixture()
        for cfg in configs:
            model=create(cfg)
            model.fit(x,y,fixed=0)
            np.testing.assert_array_equal(model.predict(x),x[:,-2:])


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TestResidualLoss)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    ready={'ready':result.wasSuccessful(),'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
           'actual_large_training_run':False,'mechanisms':recommended_configs()}
    Path(__file__).with_name('READY.json').write_text(json.dumps(ready,indent=2),encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
