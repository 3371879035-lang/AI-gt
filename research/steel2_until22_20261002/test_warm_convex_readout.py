import unittest,json,hashlib,tempfile
from pathlib import Path
import numpy as np
import warm_convex_readout as m
import test_member_objective as fxt
ROOT=Path(__file__).resolve().parent
(ROOT/'.test_temp').mkdir(exist_ok=True);tempfile.tempdir=str(ROOT/'.test_temp')
class Contracts(unittest.TestCase):
    def setUp(self):
        self.f=fxt.JointTests();self.f.setUp();self.f.y[:,1]=[5.,6.,8.,10.]
        self.cfg={k:self.f.config[k] for k in ('warm_entries','fit_idx','query_idx')}
    def tearDown(self):self.f.tearDown()
    def call(self,config=None,selection=None,settings=None,x=None):
        return m.fit_predict(config or self.cfg,self.f.x if x is None else x,self.f.y,self.f.parent,self.f.qx,self.f.qparent,['a','b'],17,selection_y=selection,selected_settings=settings)
    def test_ridge_exact_normal_equation_and_lad_objective_outlier(self):
        z=np.c_[np.ones(80),np.linspace(-1,1,80)];target=2*z[:,1];target[-1]+=100
        w,tr=m.solve_head(z,target,'ridge');d=np.array([1e-4,1.])
        np.testing.assert_allclose(w,np.linalg.solve(z.T@z+80*.01*np.diag(d),z.T@target),atol=1e-11)
        a,t=m.solve_head(z,target,'lad')
        obj=lambda b:abs(z@b-target).mean()+.005*np.dot(d*b,b)
        self.assertLess(obj(a),obj(w));self.assertLess(t[-1]['objective'],t[0]['objective'])
        self.assertLess(abs(z@a-2*z[:,1]).mean(),abs(z@w-2*z[:,1]).mean())
        self.assertIn('stationarity',t[-1]);self.assertLessEqual(len(t),201)
    def test_actual_warm_basis_readout_and_encoder_freeze(self):
        a=self.call(selection=self.f.qparent);model=a['model']
        self.assertTrue(all(not p.requires_grad for p in model.features.network.parameters()))
        self.assertTrue(any(abs(w).max()>.01 for w in model.coefficients))
        expected=model.features.raw_groups(self.f.x)
        np.testing.assert_array_equal(model.features.centers[0],expected[0].mean(0))
        np.testing.assert_array_equal(a['prediction'][:,0],self.f.qparent[:,0])
        self.assertEqual(a['curves'][0]['fit_target_scale'],float(self.f.y[:,1].std()))
        self.assertEqual(len(a['curves'][0]['member_optimizer_traces']),7)
    def test_exact_frozen_and_residual_origins_and_aggregation(self):
        a=self.call({**self.cfg,'risk':'frozen'},settings={'epochs':1});g=a['model'].features.raw_groups(self.f.qx)
        np.testing.assert_array_equal(a['prediction'][:,1],np.median(np.column_stack([x[:,-1] for x in g]),axis=1))
        b=self.call({**self.cfg,'risk':'frozen','origin':'residual'},settings={'epochs':1})
        np.testing.assert_array_equal(b['prediction'],self.f.qparent)
        c=self.call({**self.cfg,'risk':'ridge','aggregation':'mean'},settings={'epochs':1})
        d=self.call({**self.cfg,'risk':'ridge','aggregation':'median'},settings={'epochs':1})
        for w,v in zip(c['model'].coefficients,d['model'].coefficients):np.testing.assert_array_equal(w,v)
        np.testing.assert_array_equal(c['prediction'][:,1],c['model'].member_values(self.f.qx).mean(1))
    def test_query_truth_and_population_cannot_fit_readouts(self):
        a=self.call(selection=self.f.qparent);b=self.call(selection=self.f.qparent+900)
        self.assertEqual(a['curves'],b['curves'])
        for w,v in zip(a['model'].coefficients,b['model'].coefficients):np.testing.assert_array_equal(w,v)
        np.testing.assert_array_equal(a['prediction'],b['prediction'])
        ext=np.r_[self.f.qx,self.f.qx*99];p=np.r_[self.f.qparent,self.f.qparent]
        np.testing.assert_array_equal(a['model'].predict(ext,p)[:2],a['prediction'])
        changed=self.f.qparent+5
        np.testing.assert_array_equal(a['model'].predict(self.f.qx,changed)[:,1],a['prediction'][:,1])
    def test_refit_current_fit_statistics_and_self_contained_reload(self):
        a=self.call(settings={'epochs':1});b=self.call(settings=a['selected_settings'],x=self.f.x+2)
        self.assertFalse(np.array_equal(a['model'].features.centers[0],b['model'].features.centers[0]))
        path=self.f.root/'m.pt';a['model'].save(path)
        for e in self.f.entries:Path(e['checkpoint_path']).unlink()
        Path(self.f.entries[0]['source_path']).unlink()
        np.testing.assert_array_equal(m.ConvexReadoutModel.load(path).predict(self.f.qx,self.f.qparent),a['prediction'])
    def test_warm_overlap_hash_and_full_deployment_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'overlaps'):self.call({**self.cfg,'query_idx':[10,20]},settings={'epochs':1})
        e=self.f.entries[0];path=Path(e['metadata_path']);v=json.loads(path.read_text('utf8'));v['fitted_full_data_model_loaded']=True
        path.write_text(json.dumps(v),'utf8');e['metadata_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError,'contaminated'):self.call(settings={'epochs':1})
    def test_budget_configuration_and_owned_cancel(self):
        with self.assertRaises(ValueError):self.call()
        with self.assertRaises(ValueError):self.call({**self.cfg,'max_iterations':201},settings={'epochs':1})
        with self.assertRaises(ValueError):self.call({**self.cfg,'penalty':.02},settings={'epochs':1})
        def stop():raise RuntimeError('owned stop')
        with self.assertRaisesRegex(RuntimeError,'owned stop'):
            m.solve_head(np.ones((4,2)),np.ones(4),'lad',callback=stop)
if __name__=='__main__':unittest.main()
