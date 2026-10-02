import unittest,json,hashlib,tempfile
from pathlib import Path
import numpy as np
import sparse_expert_readout as m
import test_member_objective as fxt
from test_conditional_laplace_boost import NAMES,fixture
ROOT=Path(__file__).resolve().parent
(ROOT/'.test_temp').mkdir(exist_ok=True);tempfile.tempdir=str(ROOT/'.test_temp')
class Contracts(unittest.TestCase):
    def setUp(self):
        self.f=fxt.JointTests();self.f.setUp();self.f.y[:,1]=[5.,6.,8.,10.]
        self.cfg={k:self.f.config[k] for k in ('warm_entries','fit_idx','query_idx')}
    def tearDown(self):self.f.tearDown()
    def call(self,config=None,selection=None,settings=None,x=None):
        return m.fit_predict(config or self.cfg,self.f.x if x is None else x,self.f.y,self.f.parent,self.f.qx,self.f.qparent,['a','b'],17,selection_y=selection,selected_settings=settings)
    def test_exact_median_outlier_and_primal_dual_LP_certificates(self):
        y=np.r_[np.ones(30)*2.,100.];w,st=m.fit_lp(np.ones((31,1)),y)
        self.assertAlmostEqual(w[0],2.);self.assertAlmostEqual(st['objective'],98/31)
        self.assertTrue(st['success']);self.assertLess(abs(st['duality_gap']),1e-8)
        self.assertLess(st['stationarity_max'],1e-8);self.assertLess(st['complementarity_max'],1e-8)
    def test_actual_sparse_support_and_zero_penalty_control(self):
        g=np.random.default_rng(9);z=np.c_[np.ones(80),g.normal(size=(80,10))];y=2*z[:,1]+.05*g.normal(size=80)
        a,sa=m.fit_lp(z,y,'sparse');b,sb=m.fit_lp(z,y,'none')
        self.assertLessEqual(sa['nonzero_slopes'],sb['nonzero_slopes']);self.assertGreater(sa['nonzero_slopes'],0)
        self.assertLessEqual(sb['objective'],abs(z@a-y).mean()+1e-7)
        self.assertAlmostEqual(sa['objective'],abs(z@a-y).mean()+.01*abs(a[1:]).sum())
        self.assertLess(sa['objective'],abs(y).mean())
    def test_real_warm_head_learning_frozen_bases_and_representation_control(self):
        a=self.call(selection=self.f.qparent);b=self.call({**self.cfg,'basis':'prediction'},settings={'epochs':1})
        self.assertTrue(all(not p.requires_grad for p in a['model'].features.network.parameters()))
        self.assertTrue(any(abs(w).max()>.01 for w in a['model'].coefficients))
        self.assertTrue(all(len(w)==2 for w in b['model'].coefficients));self.assertTrue(all(len(w)==6 for w in a['model'].coefficients))
        self.assertTrue(all(s['success'] for s in a['curves'][0]['head_LP_certificates']))
        np.testing.assert_array_equal(a['prediction'][:,0],self.f.qparent[:,0])
    def test_query_truth_population_and_residual_parent_boundary(self):
        c={**self.cfg,'origin':'residual'};a=self.call(c,selection=self.f.qparent);b=self.call(c,selection=self.f.qparent+900)
        self.assertEqual(a['curves'],b['curves'])
        for w,v in zip(a['model'].coefficients,b['model'].coefficients):np.testing.assert_array_equal(w,v)
        np.testing.assert_array_equal(a['prediction'],b['prediction'])
        ext=np.r_[self.f.qx,self.f.qx*99];p=np.r_[self.f.qparent,self.f.qparent]
        np.testing.assert_array_equal(a['model'].predict(ext,p)[:2],a['prediction'])
        np.testing.assert_allclose(a['model'].predict(self.f.qx,self.f.qparent+4)-a['prediction'],4,atol=1e-12)
    def test_current_fit_refit_raw_Time_schema_and_self_contained_reload(self):
        x,y,p=fixture(40);c={'representation':'raw'}
        a=m.fit_predict(c,x[:30],y[:30],p[:30],x[30:],p[30:],NAMES,17,selected_settings={'epochs':1})
        feature=a['model'].features
        self.assertEqual(feature.group_sizes,(len(feature.raw_indices)+len(feature.prep.levels)+1,))
        self.assertEqual(len(feature.raw_indices),9);self.assertEqual(a['model'].raw_anchor,float(np.median(y[:30,1])))
        np.testing.assert_array_equal(a['prediction'][:,0],p[30:,0])
        b=self.call(settings={'epochs':1});d=self.call(settings=b['selected_settings'],x=self.f.x+2)
        self.assertFalse(np.array_equal(b['model'].centers[0],d['model'].centers[0]))
        path=self.f.root/'m.pt';b['model'].save(path)
        for e in self.f.entries:Path(e['checkpoint_path']).unlink()
        Path(self.f.entries[0]['source_path']).unlink()
        np.testing.assert_array_equal(m.SparseReadoutModel.load(path).predict(self.f.qx,self.f.qparent),b['prediction'])
    def test_warm_overlap_and_full_data_deployment_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'overlaps'):self.call({**self.cfg,'query_idx':[10,20]},settings={'epochs':1})
        e=self.f.entries[0];path=Path(e['metadata_path']);v=json.loads(path.read_text('utf8'));v['fitted_full_data_model_loaded']=True
        path.write_text(json.dumps(v),'utf8');e['metadata_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError,'contaminated'):self.call(settings={'epochs':1})
    def test_fixed_config_nonfinite_and_owned_cancel(self):
        with self.assertRaises(ValueError):self.call()
        with self.assertRaises(ValueError):self.call({**self.cfg,'max_iterations':20000},settings={'epochs':1})
        with self.assertRaises(ValueError):m.fit_lp(np.ones((3,2)),np.array([1.,2.,np.nan]))
        def stop():raise RuntimeError('owned stop')
        with self.assertRaisesRegex(RuntimeError,'owned stop'):m.fit_lp(np.ones((4,2)),np.ones(4),callback=stop)
if __name__=='__main__':unittest.main()
