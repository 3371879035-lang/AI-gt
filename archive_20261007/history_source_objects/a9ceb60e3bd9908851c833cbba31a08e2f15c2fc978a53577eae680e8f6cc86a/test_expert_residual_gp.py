import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.base import clone
from expert_kernel import ExpertGeometryKernel
import expert_residual_gp as m
import test_member_objective as fixtures

ROOT=Path(__file__).resolve().parent
(ROOT/'.test_temp').mkdir(exist_ok=True);tempfile.tempdir=str(ROOT/'.test_temp')
NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp',
 'coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff',
 'lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg',
 'air_speed','furnace_throat_temp','pig','all_quality','consumption',
 'fuel_rate','coke_rate','spout_no']


class ExpertResidualContracts(unittest.TestCase):
    def test_kernel_formula_gradient_psd_and_actual_distinct_geometry(self):
        x=np.random.default_rng(12).normal(size=(10,7));q=x[:3]+.2
        for mode in ('additive','pooled'):
            k=ExpertGeometryKernel((3,4),mode,1.3,.2);K,G=k(x,eval_gradient=True)
            ds=[cdist(x[:,a:a+n],x[:,a:a+n],metric='sqeuclidean')/(n*1.3**2) for a,n in ((0,3),(3,4))]
            brute=.2*(np.mean([np.exp(-.5*d) for d in ds],0) if mode=='additive' else np.exp(-.5*np.mean(ds,0)))
            np.testing.assert_allclose(K,brute,atol=1e-14)
            self.assertGreaterEqual(np.linalg.eigvalsh(K).min(),-1e-12)
            np.testing.assert_array_equal(k.diag(x),np.diag(K));np.testing.assert_array_equal(clone(k)(x),K)
            for j in range(2):
                delta=np.zeros(2);delta[j]=1e-5
                numeric=(k.clone_with_theta(k.theta+delta)(x)-k.clone_with_theta(k.theta-delta)(x))/(2e-5)
                np.testing.assert_allclose(G[:,:,j],numeric,rtol=2e-6,atol=1e-8)
            np.testing.assert_array_equal(k(q,x)[0],k(np.r_[q,100*q],x)[0])
        self.assertGreater(np.abs(ExpertGeometryKernel((3,4),'additive')(x)-ExpertGeometryKernel((3,4),'pooled')(x)).max(),1e-4)

    def fixture_fit(self,f,**cfg):
        f.y[:,1]=[5.,6.,8.,10.]
        c={**f.config,**cfg}
        return m.fit_predict(c,f.x,f.y,f.parent,f.qx,f.qparent,['a','b'],17,selected_settings={'epochs':1})

    def test_warm_features_fit_scope_frozen_and_self_contained_reload(self):
        f=fixtures.JointTests();f.setUp()
        try:
            a=self.fixture_fit(f);model=a['model']
            self.assertEqual(len(model.features.checkpoints),7)
            self.assertTrue(all(not p.requires_grad for p in model.features.network.parameters()))
            np.testing.assert_array_equal(a['prediction'][:,0],f.qparent[:,0])
            self.assertGreater(abs(a['prediction'][:,1]-f.qparent[:,1]).max(),.1)
            np.testing.assert_array_equal(model.features.centers[0],model.features.raw_groups(f.x)[0].mean(0))
            path=f.root/'model.pt';model.save(path)
            for e in f.entries:Path(e['checkpoint_path']).unlink()
            Path(f.entries[0]['source_path']).unlink()
            loaded=m.ExpertResidualModel.load(path)
            np.testing.assert_array_equal(loaded.predict(f.qx,f.qparent),a['prediction'])
            self.assertNotIn('warm_entries',model.config)
        finally:f.tearDown()

    def test_query_labels_population_and_parent_cannot_fit_geometry(self):
        f=fixtures.JointTests();f.setUp()
        try:
            f.y[:,1]=[5.,6.,8.,10.]
            args=(f.config,f.x,f.y,f.parent,f.qx,f.qparent,['a','b'],17)
            a=m.fit_predict(*args,selection_y=np.ones((2,2)))
            b=m.fit_predict(*args,selection_y=np.ones((2,2))*900)
            np.testing.assert_array_equal(a['model'].kernel.theta,b['model'].kernel.theta)
            np.testing.assert_array_equal(a['model'].alpha,b['model'].alpha)
            np.testing.assert_array_equal(a['prediction'],b['prediction'])
            np.testing.assert_array_equal(a['model'].predict(np.r_[f.qx,f.qx*50],np.r_[f.qparent,f.qparent])[:2],a['prediction'])
            np.testing.assert_allclose(a['model'].predict(f.qx,f.qparent+7)-a['prediction'],7,atol=1e-12,rtol=0)
        finally:f.tearDown()

    def test_warm_overlap_mismatched_hash_and_deployment_fail_closed(self):
        f=fixtures.JointTests();f.setUp()
        try:
            with self.assertRaisesRegex(ValueError,'overlaps'):self.fixture_fit(f,query_idx=[10,20])
            with self.assertRaisesRegex(ValueError,'fit_idx mismatch'):self.fixture_fit(f,fit_idx=[13,12,11,10])
            path=Path(f.entries[0]['metadata_path']);v=json.loads(path.read_text('utf8'));v['fitted_full_data_model_loaded']=True
            path.write_text(json.dumps(v),'utf8');f.entries[0]['metadata_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,'contaminated'):self.fixture_fit(f)
        finally:f.tearDown()

    def test_actual_additive_quantile_hidden_shapes(self):
        f=fixtures.JointTests();f.setUp()
        try:
            raw=(ROOT/'data/warm_experts/source/distribution.py').read_bytes();source=f.root/'actual.py';source.write_bytes(raw)
            ns={'__name__':'_actual_expert_kernel_test'};exec(compile(raw.decode('utf-8-sig'),str(source),'exec'),ns)
            for i,e in enumerate(f.entries):
                recipe=ns['validate_recipe'](dict(backbone='additive',mode='auxiliary_quantiles' if i==6 else 'median_mae',
                    target_scope='time',input_features=['a','b'],width=4,depth=2))
                net=ns['_model'](2,f.y,[1],recipe,i);path=Path(e['checkpoint_path'])
                torch.save(dict(recipe=recipe,cols=[1],seed=i,center=[0.,0.],scale=[1.,1.],state_dict=net.state_dict()),path)
                e['checkpoint_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
                e['source_path']=str(source);e['source_sha256']=hashlib.sha256(raw).hexdigest()
            a=self.fixture_fit(f,inference='laplace')
            self.assertEqual(a['model'].features.group_sizes,(9,)*7)
            self.assertTrue(np.isfinite(a['prediction']).all())
            self.assertTrue(a['curves'][0]['map_trace'][-1]['iterations']<=200)
        finally:f.tearDown()

    def test_raw_schema_fixed_refit_and_physical_residual_normalization(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(24,22));x[:,-1]=rng.integers(1,3,24)
        y=np.c_[500+20*x[:,0],125+5*x[:,1]];p=y+np.c_[x[:,2],2*x[:,3]]
        cfg=dict(representation='raw',geometry='pooled')
        a=m.fit_predict(cfg,x[:18],y[:18],p[:18],x[18:],p[18:],NAMES,17,selected_settings={'epochs':1})
        self.assertEqual(a['model'].features.group_sizes,(12,))
        self.assertAlmostEqual(a['model'].center,np.median(y[:18,1]-p[:18,1]))
        self.assertAlmostEqual(a['model'].scale,np.std(y[:18,1]-p[:18,1]))
        b=m.fit_predict(cfg,x[:18]*2,y[:18],p[:18],x[18:],p[18:],NAMES,17,selected_settings={'epochs':1})
        np.testing.assert_allclose(b['model'].features.prep.center,2*a['model'].features.prep.center)
        np.testing.assert_array_equal(a['prediction'][:,0],p[18:,0])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'raw.pt';a['model'].save(path)
            np.testing.assert_array_equal(m.ExpertResidualModel.load(path).predict(x[18:],p[18:]),a['prediction'])

    def test_protocol_budget_and_callback_fail_closed(self):
        f=fixtures.JointTests();f.setUp()
        try:
            def stop():raise RuntimeError('own session stop')
            with self.assertRaisesRegex(RuntimeError,'own session stop'):
                m.fit_predict(f.config,f.x,f.y,f.parent,f.qx,f.qparent,['a','b'],17,selected_settings={'epochs':1},callback=stop)
            with self.assertRaisesRegex(ValueError,'Fixed declared budget'):self.fixture_fit(f,max_optimizer_iterations=46)
            with self.assertRaisesRegex(ValueError,'Inner selection OR'):
                m.fit_predict(f.config,f.x,f.y,f.parent,f.qx,f.qparent,['a','b'],17,selection_y=f.qparent,selected_settings={'epochs':1})
        finally:f.tearDown()


if __name__=='__main__':unittest.main()
