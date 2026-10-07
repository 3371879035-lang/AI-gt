from pathlib import Path
import unittest,tempfile,json
import numpy as np
from ordered_trend_boost import fit_predict,TrendPrep,OrderedTrendModel,DEFAULTS,TIME_FIELDS
from model_common import threads
ROOT=Path(__file__).resolve().parent
def fixture():
    names=list(TIME_FIELDS[:-2])+['coke_rate']+[f'other_{i}' for i in range(12)]+['spout_no']
    # TIME_FIELDS contains9numeric fields plus nominal spout.
    assert len(names)==22
    rng=np.random.default_rng(8);x=rng.normal(size=(84,22));x[:,21]=rng.choice([1,3],84)
    y=np.c_[500+22*x[:,0]+15*x[:,1]**2,120+12*x[:,0]+4*np.sin(x[:,1])]
    parent=y-np.c_[10*x[:,2],2*x[:,3]]
    return x,y,parent,names
class Contracts(unittest.TestCase):
    def setUp(self):threads();self.x,self.y,self.p,self.names=fixture()
    def fit(self,c=None,sy=None,fixed=None,q=None):
        c={'max_epochs':12,**(c or {})};q=self.x[60:] if q is None else q
        return fit_predict(c,self.x[:60],self.y[:60],self.p[:60],q,
          self.p[60:] if len(q)==24 else np.tile(self.p[60],(len(q),1)),self.names,17,
          selection_y=self.y[60:] if sy is None and fixed is None else sy,selected_settings=fixed)
    def test_fit_local_trend_and_nominal_schema(self):
        prep=TrendPrep(self.x[:60],self.names,'Iron');p=prep.pool(self.x[60:]);self.assertEqual(p.num_col(),22)
        self.assertEqual(p.get_cat_feature_indices(),[21]);self.assertEqual(TrendPrep(self.x[:60],self.names,'Time').pool(self.x[60:]).num_col(),10)
        q=self.x[60:].copy();q[:,21]=np.nan;q[0,0]=np.nan
        self.assertTrue(np.isfinite(prep.design(q)).all());self.assertEqual(prep.design(q)[0,-1],1.)
        center=prep.center.copy();prep.pool(self.x*100);prep.design(self.x*100);np.testing.assert_array_equal(center,prep.center)
    def test_zero_prefix_trend_and_residual_identity(self):
        s={**DEFAULTS,'max_epochs':12,'epochs':0};r=self.fit(fixed=s);m=r['model']
        np.testing.assert_array_equal(r['prediction'][:,0],np.exp(m.center+m.scale*m.baseline(self.x[60:])))
        np.testing.assert_array_equal(r['prediction'][:,1],self.p[60:,1])
        c=dict(origin='residual',link='physical',loss='MAE');s={**s,**c}
        r=self.fit(c,fixed=s);np.testing.assert_array_equal(r['prediction'],self.p[60:])
    def test_native_ordered_plain_control_and_actual_learning(self):
        s={**DEFAULTS,'max_epochs':12,'epochs':12};a=self.fit(fixed=s)
        c={'boosting':'Plain'};b=self.fit(c,fixed={**s,**c})
        self.assertEqual(a['model'].tree.get_all_params()['boosting_type'],'Ordered')
        self.assertEqual(b['model'].tree.get_all_params()['boosting_type'],'Plain')
        self.assertEqual(a['model'].tree.get_all_params()['thread_count'] if 'thread_count' in a['model'].tree.get_all_params() else a['model'].tree.get_params()['thread_count'],1)
        np.testing.assert_array_equal(a['model'].trend.coef_,b['model'].trend.coef_)
        self.assertFalse(np.allclose(a['model'].tree.predict(a['model'].prep.pool(self.x[:60])),0))
        self.assertLess(a['curves'][-1]['fit_coordinate_residual_loss'],a['curves'][0]['fit_coordinate_residual_loss'])
    def test_query_labels_checkpoint_only(self):
        a=self.fit();b=self.fit(sy=self.y[60:]*np.array([1.1,1.]))
        for x,y in zip(a['curves'],b['curves']):
            self.assertEqual({k:v for k,v in x.items() if k!='selection_target_mae'}, {k:v for k,v in y.items() if k!='selection_target_mae'})
        f=self.fit(fixed=a['selected_settings']);g=self.fit(fixed=a['selected_settings'],q=self.x[60:]*10)
        np.testing.assert_array_equal(f['model'].trend.coef_,g['model'].trend.coef_)
        np.testing.assert_array_equal(f['model'].predict(self.x[60:],self.p[60:]),g['model'].predict(self.x[60:],self.p[60:]))
    def test_prefix_rebuilt_scope_and_serialized_equality(self):
        r=self.fit();f=self.fit(fixed=r['selected_settings'])
        self.assertEqual(f['selected_settings']['epochs'],r['selected_settings']['epochs'])
        changed=self.x[:60].copy();changed[:,0]+=4
        p=TrendPrep(changed,self.names,'Iron');self.assertNotEqual(p.center[0],r['model'].prep.center[0])
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            path=Path(temp)/'model.pt';f['model'].save(path);m=OrderedTrendModel.load(path)
            np.testing.assert_array_equal(m.predict(self.x[60:],self.p[60:]),f['prediction'])
    def test_target_and_objective_controls(self):
        s={**DEFAULTS,'max_epochs':12,'epochs':8};a=self.fit({'loss':'MAE'},fixed={**s,'loss':'MAE'})
        self.assertEqual(a['model'].tree.get_params()['loss_function'],'MAE')
        c={'target':'Time'};b=self.fit(c,fixed={**s,**c});np.testing.assert_array_equal(b['prediction'][:,0],self.p[60:,0])
        self.assertTrue(np.isfinite(a['prediction']).all());self.assertTrue((a['prediction']>0).all())
    def test_fail_closed_and_owned_cancellation(self):
        for bad in ({'depth':4},{'learning_rate':.01},{'max_epochs':513},{'origin':'residual'},{'target':'Both'}):
            with self.assertRaises(ValueError):self.fit(bad)
        with self.assertRaises(ValueError):self.fit(fixed={**DEFAULTS,'max_epochs':12,'epochs':13})
        with self.assertRaises(ValueError):TrendPrep(self.x,self.names[:-1]+['unknown'],'Iron')
        def cancel():raise RuntimeError('owned cancellation')
        with self.assertRaises(RuntimeError):fit_predict({'max_epochs':2},self.x,self.y,self.p,self.x[:2],self.p[:2],self.names,1,selection_y=self.y[:2],callback=cancel)
if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    if not result.wasSuccessful():raise SystemExit(1)
    from controller import save
    from datetime import datetime,timezone
    v=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'));old=v.get('ordered_trend_boost_tests',{}).get('passed',0)
    v['tests_passed']+=result.testsRun-old
    v['ordered_trend_boost_tests']=dict(passed=result.testsRun,failed=0,time=datetime.now(timezone.utc).isoformat(),
      scope='Nativeordered/plain/response/risk/fit-onlytrend/category/query/innerprefix/outerrebuild/reload/zero/budget/cancellation; engineering only')
    save(ROOT/'TEST_REPORT.json',v)
