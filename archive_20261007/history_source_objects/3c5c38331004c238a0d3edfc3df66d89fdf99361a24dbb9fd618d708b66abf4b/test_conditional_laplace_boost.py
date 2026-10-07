import pathlib
import tempfile
import unittest
import numpy as np
import conditional_laplace_boost as m

NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp',
 'coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff',
 'lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg',
 'air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']

def fixture(n=180):
    g=np.random.default_rng(81);x=g.normal(size=(n,22));x[:,-1]=g.integers(0,3,n)
    residual=2*x[:,11]+g.laplace(size=n)*np.exp(.6*x[:,11])
    parent=np.column_stack((500+10*x[:,0],125+2*x[:,4]))
    y=parent.copy();y[:,1]+=residual
    return x,y,parent

def frozen(c,epochs=24):return {**m.DEFAULTS,**c,'epochs':epochs}

class ConditionalLaplaceTests(unittest.TestCase):
    def test_analytic_gradient_and_fisher(self):
        z=np.array([1.,4.]);mu=np.array([0.,2.]);s=np.array([.2,-.3]);h=1e-6
        a,b=m.gradients(z,mu,s,False)
        for i in range(2):
            delta=np.zeros(2);delta[i]=h
            self.assertAlmostEqual((m.objective(z,mu+delta,s)-m.objective(z,mu-delta,s))/(2*h),a[i]/2,places=6)
            self.assertAlmostEqual((m.objective(z,mu,s+delta)-m.objective(z,mu,s-delta))/(2*h),b[i]/2,places=6)
        an,bn=m.gradients(z,mu,s,True)
        np.testing.assert_allclose(an,a*np.exp(2*s));np.testing.assert_array_equal(bn,b)
        g=np.random.default_rng(1);sample=g.laplace(2.,1.7,150000)
        scores=np.array(m.gradients(sample,np.full(len(sample),2.),np.full(len(sample),np.log(1.7)),False))
        np.testing.assert_allclose(scores@scores.T/len(sample),np.diag([1/1.7**2,1]),atol=.012)

    def test_real_scale_learning_and_fixed_control(self):
        x,y,p=fixture();q=x[:17]
        c={'learn_scale':True}
        a=m.fit_predict(c,x,y,p,q,p[:17],NAMES,12,selected_settings=frozen(c))
        self.assertLess(a['curves'][-1]['fit_laplace_nll'],a['curves'][0]['fit_laplace_nll'])
        self.assertGreater(a['curves'][-1]['fit_log_scale_std'],.02)
        nll=[r['fit_laplace_nll'] for r in a['curves']];self.assertTrue(np.all(np.diff(nll)<=1e-10))
        c={'learn_scale':False};b=m.fit_predict(c,x,y,p,q,p[:17],NAMES,12,selected_settings=frozen(c))
        self.assertTrue(all(r['fit_log_scale_std']==0 for r in b['curves']))
        self.assertFalse(np.array_equal(a['prediction'],b['prediction']))

    def test_query_population_and_parent_isolation(self):
        x,y,p=fixture();q=x[:9];c={};settings=frozen(c)
        a=m.fit_predict(c,x,y,p,q,p[:9],NAMES,12,selected_settings=settings)
        b=m.fit_predict(c,x,y,p,np.r_[q,np.full((1,22),99.)],np.r_[p[:9],[[600,120]]],NAMES,12,selected_settings=settings)
        self.assertEqual(a['curves'],b['curves']);np.testing.assert_array_equal(a['prediction'],b['prediction'][:9])
        altered=p[:9].copy();altered[:,1]+=4
        pred=a['model'].predict(q,altered)
        np.testing.assert_allclose(pred[:,1]-a['prediction'][:,1],4,atol=1e-13)
        np.testing.assert_array_equal(pred[:,0],altered[:,0])

    def test_selection_only_changes_selected_epoch_not_fit_path(self):
        x,y,p=fixture(140);a=m.fit_predict({},x[:100],y[:100],p[:100],x[100:],p[100:],NAMES,11,selection_y=y[100:])
        altered=y[100:].copy();altered[:,1]+=20
        b=m.fit_predict({},x[:100],y[:100],p[:100],x[100:],p[100:],NAMES,11,selection_y=altered)
        for aa,bb in zip(a['curves'],b['curves']):
            self.assertEqual({k:v for k,v in aa.items() if k!='selection_time_mae'},
                             {k:v for k,v in bb.items() if k!='selection_time_mae'})
        expected=int(np.argmin([r['selection_time_mae'] for r in a['curves']]))
        self.assertEqual(a['selected_settings']['epochs'],expected)

    def test_current_fit_rebuild_and_exact_saved_model(self):
        x,y,p=fixture();q=x[:12];a=m.fit_predict({},x,y,p,q,p[:12],NAMES,9,selected_settings=frozen({}))
        np.testing.assert_array_equal(a['prediction'][:,0],p[:12,0])
        self.assertEqual(a['model'].center,float(np.median(y[:,1]-p[:,1])))
        b=m.fit_predict({},x[:90],y[:90],p[:90],q,p[:12],NAMES,9,selected_settings=frozen({}))
        self.assertNotEqual(a['model'].scale,b['model'].scale)
        temp=pathlib.Path(__file__).parent/'.test_temp';temp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp) as t:
            path=pathlib.Path(t)/'model.pt';a['model'].save(path);loaded=m.ConditionalLaplaceModel.load(path)
            np.testing.assert_array_equal(loaded.predict(q,p[:12]),a['prediction'])

    def test_direct_origin_and_euclidean_control(self):
        x,y,p=fixture();q=x[:12];c={'origin':'direct','gradient':'euclidean'}
        a=m.fit_predict(c,x,y,p,q,p[:12],NAMES,15,selected_settings=frozen(c))
        changed=p[:12].copy();changed[:,1]+=40
        np.testing.assert_array_equal(a['prediction'][:,1],a['model'].predict(q,changed)[:,1])
        self.assertEqual(a['model'].center,float(np.median(y[:,1])))
        mu,scale=a['model'].distribution(q,p[:12]);self.assertTrue((scale>0).all())
        np.testing.assert_array_equal(mu,a['prediction'][:,1])

    def test_invalid_protocol_and_owned_cancellation(self):
        x,y,p=fixture()
        with self.assertRaises(ValueError):m.fit_predict({},x,y,p,x,p,NAMES,1)
        with self.assertRaises(ValueError):m.fit_predict({},x,y,p,x,p,NAMES,1,selected_settings=frozen({'gradient':'euclidean'}))
        with self.assertRaises(ValueError):m.fit_predict({'max_iterations':5},x,y,p,x,p,NAMES,1,selection_y=y)
        def stop():raise RuntimeError('owned cancellation')
        with self.assertRaisesRegex(RuntimeError,'owned cancellation'):
            m.fit_predict({},x,y,p,x,p,NAMES,1,selection_y=y,callback=stop)

if __name__=='__main__':unittest.main()
