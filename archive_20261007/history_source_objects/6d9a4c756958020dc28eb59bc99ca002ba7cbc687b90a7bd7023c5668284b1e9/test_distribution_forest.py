import tempfile,unittest
from pathlib import Path
import numpy as np
from distribution_forest import fit_predict,DistributionForestModel,tree_weights,readout,cdf_targets

NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']

def data(n=64):
    rng=np.random.default_rng(1702);x=rng.normal(size=(n,22));x[:,-1]=np.arange(n)%3
    y=np.c_[500+10*x[:,0],120+4*x[:,2]+np.where(x[:,6]>0,9,-4)]
    parent=np.c_[np.full(n,501.),np.full(n,122.)]
    return x,y,parent

def run(config=None,labels=None,epochs=3,n=64):
    x,y,p=data(n);qx=x[:11]+.07;qp=p[:11].copy()
    cfg=config or {};base=dict(origin='direct',split_objective='cdf',output_statistic='median',max_trees=32,min_leaf=12,sample_fraction=.8,cdf_intervals=32)
    return fit_predict(cfg,x,y,p,qx,qp,NAMES,17,selection_y=labels,
        selected_settings=None if labels is not None else {**base,**cfg,'epochs':epochs})

class Contracts(unittest.TestCase):
    def test_weighted_mixture_median_is_L1_optimal_not_average_medians(self):
        target=np.array([0.,1.,10.,20.]);w=np.array([[.4,.2,.1,.3]])
        median=readout(w,target,'median')[0];mean=readout(w,target,'mean')[0]
        self.assertEqual(median,1.);self.assertNotEqual(mean,median)
        risks=(w*np.abs(target[None]-target[:,None])).sum(1)
        self.assertLessEqual(float((w*np.abs(target-median)).sum()),float(risks.min())+1e-12)

    def test_cdf_split_loss_equals_weighted_Brier_integral(self):
        target=np.array([1.,1.,2.,3.,7.,30.]);z,t,width=cdf_targets(target)
        p=(target[:,None]<=t).mean(0);encoded_mean=z.mean(0)
        loss=np.square(z-encoded_mean).sum(1).mean()
        brute=((target[:,None]<=t)-p)**2
        self.assertAlmostEqual(loss,float((brute*width/width.sum()).sum(1).mean()),12)
        self.assertTrue(np.all(np.diff(t)>=0));self.assertTrue(np.all(width>=0))

    def test_same_partition_mean_control_and_self_memory_exclusion(self):
        median=run();mean=run(dict(output_statistic='mean'));x,y,p=data()
        for a,b in zip(median['model'].members,mean['model'].members):
            np.testing.assert_array_equal(a['sample'],b['sample'])
            np.testing.assert_array_equal(a['tree'].tree_.threshold,b['tree'].tree_.threshold)
        m=median['model'];w=sum(tree_weights(a,m.features(x),len(x),np.arange(len(x))) for a in m.members)/len(m.members)
        np.testing.assert_array_equal(np.diag(w),np.zeros(len(x)))
        np.testing.assert_allclose(w.sum(1),1)
        self.assertGreater(float(np.abs(median['prediction']-mean['prediction']).max()),.01)

    def test_query_population_category_parent_and_exact_reload(self):
        r=run();m=r['model'];x,y,p=data();qx=x[:11]+.07;qp=p[:11].copy()
        other=qx.copy();other[2:,0]=1e6;other[2:,-1]=999
        np.testing.assert_array_equal(m.predict(qx,qp)[:2],m.predict(other,qp)[:2])
        np.testing.assert_array_equal(r['prediction'][:,0],qp[:,0])
        moved=qp.copy();moved[:,1]+=999
        np.testing.assert_array_equal(m.predict(qx,moved)[:,1],r['prediction'][:,1])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt';m.save(path)
            np.testing.assert_array_equal(DistributionForestModel.load(path).predict(qx,qp),r['prediction'])

    def test_inner_labels_choose_prefix_not_splits_or_support(self):
        x,y,p=data();a=run(labels=y[:11]);b=run(labels=y[:11]+400)
        for ra,rb in zip(a['curves'],b['curves']):
            self.assertEqual(ra['fit_time_mae_with_estimation_self_exclusion'],rb['fit_time_mae_with_estimation_self_exclusion'])
            self.assertEqual(ra['leaf_count'],rb['leaf_count'])
        self.assertEqual(a['selected_settings']['fit_only_support_quantiles'],b['selected_settings']['fit_only_support_quantiles'])
        settings=a['selected_settings'];r=fit_predict({},x[11:],y[11:],p[11:],x[:11],p[:11],NAMES,17,selected_settings=settings)
        self.assertEqual(len(r['model'].target),53)
        self.assertEqual(len(r['model'].members),settings['epochs'])
        self.assertFalse(np.array_equal(r['model'].prep.center,a['model'].prep.center))

    def test_residual_and_zero_prefix_rebuild_target_memory(self):
        x,y,p=data();r=run(dict(origin='residual'),epochs=0)
        np.testing.assert_array_equal(r['model'].target,y[:,1]-p[:,1])
        np.testing.assert_allclose(r['prediction'][:,1],p[:11,1]+np.median(y[:,1]-p[:,1]))
        r=run(dict(split_objective='point'))
        self.assertEqual(r['model'].members[0]['tree'].n_outputs_,1)
        self.assertEqual(run()['model'].members[0]['tree'].n_outputs_,31)

    def test_domain_budget_protocol_and_owned_cancellation(self):
        with self.assertRaises(ValueError):run(dict(max_trees=40))
        with self.assertRaises(ValueError):run(dict(origin='unseen'))
        x,y,p=data()
        def cancel():raise RuntimeError('owned stop')
        with self.assertRaises(RuntimeError):
            fit_predict({},x,y,p,x[:11],p[:11],NAMES,17,selection_y=y[:11],callback=cancel)
        with self.assertRaises(ValueError):
            fit_predict({},x,y,p,x[:11],p[:11],NAMES,17)

if __name__=='__main__':unittest.main()
