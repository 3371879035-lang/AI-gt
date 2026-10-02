import pickle
import unittest
import numpy as np
from scipy.linalg import solve_triangular
from quantile_model import WeightedGeometry, QuantileChain, create, recommended_configs
from primitives import weighted_joint, laplace_mixture_cdf
from field_model import digest

SMALL=dict(trees=4,burn=4,retain=4,thin=1,max_depth=2,min_leaf=2,cut_count=3)
def data():
    r=np.random.default_rng(51);x=r.normal(size=(32,24))
    x[:,22]=400+15*x[:,0];x[:,23]=120+3*x[:,1]
    y=np.column_stack((x[:,22]+3*x[:,2],x[:,23]+2*x[:,0]-1.5*x[:,3]+r.normal(size=32)))
    return x,y
def cfg(name='Q_time_rank'):
    c=next(c for c in recommended_configs() if c['id']==name);c['sampler']=SMALL.copy();return c
def geometry():
    x=np.column_stack((np.arange(6.),[0.,0.,0.,1.,1.,1.],np.ones(6)))
    g=WeightedGeometry(x,2,1,3);g.variance=np.array([.01,.04,.15,.09,.3,.7]);return g

class Checks(unittest.TestCase):
    def test_01_weighted_topology_balance(self):
        g=geometry();g.field_probabilities=np.array([.12,.73,.15]);r=np.linspace(-.5,.7,6)
        pending=[None];seen={None}
        while pending:
            for u,q in g.proposals(pending.pop()):
                if u not in seen:seen.add(u);pending.append(u)
        log={t:g.log_prior(t)+g.log_likelihood(t,r,9.,.03) for t in seen}
        for t in seen:
            self.assertAlmostEqual(sum(q for _,q in g.proposals(t)),1.)
            for u,q in g.proposals(t):
                back=g.proposal_probability(u,t);ratio=log[u]-log[t]+np.log(back/q)
                self.assertAlmostEqual(log[t]+np.log(q)+min(0.,ratio),log[u]+np.log(back)+min(0.,-ratio),places=11)

    def test_02_actual_move_ratio(self):
        g=geometry();r=np.linspace(-.5,.7,6);rng=np.random.default_rng(33);t=None;n=0
        for _ in range(50):
            old=t;t,e=g.move(old,r,4.,.03,rng)
            if e['accepted']:
                ratio=g.log_prior(t)+g.log_likelihood(t,r,4.,.03)-g.log_prior(old)-g.log_likelihood(old,r,4.,.03)+np.log(g.proposal_probability(t,old)/g.proposal_probability(old,t))
                self.assertAlmostEqual(e['log_acceptance_ratio'],ratio,places=11);n+=1
        self.assertGreater(n,0)

    def test_03_joint_leaf_draw_covariance(self):
        g=geometry();r=np.linspace(-.5,.7,6);tree=(g.options(np.arange(6),0)[0],None,None)
        W,paths=g.design(tree);mu,L,_=weighted_joint(W,r,g.variance,.03)
        T=solve_triangular(L.T,np.eye(len(paths)),lower=False)
        np.testing.assert_allclose(T@T.T,np.linalg.inv(L@L.T),rtol=1e-13,atol=1e-14)
        a,p=g.leaf_draw(tree,r,5.,.03,np.random.default_rng(5))
        expected=mu+T@np.random.default_rng(5).normal(size=len(paths))
        np.testing.assert_array_equal(np.array([a[k] for k in paths]),expected)
        np.testing.assert_array_equal(p,W@expected)
        self.assertGreater(g.last_joint_diagnostics['joint_precision_offdiag_ratio'],0.)

    def test_04_constant_variance_gaussian_equivalence(self):
        from soft_model import joint_posterior
        g=geometry();r=np.linspace(-.5,.7,6);W,_=g.design(None)
        a=weighted_joint(W,r,np.full(6,.2),.03);b=joint_posterior(W,r,.2,.03)
        for u,v in zip(a,b):np.testing.assert_allclose(u,v,rtol=1e-13,atol=1e-13)

    def test_05_sampler_state_and_sum(self):
        x,y=data();c=QuantileChain(x[:,:22],y[:,1]-x[:,23],SMALL,52)
        self.assertGreater(sum(e['actual_grows'] for e in c.trajectory),0)
        self.assertGreater(sum(e['latent_L1_mean_change'] for e in c.trajectory),0)
        self.assertGreater(sum(e['sigma_absolute_change'] for e in c.trajectory),0)
        self.assertLess(max(e['partial_sum_max_error'] for e in c.trajectory),1e-10)
        self.assertTrue(all(np.isfinite(v).all() and (v>0).all() for v in c.latent_states))
        self.assertTrue(all(e['bandwidth_mean']==.1 and not e['field_learning_active'] for e in c.trajectory))

    def test_06_same_actual_bank_three_decoders(self):
        x,y=data();models=[]
        for name in ('Q_time_rank','Q_time_last','Q_time_median'):
            m=create(cfg(name));m.fit(x,y,fixed=1);models.append(m)
        self.assertEqual(len(set(m.chains[0].bank_sha256 for m in models)),1)
        self.assertEqual(len(set(m.chains[0].burn_state_sha256 for m in models)),1)
        self.assertFalse(np.array_equal(models[0].predict(x),models[1].predict(x)))

    def test_07_median_integrated_laplace_CDF(self):
        x,y=data();m=create(cfg('Q_time_median'));m.fit(x,y,fixed=1);c=m.chains[0]
        q=m.mapped(x)[:,:22];f=c.functions(q);p=c.decode(q,'predictive_median')
        np.testing.assert_allclose(laplace_mixture_cdf(p,f,np.array(c.sigmas)*c.width),.5,atol=1e-12)

    def test_08_fixed_never_inspects_selection(self):
        x,y=data();a=create(cfg());b=create(cfg());r=a.fit(x,y,fixed=1);s=b.fit(x,y,selection=object(),fixed=1)
        self.assertEqual(r,s);np.testing.assert_array_equal(a.predict(x),b.predict(x))

    def test_09_selection_labels_do_not_change_sampler(self):
        x,y=data();a=create(cfg());b=create(cfg());r=a.fit(x,y,selection=(x,y));s=b.fit(x,y,selection=(x,y*1.2))
        self.assertEqual(r['stage_events'],s['stage_events']);self.assertEqual(r['curves'][-1]['diagnostics'],s['curves'][-1]['diagnostics'])

    def test_10_query_features_not_in_sampler_or_map(self):
        x,y=data();q=x.copy();q[:,:22]*=100;a=create(cfg());b=create(cfg())
        r=a.fit(x,y,selection=(x,y));s=b.fit(x,y,selection=(q,y))
        self.assertEqual(a.rank_map.sha256,b.rank_map.sha256);self.assertEqual(r['stage_events'],s['stage_events'])

    def test_11_direct_NaN_parent_blind(self):
        x,y=data();q=x.copy();q[:,22:]=np.nan;a=create(cfg('Q_direct_rank'));b=create(cfg('Q_direct_rank'))
        r=a.fit(x,y,fixed=1);s=b.fit(q,y,fixed=1);self.assertEqual(r,s)
        np.testing.assert_array_equal(a.predict(x),b.predict(q))

    def test_12_save_load_and_old_Iron(self):
        x,y=data();m=create(cfg());m.fit(x,y,fixed=1);p=m.predict(x)
        np.testing.assert_array_equal(p[:,0],x[:,22]);np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(m)).predict(x))

    def test_13_hash_binds_latents_and_fit_state_removed(self):
        x,y=data();m=create(cfg());m.fit(x,y,fixed=1);c=m.chains[0]
        self.assertFalse(hasattr(c,'geometry'))
        self.assertEqual(c.bank_sha256,digest((c.cuts,c.scales,c.draws,c.sigmas,c.center,c.width,c.field_states,c.latent_states)))
        self.assertEqual(len(c.latent_states),SMALL['retain'])
        self.assertTrue(all(e['sigma_conditional_shape']==3+1.5*len(x) for e in c.trajectory))

    def test_14_prior_calibration_and_scale_units(self):
        x,y=data();c=QuantileChain(x[:,:22],y[:,1]-x[:,23],SMALL,52)
        target=(y[:,1]-x[:,23]-c.center)/c.width
        self.assertEqual(c.prior['initial_sigma'],max(float(np.mean(np.abs(target-np.median(target))))/2,1e-8))
        self.assertEqual(c.prior['sigma_IG_rate'],2*c.prior['initial_sigma'])
        self.assertAlmostEqual(c.trajectory[-1]['sigma_original_units']/c.trajectory[-1]['laplace_scale_original_units'],np.sqrt(2))

    def test_15_zero_and_invalid_steps(self):
        x,y=data();m=create(cfg());r=m.fit(x,y,fixed=0);self.assertEqual(r['stage_events'],[])
        np.testing.assert_array_equal(m.predict(x),x[:,22:])
        with self.assertRaises(ValueError):m.fit(x,y,fixed=2)

    def test_16_likelihood_changes_relative_to_equal_row_variances(self):
        g=geometry();r=np.linspace(-.5,.7,6);before=g.log_likelihood(None,r,2.,.03)
        g.variance[:]=g.variance.mean();after=g.log_likelihood(None,r,2.,.03)
        self.assertNotEqual(before,after)

if __name__=='__main__':unittest.main()
