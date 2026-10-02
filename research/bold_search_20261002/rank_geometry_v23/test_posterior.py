import copy
import pickle
import unittest
import numpy as np
from scipy.special import ndtr
from scipy.stats import multivariate_normal
from posterior_model import Geometry,Chain,PosteriorTrees,leaf_log_marginal,leaf_conditional,mixture_median,tree_predict,traverse,replace,recommended_configs,digest

SMALL=dict(trees=4,burn=4,retain=4,thin=1,max_depth=2,min_leaf=2,cut_count=3)


def data():
    rng=np.random.default_rng(51);x=rng.normal(size=(32,24));x[:,22]=400+15*x[:,0];x[:,23]=120+3*x[:,1]
    y=np.column_stack((x[:,22]+3*x[:,2],x[:,23]+2*x[:,0]-1.5*x[:,3]+rng.normal(size=32)))
    return x,y


def config(which='B_time_mean'):
    c=next(c for c in recommended_configs() if c['id']==which);c['sampler']=SMALL.copy();return c


class Checks(unittest.TestCase):
    def test_01_integrated_leaf_dense_gaussian(self):
        r=np.array([.1,-.2,.4]);s=.3;t=.05
        self.assertAlmostEqual(leaf_log_marginal(r,s,t),multivariate_normal.logpdf(r,cov=s*np.eye(3)+t*np.ones((3,3))),places=12)
    def test_02_leaf_conditional_closed_form(self):
        mean,var=leaf_conditional(np.array([2.,4.]),3.,2.)
        self.assertAlmostEqual(var,1/(2/3+1/2));self.assertAlmostEqual(mean,var*6/3)
    def test_03_empty_leaf_prior(self):
        self.assertEqual(leaf_log_marginal(np.array([]),1.,2.),0.)
        self.assertEqual(leaf_conditional(np.array([]),1.,2.),(0.,2.))
    def test_04_bad_variance(self):
        with self.assertRaises(ValueError):leaf_log_marginal(np.ones(3),0.,1.)
    def test_05_boundary_proposals_sum_one(self):
        g=Geometry(np.arange(8.)[:,None],max_depth=1,min_leaf=2,cut_count=3)
        for tree in [None,*[t for t,p in g.proposals(None)]]:
            self.assertAlmostEqual(sum(p for _,p in g.proposals(tree)),1.)
    def test_06_reverse_proposal_exists(self):
        g=Geometry(np.arange(8.)[:,None],max_depth=2,min_leaf=2,cut_count=3)
        for t,p in g.proposals(None):self.assertGreater(g.proposal_probability(t,None),0.)
    def test_07_enumerated_detailed_balance(self):
        g=Geometry(np.arange(6.)[:,None],max_depth=2,min_leaf=2,cut_count=2)
        states={None};todo=[None]
        while todo:
            t=todo.pop()
            for candidate,_ in g.proposals(t):
                if candidate not in states:states.add(candidate);todo.append(candidate)
        r=np.array([-.5,-.2,.1,.3,.4,.7]);log={t:g.log_prior(t)+g.log_likelihood(t,r,.2,.03) for t in states}
        for t in states:
            for u,q in g.proposals(t):
                back=g.proposal_probability(u,t)
                a=min(1.,np.exp(log[u]-log[t])*back/q)
                b=min(1.,np.exp(log[t]-log[u])*q/back)
                self.assertAlmostEqual(np.exp(log[t])*q*a,np.exp(log[u])*back*b,places=12)
    def test_08_truncated_prior_normalized(self):
        g=Geometry(np.arange(6.)[:,None],max_depth=2,min_leaf=2,cut_count=2);states={None};todo=[None]
        while todo:
            t=todo.pop()
            for u,_ in g.proposals(t):
                if u not in states:states.add(u);todo.append(u)
        self.assertAlmostEqual(sum(np.exp(g.log_prior(t)) for t in states),1.,places=12)
    def test_09_move_ratio_matches_enumeration(self):
        g=Geometry(np.arange(8.)[:,None],max_depth=2,min_leaf=2,cut_count=3);r=np.arange(8.)/8
        class RNG:
            def __init__(self):self.count=0
            def random(self):self.count+=1;return .01 if self.count==1 else 1e-99
            def integers(self,n):return 0
        t,e=g.move(None,r,.2,.03,RNG());q=g.proposal_probability(None,t);back=g.proposal_probability(t,None)
        ratio=g.log_prior(t)+g.log_likelihood(t,r,.2,.03)-g.log_prior(None)-g.log_likelihood(None,r,.2,.03)+np.log(back/q)
        self.assertEqual(e['kind'],'grow');self.assertAlmostEqual(e['log_acceptance_ratio'],ratio,places=12)
    def test_10_no_split_stay(self):
        g=Geometry(np.ones((8,2)),min_leaf=2)
        t,e=g.move(None,np.arange(8.),.2,.03,np.random.default_rng(1));self.assertIsNone(t);self.assertEqual(e['kind'],'stay')
    def test_11_tree_route_and_replace(self):
        tree=(0,None,None);x=np.arange(6.)[:,None]
        self.assertTrue(np.array_equal(tree_predict(x,tree,{(0,):1.,(1,):2.},[(0,2.5)]),[1,1,1,2,2,2]))
        self.assertEqual(replace(tree,(1,),(1,None,None)),(0,None,(1,None,None)))
    def test_12_mixture_identical_normal(self):
        f=np.array([[1.,2.],[1.,2.]])
        np.testing.assert_allclose(mixture_median(f,np.array([.1,4.])),[1.,2.],atol=1e-12)
    def test_13_mixture_not_latent_sample_median(self):
        f=np.array([[0.],[0.],[10.]]);s=np.array([1.,1.,1.]);m=mixture_median(f,s)
        self.assertGreater(float(m[0]),.5);self.assertLess(float(m[0]),1.)
        self.assertAlmostEqual(float(ndtr((m-f)/s[:,None]).mean()),.5,places=12)
    def test_14_mixture_translation(self):
        f=np.array([[0.,1.],[2.,3.]]);s=np.array([1.,2.])
        np.testing.assert_allclose(mixture_median(f+7,s),mixture_median(f,s)+7,atol=1e-12)
    def test_15_partial_sum_and_completed_bank(self):
        x,y=data();c=Chain(x[:,:22],y[:,1],SMALL,9)
        self.assertEqual(len(c.draws),4);self.assertEqual(len(c.trajectory),8)
        self.assertLess(max(t['partial_sum_max_error'] for t in c.trajectory),1e-10)
    def test_16_actual_topology_and_leaf_motion(self):
        x,y=data();c=Chain(x[:,:22],y[:,1],dict(SMALL,burn=8,retain=8),9)
        self.assertGreater(sum(t['actual_grows'] for t in c.trajectory),0)
        self.assertGreater(max(t['FIT_function_change_RMS'] for t in c.trajectory),0)
    def test_17_same_burn_fixed_topology(self):
        x,y=data();a=Chain(x[:,:22],y[:,1],SMALL,9);b=Chain(x[:,:22],y[:,1],SMALL,9,True)
        self.assertEqual(a.burn_state_sha256,b.burn_state_sha256)
        self.assertEqual(a.trajectory[:4],b.trajectory[:4])
        self.assertTrue(all(t['proposed_moves']==0 and t['topology_frozen'] for t in b.trajectory[4:]))
    def test_18_same_chain_mean_last_median(self):
        x,y=data();models=[]
        for name in ('B_time_mean','B_time_last','B_time_predictive_median'):
            m=PosteriorTrees(config(name));m.fit(x,y,fixed=1);models.append(m)
        self.assertEqual(len({m.chains[0].bank_sha256 for m in models}),1)
    def test_19_saved_bank_exact(self):
        x,y=data();m=PosteriorTrees(config());m.fit(x,y,fixed=1)
        np.testing.assert_array_equal(m.predict(x),pickle.loads(pickle.dumps(m)).predict(x))
    def test_20_fixed_ignores_broken_selection(self):
        x,y=data();a=PosteriorTrees(config());b=PosteriorTrees(config())
        a.fit(x,y,fixed=1);b.fit(x,y,selection=('invalid',object()),fixed=1)
        np.testing.assert_array_equal(a.predict(x),b.predict(x))
    def test_21_selection_labels_do_not_change_chain(self):
        x,y=data();a=PosteriorTrees(config());b=PosteriorTrees(config())
        ra=a.fit(x,y,selection=(x,y));rb=b.fit(x,y,selection=(x,y*1.1))
        self.assertEqual(ra['stage_events'],rb['stage_events']);self.assertEqual(ra['curves'][-1]['diagnostics'],rb['curves'][-1]['diagnostics'])
    def test_22_query_features_do_not_change_training(self):
        x,y=data();a=PosteriorTrees(config());b=PosteriorTrees(config());q=x.copy();q[:,:22]*=100
        ra=a.fit(x,y,selection=(x,y));rb=b.fit(x,y,selection=(q,y))
        self.assertEqual(ra['stage_events'],rb['stage_events'])
    def test_23_direct_nan_parent_blind(self):
        x,y=data();q=x.copy();q[:,22:]=np.nan;a=PosteriorTrees(config('B_direct_mean'));b=PosteriorTrees(config('B_direct_mean'))
        ra=a.fit(x,y,fixed=1);rb=b.fit(q,y,fixed=1)
        np.testing.assert_array_equal(a.predict(x),b.predict(q));self.assertEqual(ra['stage_events'],rb['stage_events'])
    def test_24_time_old_Iron_exact(self):
        x,y=data();m=PosteriorTrees(config());m.fit(x,y,fixed=1)
        np.testing.assert_array_equal(m.predict(x)[:,0],x[:,22])
    def test_25_zero_parent_and_no_sampling(self):
        x,y=data();m=PosteriorTrees(config());r=m.fit(x,y,fixed=0)
        np.testing.assert_array_equal(m.predict(x),x[:,22:]);self.assertEqual(r['stage_events'],[])
    def test_26_bad_label(self):
        x,y=data();y[0,0]=np.nan
        with self.assertRaises(ValueError):PosteriorTrees(config()).fit(x,y,fixed=1)
    def test_27_bad_step(self):
        x,y=data()
        with self.assertRaises(ValueError):PosteriorTrees(config()).fit(x,y,fixed=2)
    def test_28_FIT_cut_candidates_only(self):
        g=Geometry(np.arange(8.)[:,None],max_depth=2,min_leaf=2,cut_count=3)
        self.assertTrue(all(f==0 and 0<cut<7 for f,cut in g.cuts))
    def test_29_bank_hash_valid(self):
        x,y=data();c=Chain(x[:,:22],y[:,1],SMALL,9)
        self.assertEqual(c.bank_sha256,digest((c.cuts,c.draws,c.sigmas,c.center,c.width)))
    def test_30_fixed_topology_bank_consistent(self):
        x,y=data();c=Chain(x[:,:22],y[:,1],SMALL,9,True)
        self.assertEqual(len({digest(trees) for trees,values in c.draws}),1)


if __name__=='__main__':unittest.main()
