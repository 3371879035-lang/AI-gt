import copy
import pickle
import unittest
import numpy as np
from scipy.stats import dirichlet
from field_model import (FieldGeometry, SharedChain, probability_state, field_mh_log_ratio,
                   support_log_normalizers, create, recommended_configs, digest)
from soft_model import SoftGeometry, joint_posterior

SMALL = dict(trees=4,burn=4,retain=4,thin=1,max_depth=2,min_leaf=2,cut_count=3)

def data():
    r = np.random.default_rng(51); x = r.normal(size=(32,24))
    x[:,22] = 400+15*x[:,0]; x[:,23] = 120+3*x[:,1]
    y = np.column_stack((x[:,22]+3*x[:,2], x[:,23]+2*x[:,0]-1.5*x[:,3]+r.normal(size=32)))
    return x,y

def cfg(name='F_time_shared'):
    c = next(c for c in recommended_configs() if c['id']==name); c['sampler']=SMALL.copy(); return c

def geometry():
    x=np.column_stack((np.arange(6.),[0.,0.,0.,1.,1.,1.],np.ones(6)))
    return FieldGeometry(x, max_depth=2,min_leaf=1,cut_count=3)

class Checks(unittest.TestCase):
    def test_01_unequal_cut_multiplicity(self):
        g=geometry(); opts=g.options(np.arange(6),0); q=g.cut_probabilities(opts)
        features=np.array([g.cuts[k][0] for k in opts])
        self.assertNotEqual(sum(features==0),sum(features==1))
        self.assertAlmostEqual(q[features==0].sum(),.5); self.assertAlmostEqual(q[features==1].sum(),.5)
        self.assertAlmostEqual(q.sum(),1.); self.assertFalse(any(features==2))

    def test_02_condition_supported_fields(self):
        g=geometry(); g.field_probabilities=np.array([.1,.2,.7])
        opts=g.options(np.arange(6),0); q=g.cut_probabilities(opts)
        features=np.array([g.cuts[k][0] for k in opts])
        self.assertAlmostEqual(q[features==0].sum(),1/3); self.assertAlmostEqual(q[features==1].sum(),2/3)
        self.assertAlmostEqual(q.sum(),1.)

    def test_03_field_state_invalid(self):
        for s in ([0.,1.],[.2,.2],[np.nan,.5],[-1.,2.]):
            with self.assertRaises(ValueError): probability_state(s,2)

    def test_04_topology_proposal_mass_and_boundary(self):
        g=geometry(); pending=[None]; seen={None}
        while pending:
            t=pending.pop(); ps=g.proposals(t)
            self.assertAlmostEqual(sum(q for _,q in ps),1.)
            for u,q in ps:
                self.assertGreater(q,0.); self.assertGreater(g.proposal_probability(u,t),0.)
                if u not in seen: seen.add(u); pending.append(u)
        self.assertGreater(len(seen),10)

    def test_05_topology_detailed_balance(self):
        g=geometry(); g.field_probabilities=np.array([.12,.73,.15]); r=np.linspace(-.5,.7,6)
        pending=[None]; seen={None}
        while pending:
            t=pending.pop()
            for u,q in g.proposals(t):
                if u not in seen:seen.add(u);pending.append(u)
        log={t:g.log_prior(t)+g.log_likelihood(t,r,.2,.03) for t in seen}
        for t in seen:
            for u,q in g.proposals(t):
                back=g.proposal_probability(u,t); ratio=log[u]-log[t]+np.log(back/q)
                a=np.exp(log[t])*q*np.exp(min(0.,ratio)); b=np.exp(log[u])*back*np.exp(min(0.,-ratio))
                self.assertAlmostEqual(a,b,places=12)

    def test_06_runtime_move_ratio_matches_enumeration(self):
        g=geometry(); g.field_probabilities=np.array([.12,.73,.15]); r=np.linspace(-.5,.7,6)
        rng=np.random.default_rng(33); t=None
        for _ in range(50):
            old=t; t,e=g.move(old,r,.2,.03,rng)
            if e['accepted']:
                q=g.proposal_probability(old,t); back=g.proposal_probability(t,old)
                ratio=g.log_prior(t)+g.log_likelihood(t,r,.2,.03)-g.log_prior(old)-g.log_likelihood(old,r,.2,.03)+np.log(back/q)
                self.assertAlmostEqual(ratio,e['log_acceptance_ratio'],places=11)

    def test_07_tree_prior_normalized(self):
        g=geometry(); pending=[None]; seen={None}
        while pending:
            t=pending.pop()
            for u,_ in g.proposals(t):
                if u not in seen:seen.add(u);pending.append(u)
        self.assertAlmostEqual(sum(np.exp(g.log_prior(t)) for t in seen),1.,places=12)

    def test_08_simplex_MH_direct_density_balance(self):
        g=geometry(); a=g.options(np.arange(6),0); tree=(a[0],None,None)
        counts,supports=g.field_statistics([tree,tree])
        s=np.array([.12,.73,.15]); u=np.array([.4,.5,.1]); alpha=np.full(3,.25)
        def target(v):
            g.field_probabilities=v
            return dirichlet.logpdf(v,alpha)+sum(g.log_prior(t) for t in [tree,tree])
        log_old=target(s); log_new=target(u)
        qold=dirichlet.logpdf(s,alpha+counts); qnew=dirichlet.logpdf(u,alpha+counts)
        ratio=field_mh_log_ratio(s,u,supports)
        self.assertAlmostEqual(ratio,log_new-log_old+qold-qnew,places=12)
        self.assertAlmostEqual(log_old+qnew+min(0.,ratio),log_new+qold+min(0.,-ratio),places=12)

    def test_09_all_fields_supported_is_count_conditional(self):
        s=np.array([.1,.3,.6]); u=np.array([.6,.2,.2])
        self.assertAlmostEqual(field_mh_log_ratio(s,u,[(0,1,2)]*9),0.,places=12)
        self.assertEqual(field_mh_log_ratio(s,u,[]),0.)

    def test_10_missing_normalizer_would_be_wrong(self):
        s=np.array([.1,.3,.6]); u=np.array([.6,.2,.2])
        self.assertAlmostEqual(field_mh_log_ratio(s,u,[(0,1)]),np.log(.4/.8))
        self.assertNotEqual(field_mh_log_ratio(s,u,[(0,1)]),0.)

    def test_11_current_tree_counts_not_bank_repetition(self):
        g=geometry(); a=g.options(np.arange(6),0); t=(a[0],None,None)
        c,f=g.field_statistics([t,None]); self.assertEqual(c.sum(),1); self.assertEqual(len(f),1)
        c2,_=g.field_statistics([t,t]); self.assertEqual(c2.sum(),2)

    def test_12_same_actual_uniform_burn(self):
        x,y=data(); a=SharedChain(x[:,:22],y[:,1]-x[:,23],SMALL,52,False)
        b=SharedChain(x[:,:22],y[:,1]-x[:,23],SMALL,52,True)
        self.assertEqual(a.burn_state_sha256,b.burn_state_sha256); self.assertEqual(a.trajectory[:4],b.trajectory[:4])
        self.assertEqual(sum(e['field_proposed'] for e in a.trajectory),0)
        self.assertTrue(all(e['bandwidth_mean']==.1 for e in b.trajectory))

    def test_13_actual_state_and_topology_motion(self):
        x,y=data(); c=SharedChain(x[:,:22],y[:,1]-x[:,23],SMALL,52,True)
        self.assertGreater(sum(e['field_accepted'] for e in c.trajectory),0)
        self.assertGreater(sum(e['field_probability_L1_change'] for e in c.trajectory),0)
        self.assertGreater(sum(e['actual_grows'] for e in c.trajectory),0)
        self.assertLess(max(e['partial_sum_max_error'] for e in c.trajectory),1e-10)
        self.assertLess(c.trajectory[-1]['field_probability_entropy'],1.)

    def test_14_same_learned_bank_mean_last(self):
        x,y=data(); a=create(cfg()); b=create(cfg('F_time_last'))
        a.fit(x,y,fixed=1);b.fit(x,y,fixed=1);self.assertEqual(a.chains[0].bank_sha256,b.chains[0].bank_sha256)

    def test_15_save_load_old_Iron(self):
        x,y=data();a=create(cfg());a.fit(x,y,fixed=1);p=a.predict(x)
        np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(a)).predict(x));np.testing.assert_array_equal(p[:,0],x[:,22])

    def test_16_fixed_ignores_selection(self):
        x,y=data();a=create(cfg());b=create(cfg());r=a.fit(x,y,fixed=1);s=b.fit(x,y,selection=('invalid',object()),fixed=1)
        self.assertEqual(r['stage_events'],s['stage_events']);np.testing.assert_array_equal(a.predict(x),b.predict(x))

    def test_17_selection_not_in_sampler(self):
        x,y=data();a=create(cfg());b=create(cfg());r=a.fit(x,y,selection=(x,y));s=b.fit(x,y,selection=(x,y*1.02))
        self.assertEqual(r['stage_events'],s['stage_events']);self.assertEqual(r['curves'][-1]['diagnostics'],s['curves'][-1]['diagnostics'])

    def test_18_query_features_not_in_sampler(self):
        x,y=data();q=x.copy();q[:,:22]*=100;a=create(cfg());b=create(cfg())
        r=a.fit(x,y,selection=(x,y));s=b.fit(x,y,selection=(q,y));self.assertEqual(r['stage_events'],s['stage_events'])

    def test_19_raw_direct_parent_blind(self):
        x,y=data();q=x.copy();q[:,22:]=np.nan;a=create(cfg('F_direct_shared'));b=create(cfg('F_direct_shared'))
        r=a.fit(x,y,fixed=1);s=b.fit(q,y,fixed=1);self.assertEqual(r['stage_events'],s['stage_events']);np.testing.assert_array_equal(a.predict(x),b.predict(q))

    def test_20_zero_and_invalid_complete_steps(self):
        x,y=data();a=create(cfg());r=a.fit(x,y,fixed=0);np.testing.assert_array_equal(a.predict(x),x[:,22:]);self.assertEqual(r['stage_events'],[])
        with self.assertRaises(ValueError):a.fit(x,y,fixed=2)

    def test_21_actual_joint_soft_likelihood_unchanged(self):
        x,y=data();a=FieldGeometry(x[:,:22],2,2,3);b=SoftGeometry(x[:,:22],2,2,3)
        opts=a.options(np.arange(len(x)),0);t=(opts[0],None,None);res=y[:,1]-x[:,23]
        self.assertEqual(a.log_likelihood(t,res,.2,.03),b.log_likelihood(t,res,.2,.03))
        va,pa=a.leaf_draw(t,res,.2,.03,np.random.default_rng(2));vb,pb=b.leaf_draw(t,res,.2,.03,np.random.default_rng(2))
        self.assertEqual(va,vb);np.testing.assert_array_equal(pa,pb)

    def test_22_bank_hash_and_FIT_geometry_removed(self):
        x,y=data();a=create(cfg());a.fit(x,y,fixed=1);c=a.chains[0]
        self.assertFalse(hasattr(c,'geometry'));self.assertEqual(len(c.field_states),4)
        self.assertEqual(c.bank_sha256,digest((c.cuts,c.scales,c.draws,c.sigmas,c.center,c.width,c.field_states)))
        self.assertTrue(all(np.isfinite(s).all() and (s>0).all() and abs(s.sum()-1)<1e-12 for s in c.field_states))

    def test_23_FIT_scale_and_constant_field_support(self):
        x,y=data();x[:,3]=4.;g=FieldGeometry(x[:,:22],2,2,3)
        np.testing.assert_array_equal(g.scales,np.maximum(np.ptp(x[:,:22],axis=0),1e-12));self.assertFalse(any(f==3 for f,_ in g.cuts))

    def test_24_condition_depends_on_current_field_counts(self):
        g=geometry();r=np.random.default_rng(5);opts=g.options(np.arange(6),0);g.field_move([(opts[0],None,None)],r)
        probability_state(g.field_probabilities,3);self.assertGreater(g.field_probabilities[0],0.)
        c,_=g.field_statistics([None]);self.assertEqual(c.sum(),0)

if __name__=='__main__':unittest.main()
