import pickle
import unittest
import numpy as np
from llf_model import create, local_solve, recommended_configs


class LocalForestChecks(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(71);self.x=r.normal(size=(48,24));self.x[:,22:]=[500,120]
        self.y=self.x[:,22:]+np.column_stack((3*self.x[:,0],self.x[:,1]))
        self.query=self.x[:7].copy();self.query[:,0]+=.17
        self.cfg=recommended_configs()

    def fitted(self,index=2,fixed=4,selection=None):
        m=create(self.cfg[index]);m.fit(self.x,self.y,fixed=fixed,seed=11,selection=selection);return m

    def test_ridge_matches_manual_centered_equation(self):
        z=self.x[:,:3];v=self.y[:,1];a=np.arange(1,49,dtype=float);q=self.query[0,:3]
        answer,info=local_solve(z,v,a,q,ridge=.1)
        d=np.column_stack((np.ones(len(z)),z-q));a/=a.sum();p=np.diag([0,.1,.1,.1])
        c=np.linalg.solve(d.T@(a[:,None]*d)+p,d.T@(a*v))
        self.assertAlmostEqual(answer,c[0],12);self.assertLess(info['stationarity'],1e-10)

    def test_affine_fixture_and_unpenalized_intercept(self):
        z=self.x[:,:3];q=self.query[0,:3];v=2+z@np.array([.3,-.5,.7])
        answer,_=local_solve(z,v,np.ones(len(z)),q,ridge=1e-8)
        self.assertAlmostEqual(answer,2+q@np.array([.3,-.5,.7]),7)
        constant,_=local_solve(z,np.ones(len(z))*3,np.ones(len(z)),q,ridge=.1)
        self.assertAlmostEqual(constant,3,12)

    def test_constant_mean_manual(self):
        a=np.arange(1,49,dtype=float);ans,_=local_solve(self.x,self.y[:,1],a,self.query[0],linear=False)
        self.assertAlmostEqual(ans,np.average(self.y[:,1],weights=a),12)

    def test_smooth_IRLS_manual_without_renormalization(self):
        z=self.x[:,:3];q=self.query[0,:3];v=self.y[:,1].copy();v[0]+=20
        a=np.ones(len(z))/len(z);d=np.column_stack((np.ones(len(z)),z-q));p=np.diag([0,.1,.1,.1])
        solve=lambda w:np.linalg.solve(d.T@(w[:,None]*d)+p,d.T@(w*v))
        c=solve(a)
        for _ in range(4):c=solve(a/np.sqrt((v-d@c)**2+.01**2))
        ans,info=local_solve(z,v,a,q,loss='smooth_l1')
        self.assertAlmostEqual(ans,c[0],12);self.assertTrue(info['objective_nonincrease'])

    def test_honest_partition_support_mass(self):
        m=self.fitted();z=m._standard(self.query);a=m.kernel(z,1,4)
        self.assertTrue(np.all(a>=0));np.testing.assert_allclose(a.sum(1),1,atol=1e-13)
        for entry in m.forests[1]:
            self.assertFalse(np.intersect1d(entry.partition_indices,entry.estimation_indices).size)
            for support in entry.samples_by_node.values():
                self.assertTrue(set(support)<=set(entry.estimation_indices))
                self.assertFalse(set(support)&set(entry.partition_indices))

    def test_constant_linear_same_support_and_kernel(self):
        a,b=self.fitted(1),self.fitted(2)
        for x,y in zip(a.forests[1],b.forests[1]):
            np.testing.assert_array_equal(x.partition_indices,y.partition_indices)
            np.testing.assert_array_equal(x.tree.tree_.threshold,y.tree.tree_.threshold)
            np.testing.assert_array_equal(x.effective_leaf,y.effective_leaf)
        np.testing.assert_array_equal(a.kernel(a._standard(self.query),1,4),b.kernel(b._standard(self.query),1,4))

    def test_direct_ignores_NaN_and_changed_tail(self):
        a=create(self.cfg[0]);b=create(self.cfg[0]);x=self.x.copy();x[:,22:]=np.nan
        ha=a.fit(x,self.y,fixed=4,seed=11);hb=b.fit(self.x[:,:22],self.y,fixed=4,seed=11)
        q=self.query.copy();q[:,22:]=np.nan
        np.testing.assert_array_equal(a.predict(q),b.predict(q[:,:22]));self.assertEqual(ha,hb)

    def test_residual_zero_exact_T2_and_time_only_Iron(self):
        np.testing.assert_array_equal(self.fitted(fixed=0).predict(self.query),self.query[:,22:])
        np.testing.assert_array_equal(self.fitted().predict(self.query)[:,0],self.query[:,22])

    def test_fixed_does_not_touch_hostile_selection(self):
        class Poison:
            def __iter__(self):raise AssertionError('Read query labels in fixed refit')
        a=self.fitted(selection=Poison());b=self.fitted()
        np.testing.assert_array_equal(a.predict(self.query),b.predict(self.query))

    def test_selection_changes_neither_full_FIT_representation_nor_tree(self):
        a=create(self.cfg[2]);b=create(self.cfg[2])
        a.fit(self.x,self.y,selection=(self.query,self.y[:7]),seed=11)
        b.fit(self.x,self.y,selection=(self.query,self.y[:7]*1.2),seed=11)
        np.testing.assert_array_equal(a.fit_z,b.fit_z);np.testing.assert_array_equal(a.response[1],b.response[1])
        # Different selected counts can truncate; compare all retained common trees.
        for x,y in zip(a.forests[1],b.forests[1]):np.testing.assert_array_equal(x.tree.tree_.threshold,y.tree.tree_.threshold)

    def test_save_load_reorder_singleton(self):
        m=self.fitted(4);p=m.predict(self.query);loaded=pickle.loads(pickle.dumps(m,protocol=5))
        np.testing.assert_array_equal(p,loaded.predict(self.query))
        np.testing.assert_array_equal(p[::-1],m.predict(self.query[::-1]))
        np.testing.assert_array_equal(p[:1],m.predict(self.query[:1]))

    def test_query_does_not_reestimate_FIT_statistics(self):
        m=self.fitted();center=m.center.copy();scale=m.scale.copy();m.predict(self.query*1.1)
        np.testing.assert_array_equal(m.center,center);np.testing.assert_array_equal(m.scale,scale)

    def test_finite_positive_diagnostics_and_no_false_solver_claim(self):
        m=create(self.cfg[4]);h=m.fit(self.x,self.y,fixed=4,seed=11);p=m.predict(self.query)
        self.assertTrue(np.isfinite(p).all() and np.all(p>0))
        self.assertEqual(h['parameters']['finite_IRLS_passes'],4)
        self.assertTrue(h['curves'][-1]['fit_diagnostics']['local_fits'][0]['all_objective_nonincrease'])

    def test_exact_five_structural_recipes(self):
        self.assertEqual(len(self.cfg),5)
        self.assertEqual({c['loss'] for c in self.cfg},{'l2','smooth_l1'})
        self.assertEqual({c['origin'] for c in self.cfg},{'direct','residual'})


if __name__=='__main__':unittest.main()
