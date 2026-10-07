import pickle
import unittest
import numpy as np
from disjoint_model import roles,digest,generate_dictionary,local_responses,response_coefficients,create,recommended_configs
from rule_ops import indicators,sparse_absolute_solve


class DisjointChecks(unittest.TestCase):
    def data(self,n=80):
        rng=np.random.default_rng(91);x=rng.normal(size=(n,24));x[:,22:]=[100,120]
        y=np.column_stack((100+5*x[:,0],120+4*x[:,0]+6*(x[:,1]>0)*(x[:,2]>0)))
        return x,y

    def model(self,index=1):return create(recommended_configs()[index])

    def test_roles_disjoint(self):
        for A,E in roles(80,42):self.assertEqual(len(np.intersect1d(A,E)),0)

    def test_swapped_full_generator_coverage(self):
        p=roles(81,42);np.testing.assert_array_equal(p[0][0],p[1][1]);np.testing.assert_array_equal(p[0][1],p[1][0])
        np.testing.assert_array_equal(np.sort(np.r_[p[0][0],p[0][1]]),np.arange(81))

    def test_equal_head_budgets_odd(self):
        x,y=self.data(81);a=self.model(0);b=self.model(1);a.fit(x,y,fixed=1);b.fit(x,y,fixed=1)
        for ha,hb in zip(a.heads,b.heads):self.assertEqual(len(ha[0]['estimation_indices']),40);self.assertEqual(len(hb[0]['estimation_indices']),40)

    def test_estimation_labels_never_change_generator(self):
        x,y=self.data();A,E=roles(80,7)[0];q=y[:,1].copy();q[E]+=np.linspace(-12,13,len(E))
        _,r,_,_=generate_dictionary(x[:,:22].astype(np.float32),y[:,1],A,7,'path')
        _,s,_,_=generate_dictionary(x[:,:22].astype(np.float32),q,A,7,'path');self.assertEqual(r,s)

    def test_generator_labels_can_change_dictionary(self):
        x,y=self.data();A,E=roles(80,7)[0];q=y[:,1].copy();q[A]=np.random.default_rng(20).normal(size=len(A))
        _,r,_,_=generate_dictionary(x[:,:22].astype(np.float32),y[:,1],A,7,'path')
        _,s,_,_=generate_dictionary(x[:,:22].astype(np.float32),q,A,7,'path');self.assertNotEqual(r,s)

    def test_model_estimator_labels_leave_first_generator_exact(self):
        x,y=self.data();A,E=roles(80,20261002)[0];z=y.copy();z[E,1]+=7
        a=self.model();b=self.model();a.fit(x,y,fixed=1);b.fit(x,z,fixed=1)
        self.assertEqual(a.heads[0][0]['rules'],b.heads[0][0]['rules'])
        self.assertFalse(np.array_equal(a.heads[0][0]['coef'],b.heads[0][0]['coef']))

    def test_parent_not_generator_target(self):
        x,y=self.data();q=x.copy();q[:,22:]*=1.05;a=self.model();b=self.model();a.fit(x,y,fixed=1);b.fit(q,y,fixed=1)
        for ha,hb in zip(a.heads,b.heads):self.assertEqual(ha[0]['rules'],hb[0]['rules'])

    def test_self_disjoint_same_dictionary(self):
        x,y=self.data();a=self.model(0);b=self.model(1);ha=a.fit(x,y,fixed=1);hb=b.fit(x,y,fixed=1)
        for aH,bH in zip(a.heads,b.heads):self.assertEqual(aH[0]['rules'],bH[0]['rules'])
        for aD,bD in zip(ha['curves'][1]['diagnostics'],hb['curves'][1]['diagnostics']):
            self.assertEqual(aD['dictionary_sha256'],bD['dictionary_sha256']);self.assertEqual(aD['estimation_rows'],bD['estimation_rows'])

    def test_global_local_same_roles_dictionary(self):
        x,y=self.data();a=self.model(1);b=self.model(2);a.fit(x,y,fixed=1);b.fit(x,y,fixed=1)
        for ha,hb in zip(a.heads,b.heads):
            self.assertEqual(ha[0]['rules'],hb[0]['rules']);np.testing.assert_array_equal(ha[0]['estimation_indices'],hb[0]['estimation_indices'])
            np.testing.assert_array_equal(ha[0]['local_coef'],hb[0]['coef'])

    def test_disjoint_physical_positions(self):
        x,y=self.data();m=self.model();m.fit(x,y,fixed=1)
        for heads in m.heads:self.assertEqual(len(np.intersect1d(heads[0]['generation_indices'],heads[0]['estimation_indices'])),0)

    def test_self_positions_reused_intentionally(self):
        x,y=self.data();m=self.model(0);h=m.fit(x,y,fixed=1)
        self.assertTrue(all(d['role_overlap']==40 for d in h['curves'][1]['diagnostics']))

    def test_local_reconstruction(self):
        x,y=self.data();m=self.model(2);h=m.fit(x,y,fixed=1)
        self.assertTrue(all(d['local_reconstruction_error']<1e-10 for d in h['curves'][1]['diagnostics']))

    def test_backoff_uses_features_only(self):
        x,y=self.data();A,E=roles(80,4)[0];t,_,_,_=generate_dictionary(x[:,:22].astype(np.float32),y[:,1],A,4,'leaf')
        a,_=local_responses(x[:,:22],t,E,y[E,1]);b,_=local_responses(x[:,:22],t,E,y[E,1]+np.arange(len(E)))
        for aa,bb in zip(a,b):np.testing.assert_array_equal(aa['effective_leaf'],bb['effective_leaf'])

    def test_joint_LP_certificate(self):
        x,y=self.data();m=self.model();h=m.fit(x,y,fixed=1)
        for d in h['curves'][1]['diagnostics']:self.assertLess(d['solver']['primal_dual_gap'],1e-6);self.assertLess(d['solver']['stationarity'],1e-6)

    def test_actual_coefficient_function_movement(self):
        x,y=self.data();h=self.model().fit(x,y,fixed=1)
        self.assertTrue(any(d['function_change_RMS']>1e-5 for d in h['curves'][1]['diagnostics']))

    def test_path_internal_rules(self):
        x,y=self.data();a=self.model(1);b=self.model(3);a.fit(x,y,fixed=1);b.fit(x,y,fixed=1)
        self.assertGreater(len(b.heads[0][0]['rules']),len(a.heads[0][0]['rules']))

    def test_interactions_multifield_only(self):
        x,y=self.data();m=self.model(4);m.fit(x,y,fixed=1)
        self.assertTrue(all(len(rule)>=2 for heads in m.heads for h in heads for rule in h['rules']))

    def test_direct_ignores_NaN_parent(self):
        x,y=self.data();q=x.copy();q[:,22:]=np.nan;a=self.model(5);b=self.model(5);a.fit(x,y,fixed=1);b.fit(q,y,fixed=1)
        np.testing.assert_array_equal(a.predict(q),b.predict(q));np.testing.assert_array_equal(a.predict(q),a.predict(x))

    def test_Time_Iron_exact(self):
        x,y=self.data();m=self.model();m.fit(x,y,fixed=1);np.testing.assert_array_equal(m.predict(x)[:,0],x[:,22])

    def test_zero_parent(self):
        x,y=self.data();m=self.model();m.fit(x,y,fixed=0);np.testing.assert_array_equal(m.predict(x),x[:,22:])

    def test_fixed_ignores_malformed_selection(self):
        x,y=self.data();a=self.model();b=self.model();a.fit(x,y,fixed=1,selection=object());b.fit(x,y,fixed=1)
        np.testing.assert_array_equal(a.predict(x),b.predict(x))

    def test_selection_labels_no_optimizer_effect(self):
        x,y=self.data();a=self.model();b=self.model();ha=a.fit(x,y,selection=(x,y));hb=b.fit(x,y,selection=(x,y*1.5))
        self.assertEqual(ha['stage_events'],hb['stage_events'])

    def test_query_features_no_generator_or_head_effect(self):
        x,y=self.data();q=x.copy();q[:,:22]+=500;a=self.model();b=self.model();ha=a.fit(x,y,selection=(x,y));hb=b.fit(x,y,selection=(q,y))
        self.assertEqual(ha['stage_events'],hb['stage_events'])

    def test_save_load(self):
        x,y=self.data();m=self.model();m.fit(x,y,fixed=1);np.testing.assert_array_equal(m.predict(x),pickle.loads(pickle.dumps(m)).predict(x))

    def test_LP_original_unit_objective(self):
        z=np.linspace(-1,1,31);D=np.column_stack((np.ones(len(z)),z));target=2+3*z;b,d=sparse_absolute_solve(D,target,.001)
        self.assertAlmostEqual(float(np.abs(D@b-target).mean()+.001*np.abs(b[1:]).sum()),d['primal_objective'])

    def test_invalid_label_and_step(self):
        x,y=self.data();y[0,1]=-1
        with self.assertRaises(ValueError):self.model().fit(x,y,fixed=1)
        x,y=self.data()
        with self.assertRaises(ValueError):self.model().fit(x,y,fixed=2)


if __name__=='__main__':unittest.main()
