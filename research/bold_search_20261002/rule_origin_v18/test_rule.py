import pickle
import unittest
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from rule_model import canonical,tree_paths,indicators,sparse_absolute_solve,create,recommended_configs,metric


class RuleChecks(unittest.TestCase):
    def data(self,n=80):
        rng=np.random.default_rng(19);x=rng.normal(size=(n,24));x[:,22:]=[100.,120.]
        y=np.column_stack((100+3*x[:,0],120+4*x[:,0]+5*(x[:,1]>0)*(x[:,2]>0)))
        return x,y

    def model(self,index=1):return create(recommended_configs()[index])

    def test_repeat_field_intersection(self):
        self.assertEqual(canonical([(1,0,9),(1,2,5),(0,-np.inf,1)]),((0,-np.inf,1.),(1,2.,5.)))

    def test_empty_interval(self):self.assertIsNone(canonical([(1,3,4),(1,1,3)]))

    def test_boundaries(self):
        r=((0,1.,2.),);v=indicators(np.array([[1.],[2.],[np.nextafter(np.float32(1),np.float32(2))],[3.]]),[r])[:,0]
        np.testing.assert_array_equal(v,[0,1,1,0])

    def test_multifield_AND(self):
        np.testing.assert_array_equal(indicators([[1,2],[1,4],[3,2]],[((0,0,2),(1,1,3))])[:,0],[1,0,0])

    def test_leaf_partition(self):
        x,y=self.data();t=DecisionTreeRegressor(max_depth=4,random_state=2).fit(x[:,:22],y[:,1])
        records=[r for r in tree_paths(t) if r[2]];R=indicators(x[:,:22],[r[1] for r in records])
        np.testing.assert_array_equal(R.sum(1),np.ones(len(x)))
        for i,(node,_,_) in enumerate(records):np.testing.assert_array_equal(R[:,i].astype(bool),t.apply(x[:,:22])==node)

    def test_internal_path(self):
        x,y=self.data();t=DecisionTreeRegressor(max_depth=3,random_state=2).fit(x[:,:22],y[:,1]);path=t.decision_path(x[:,:22]).toarray()
        for node,r,_ in tree_paths(t):np.testing.assert_array_equal(indicators(x[:,:22],[r])[:,0],path[:,node])

    def test_LP_intercept_median(self):
        b,d=sparse_absolute_solve(np.ones((5,1)),[2.,3.,8.,9.,50.],.1)
        self.assertAlmostEqual(b[0],8);self.assertLess(d['primal_dual_gap'],1e-7)

    def test_LP_exact_line(self):
        z=np.linspace(-1,1,41);D=np.column_stack((np.ones(41),z));b,d=sparse_absolute_solve(D,2+3*z,0)
        np.testing.assert_allclose(b,[2,3],atol=1e-8);self.assertLess(d['maximum_primal_violation'],1e-7)

    def test_LP_large_penalty_shrinks(self):
        z=np.linspace(-1,1,41);b,d=sparse_absolute_solve(np.column_stack((np.ones(41),z)),2+3*z,10)
        self.assertAlmostEqual(b[1],0);self.assertLess(d['stationarity'],1e-7)

    def test_LP_constant_duplicate(self):
        b,d=sparse_absolute_solve(np.ones((5,3)),[2.,3.,8.,9.,50.],.1)
        np.testing.assert_allclose(b[1:],0,atol=1e-8);self.assertAlmostEqual(b[0],8)

    def test_LP_primal_dual_random(self):
        rng=np.random.default_rng(8);D=np.column_stack((np.ones(50),rng.normal(size=(50,6))))
        b,d=sparse_absolute_solve(D,rng.normal(size=50),.01)
        self.assertLess(d['primal_dual_gap'],1e-6);self.assertLess(d['stationarity'],1e-6)

    def test_LP_invalid(self):
        with self.assertRaises(ValueError):sparse_absolute_solve([[np.nan]],[1])
        with self.assertRaises(ValueError):sparse_absolute_solve([[1]],[1],-1)

    def test_same_dictionary_generator_joint(self):
        x,y=self.data();a=self.model(0);b=self.model(1);ha=a.fit(x,y,fixed=1);hb=b.fit(x,y,fixed=1)
        self.assertEqual(a.heads[0]['rules'],b.heads[0]['rules'])
        self.assertEqual(ha['curves'][1]['diagnostics'][0]['dictionary_sha256'],hb['curves'][1]['diagnostics'][0]['dictionary_sha256'])
        self.assertLess(hb['curves'][1]['diagnostics'][0]['generator_reconstruction_max_error'],1e-10)

    def test_generator_reconstruction_out_of_fit(self):
        x,y=self.data();m=self.model(0);m.fit(x,y,fixed=1);q=x[:10].copy();q[:,:22]+=1.231
        h=m.heads[0];direct=np.mean([t.predict(q[:,:22]) for t in h['trees']],0)
        np.testing.assert_allclose(m._design(q,h)@h['coef'],direct,atol=1e-11)

    def test_joint_function_movement(self):
        x,y=self.data();m=self.model();h=m.fit(x,y,fixed=1);d=h['curves'][1]['diagnostics'][0]
        self.assertGreater(d['function_change_RMS'],1e-5);self.assertGreater(d['coefficient_change_RMS'],1e-5)

    def test_path_includes_internal(self):
        x,y=self.data();a=self.model(1);b=self.model(2);a.fit(x,y,fixed=1);b.fit(x,y,fixed=1)
        self.assertGreater(len(b.heads[0]['rules']),len(a.heads[0]['rules']))

    def test_interaction_fields(self):
        x,y=self.data();m=self.model(3);m.fit(x,y,fixed=1)
        self.assertTrue(m.heads[0]['rules']);self.assertTrue(all(len(r)>=2 for r in m.heads[0]['rules']))

    def test_direct_ignores_NaN_parent(self):
        x,y=self.data();a=self.model(5);a.fit(x,y,fixed=1);q=x.copy();q[:,22:]=np.nan;b=self.model(5);b.fit(q,y,fixed=1)
        np.testing.assert_array_equal(a.predict(q),b.predict(q));np.testing.assert_array_equal(a.predict(x),a.predict(q))

    def test_Time_Iron_exact(self):
        x,y=self.data();m=self.model();m.fit(x,y,fixed=1);np.testing.assert_array_equal(m.predict(x)[:,0],x[:,22])

    def test_zero_parent_exact(self):
        x,y=self.data();m=self.model();m.fit(x,y,fixed=0);np.testing.assert_array_equal(m.predict(x),x[:,22:])

    def test_fixed_ignores_malformed_selection(self):
        x,y=self.data();a=self.model();b=self.model();a.fit(x,y,fixed=1,selection=object());b.fit(x,y,fixed=1)
        np.testing.assert_array_equal(a.predict(x),b.predict(x))

    def test_selection_targets_never_change_fitted_solve(self):
        x,y=self.data();a=self.model();b=self.model();ha=a.fit(x,y,selection=(x,y));hb=b.fit(x,y,selection=(x,y*2))
        self.assertEqual(ha['stage_events'],hb['stage_events'])
        self.assertEqual(ha['curves'][1]['training'],hb['curves'][1]['training'])

    def test_query_values_no_FIT_dictionary_effect(self):
        x,y=self.data();q=x.copy();q[:,:22]+=1000;a=self.model();b=self.model()
        ha=a.fit(x,y,selection=(x,y));hb=b.fit(x,y,selection=(q,y))
        self.assertEqual(ha['stage_events'],hb['stage_events']);np.testing.assert_array_equal(a.center,b.center)

    def test_save_load(self):
        x,y=self.data();m=self.model();m.fit(x,y,fixed=1);np.testing.assert_array_equal(m.predict(x),pickle.loads(pickle.dumps(m)).predict(x))

    def test_linear_risk(self):
        x,y=self.data();m=self.model(4);h=m.fit(x,y,fixed=1);self.assertEqual(h['curves'][1]['diagnostics'][0]['rule_count'],0)
        self.assertLess(h['curves'][1]['diagnostics'][0]['solver']['primal_dual_gap'],1e-6)

    def test_invalid_labels_and_step(self):
        x,y=self.data();y[0,1]=np.nan
        with self.assertRaises(ValueError):self.model().fit(x,y,fixed=1)
        x,y=self.data()
        with self.assertRaises(ValueError):self.model().fit(x,y,fixed=2)


if __name__=='__main__':unittest.main()
