import copy
import pickle
import unittest
import numpy as np
from rank_model import RankMap,create,recommended_configs
from field_model import FieldGeometry,SharedChain,digest
from soft_model import path_design

SMALL=dict(trees=4,burn=4,retain=4,thin=1,max_depth=2,min_leaf=2,cut_count=3)
def data():
    r=np.random.default_rng(51);x=r.normal(size=(32,24));x[:,:22]=np.exp(x[:,:22])
    x[:,22]=400+15*x[:,0];x[:,23]=120+3*x[:,1]
    y=np.column_stack((x[:,22]+3*x[:,2],x[:,23]+2*x[:,0]-1.5*x[:,3]+r.normal(size=32)))
    return x,y
def cfg(name='R_time_shared'):
    c=next(c for c in recommended_configs() if c['id']==name);c['sampler']=SMALL.copy();return c

class Checks(unittest.TestCase):
    def test_ties_average_rank_endpoints(self):
        x=np.array([[0.],[0.],[1.],[10.],[10.],[10.]])
        m=RankMap(x);np.testing.assert_array_equal(m.columns[0][1],[0.,3/7,1.])
        np.testing.assert_array_equal(m.transform(x).ravel(),[0.,0.,3/7,1.,1.,1.])
    def test_constants_clamped(self):
        m=RankMap(np.ones((8,2)));np.testing.assert_array_equal(m.transform(np.array([[-100.,200.]])),[[.5,.5]])
    def test_strict_monotonicity(self):
        x=np.array([0.,.01,.02,.3,100.])[:,None];m=RankMap(x)
        self.assertTrue((np.diff(m.transform(x).ravel())>0).all())
    def test_query_tails(self):
        m=RankMap(np.array([[1.],[2.],[4.]]));np.testing.assert_array_equal(m.transform(np.array([[-1.],[8.]])),[[0.],[1.]])
    def test_piecewise_midpoint(self):
        x=np.array([0.,.01,.03,1.,100.])[:,None];m=RankMap(x)
        u,v=m.columns[0]
        np.testing.assert_allclose(m.transform(((u[:-1]+u[1:])/2)[:,None]).ravel(),(v[:-1]+v[1:])/2,atol=1e-15)
    def test_actual_hard_cut_cells_exact(self):
        x,y=data();x[:,3]=4.;m=RankMap(x[:,:22]);z=m.transform(x[:,:22])
        a=FieldGeometry(x[:,:22],2,2,3);b=FieldGeometry(z,2,2,3)
        self.assertEqual([f for f,_ in a.cuts],[f for f,_ in b.cuts]);np.testing.assert_array_equal(a.masks,b.masks)
        for (_,c),(_,d) in zip(a.cuts,b.cuts):self.assertTrue(np.isfinite(c) and np.isfinite(d))
    def test_soft_probability_changes(self):
        x=np.array([0.,.01,.02,.03,1.,100.])[:,None];m=RankMap(x);z=m.transform(x)
        a=FieldGeometry(x,2,1,5);b=FieldGeometry(z,2,1,5);t=(2,None,None)
        w,_=path_design(x,t,a.cuts,a.scales,.1);v,_=path_design(z,t,b.cuts,b.scales,.1)
        self.assertGreater(np.max(np.abs(w-v)),.1);np.testing.assert_allclose(v.sum(1),1.)
    def test_affine_equispaced_geometry(self):
        x=np.arange(8.)[:,None];z=RankMap(x).transform(x)
        a=FieldGeometry(x,2,1,4);b=FieldGeometry(z,2,1,4);t=(1,None,None)
        w,_=path_design(x,t,a.cuts,a.scales,.1);v,_=path_design(z,t,b.cuts,b.scales,.1)
        np.testing.assert_allclose(w,v,atol=1e-15)
    def test_map_invalid(self):
        for x in ([1.,2.],[[np.nan],[1.]],[[1.]]):
            with self.assertRaises(ValueError):RankMap(x)
    def test_query_does_not_mutate_FIT_map(self):
        x,y=data();m=RankMap(x[:,:22]);before=pickle.dumps(m);m.transform(x[:,:22]*100)
        self.assertEqual(before,pickle.dumps(m));self.assertEqual(m.sha256,digest(m.columns))
    def test_same_rank_uniform_shared_burn(self):
        x,y=data();a=create(cfg('R_time_uniform'));b=create(cfg());ra=a.fit(x,y,fixed=1);rb=b.fit(x,y,fixed=1)
        self.assertEqual(a.chains[0].burn_state_sha256,b.chains[0].burn_state_sha256)
        self.assertEqual(ra['stage_events'][:4],rb['stage_events'][:4])
    def test_same_rank_bank_mean_last(self):
        x,y=data();a=create(cfg());b=create(cfg('R_time_last'));a.fit(x,y,fixed=1);b.fit(x,y,fixed=1)
        self.assertEqual(a.chains[0].bank_sha256,b.chains[0].bank_sha256)
    def test_save_load_raw_query_map(self):
        x,y=data();a=create(cfg());a.fit(x,y,fixed=1);q=x.copy();q[:,:22]*=3
        np.testing.assert_array_equal(a.predict(q),pickle.loads(pickle.dumps(a)).predict(q))
    def test_old_Iron_exact(self):
        x,y=data();a=create(cfg());a.fit(x,y,fixed=1);np.testing.assert_array_equal(a.predict(x)[:,0],x[:,22])
    def test_frozen_selection_uninspected(self):
        x,y=data();a=create(cfg());b=create(cfg());r=a.fit(x,y,fixed=1);s=b.fit(x,y,selection=object(),fixed=1)
        self.assertEqual(r,s);np.testing.assert_array_equal(a.predict(x),b.predict(x))
    def test_selection_labels_sampler_isolation(self):
        x,y=data();a=create(cfg());b=create(cfg());r=a.fit(x,y,selection=(x,y));s=b.fit(x,y,selection=(x,y*1.02))
        self.assertEqual(a.rank_map.sha256,b.rank_map.sha256);self.assertEqual(r['stage_events'],s['stage_events'])
        self.assertEqual(r['curves'][-1]['diagnostics'],s['curves'][-1]['diagnostics'])
    def test_selection_feature_sampler_isolation(self):
        x,y=data();q=x.copy();q[:,:22]*=100;a=create(cfg());b=create(cfg())
        r=a.fit(x,y,selection=(x,y));s=b.fit(x,y,selection=(q,y));self.assertEqual(r['stage_events'],s['stage_events'])
        self.assertEqual(a.rank_map.sha256,b.rank_map.sha256)
    def test_raw_direct_parent_blind(self):
        x,y=data();q=x.copy();q[:,22:]=np.nan;a=create(cfg('R_direct_shared'));b=create(cfg('R_direct_shared'))
        r=a.fit(x,y,fixed=1);s=b.fit(q,y,fixed=1);self.assertEqual(r,s);np.testing.assert_array_equal(a.predict(x),b.predict(q))
    def test_zero_and_invalid_steps(self):
        x,y=data();a=create(cfg());a.fit(x,y,fixed=0);np.testing.assert_array_equal(a.predict(x),x[:,22:])
        with self.assertRaises(ValueError):a.fit(x,y,fixed=2)
    def test_rank_field_sampler_motion(self):
        x,y=data();a=create(cfg());r=a.fit(x,y,fixed=1)
        self.assertGreater(sum(e['field_accepted'] for e in r['stage_events']),0)
        self.assertGreater(sum(e['FIT_function_change_RMS'] for e in r['stage_events']),0)
        self.assertLess(max(e['partial_sum_max_error'] for e in r['stage_events']),1e-10)

if __name__=='__main__':unittest.main()
