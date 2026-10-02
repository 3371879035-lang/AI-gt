import unittest,pickle
import numpy as np
import torch
from model import Model,configs,conditional
from whole_model import state_hash
from robust_primitive import tests as primitive_tests

class Checks(unittest.TestCase):
    def fixture(self,origin='time',mode='robust_implicit',budget=2):
        rng=np.random.default_rng(38)
        x=rng.normal(size=(27,24));x[:,21]=rng.integers(0,3,27)
        x[:,22]=100+2*x[:,0];x[:,23]=120+3*x[:,1]
        y=x[:,22:24]+np.column_stack((.3*x[:,2],.5*x[:,3]))
        c=next(dict(c) for c in configs() if c['origin']==origin and c['mechanism']==mode)
        c.update(max_steps=budget,checkpoints=[0,budget])
        m=Model(c);m.bind_ids(np.arange(27),np.arange(100,105))
        return m,x,y
    def test_primitives(self):self.assertTrue(primitive_tests()['passed'])
    def test_stop_and_implicit_same_value_different_gradient(self):
        torch.manual_seed(2);p=torch.randn(19,4,dtype=torch.float64,requires_grad=True)
        y=torch.randn(19,2,dtype=torch.float64)
        w,a,d=conditional(p,y,'robust_implicit',.01,.01,True)
        v,b,e=conditional(p,y,'robust_stop_features',.01,.01,True)
        torch.testing.assert_close(w,v,rtol=0,atol=0)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertFalse(b.requires_grad)
        g=torch.autograd.grad((a-y).abs().mean(),p)[0]
        self.assertGreater(float(g.norm()),0)
    def test_allocation_and_FIT_exposure(self):
        logs=[]
        for mode in ('l2','robust_stop_features','robust_implicit','robust_implicit_pc'):
            m,x,y=self.fixture('time',mode,1);h=m.fit(x,y,fixed=1)
            logs.append(h['curves'][0]['initialization_sha256'])
            self.assertEqual(h['stage_events'][0]['rows'],27)
            self.assertLess(h['stage_events'][0]['head_stationarity'],1e-9)
            np.testing.assert_array_equal(m.predict(x[:5])[:,0],x[:5,22])
            if mode=='robust_stop_features':
                self.assertEqual(h['stage_events'][0]['attention_gradient_norm'],0.)
            else:self.assertGreater(h['stage_events'][0]['attention_gradient_norm'],0.)
        self.assertEqual(len(set(logs)),1)
    def test_direct_and_saved_query_groups(self):
        m,x,y=self.fixture('direct');x[:,22:]=np.nan
        h=m.fit(x,y,fixed=2);q=x[:5]
        p=m.predict(q);np.testing.assert_array_equal(p,pickle.loads(pickle.dumps(m)).predict(q))
        np.testing.assert_allclose(p,np.concatenate([m.predict(q[:2]),m.predict(q[2:])]),rtol=1e-7,atol=1e-5)
        self.assertNotEqual(h['curves'][0]['parameter_sha256'],h['curves'][-1]['parameter_sha256'])
    def test_fixed_never_reads_selection(self):
        class Explodes:
            def __getitem__(self,k):raise RuntimeError('Forbidden selection')
        m,x,y=self.fixture();m.fit(x,y,selection=Explodes(),fixed=0)
        np.testing.assert_array_equal(m.predict(x[:5]),x[:5,22:24])
    def test_ID_and_feature_label_isolation(self):
        m,x,y=self.fixture('dual',budget=1)
        with self.assertRaises(ValueError):m.bind_ids(np.arange(27),np.arange(3))
        m.bind_ids(np.arange(27),np.arange(100,105));m.fit(x,y,fixed=1)
        before=state_hash(m.net.state_dict());h=m.pre.digest();p=m.predict(x[:5])
        q=x[:5].copy();q[:,0]+=17;m.predict(q)
        self.assertEqual(before,state_hash(m.net.state_dict()));self.assertEqual(h,m.pre.digest())
        np.testing.assert_array_equal(p,m.predict(x[:5]))
    def test_cached_head_stationarity(self):
        m,x,y=self.fixture('dual');m.fit(x,y,fixed=2)
        with torch.no_grad():
            _,p,d=conditional(m.basis(m.memory_x),torch.tensor(m.memory_target),
                m.config['mechanism'],.01,.01,False)
        self.assertLess(d['stationarity'],1e-9)
        np.testing.assert_array_equal(m.predict(x),m.decode(x,p.numpy()))

if __name__=='__main__':unittest.main()
