import pickle
import unittest
import numpy as np
import torch
from sequential_model import sparsemax,SequentialNet,create,recommended_configs,state_hash,DTYPE


def data():
    r=np.random.default_rng(76); x=r.normal(size=(48,24)); x[:,22:]=[300,120]
    y=x[:,22:].copy(); y[:,1]+=3*x[:,0]*x[:,1]+x[:,2]; y[:,0]+=2*x[:,4]
    return x,y


def config(origin='time',mode='reuse'):
    c=next(c for c in recommended_configs() if c['id']==f'S_{origin}_{mode}')
    c.update(max_steps=4,checkpoints=[0,2,4]); return c


class Tests(unittest.TestCase):
    def test_sparsemax_KKT_simplex_translation(self):
        z=torch.tensor([[.9,.1,-.3,2.],[.1,.2,.3,.4]],dtype=DTYPE); p=sparsemax(z)
        self.assertTrue(torch.allclose(p.sum(-1),torch.ones(2,dtype=DTYPE),atol=1e-14))
        self.assertTrue((p>=0).all()); self.assertTrue(torch.allclose(p,sparsemax(z+13),atol=1e-14))
        for zi,pi in zip(z,p):
            tau=(zi-pi)[pi>0]; self.assertTrue(torch.allclose(tau,tau[0].expand_as(tau),atol=1e-14))
            self.assertTrue((zi[pi==0]<=tau[0]).all())

    def test_sparsemax_gradcheck(self):
        z=torch.tensor([[.31,.12,-.35,.58],[.2,.1,.3,.05]],dtype=DTYPE,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(sparsemax,(z,),eps=1e-6,atol=1e-5))

    def test_reuse_recursion(self):
        torch.manual_seed(92); n=SequentialNet(1,'reuse'); x=torch.randn(9,22,dtype=DTYPE)
        _,m,p,a=n(x); self.assertEqual(a.shape,(3,9,16))
        self.assertTrue(torch.equal(p[0],torch.ones_like(x)))
        self.assertTrue(torch.equal(p[1],1.5-m[0])); self.assertTrue(torch.equal(p[2],p[1]*(1.5-m[1])))
        n.mode='sparse'; self.assertTrue(torch.equal(n(x)[2],torch.ones((3,9,22),dtype=DTYPE)))

    def test_mask_state_dependency_gradient(self):
        torch.manual_seed(92); n=SequentialNet(1,'reuse'); x=torch.randn(9,22,dtype=DTYPE,requires_grad=True)
        _,m,_,_=n(x); (m[1]*torch.arange(22,dtype=DTYPE)).sum().backward()
        self.assertGreater(float(n.initial_private.first.linear.weight.grad.norm()),0)
        self.assertGreater(float(n.private[0].first.linear.weight.grad.norm()),0)

    def test_paired_initialization(self):
        x,y=data(); models=[]
        for mode in ('uniform','sparse','reuse'):
            m=create(config(mode=mode)); m.fit(x,y,fixed=0); models.append(m)
        self.assertEqual(len({m.initial_state_sha256 for m in models}),1)
        self.assertEqual(len({m.preprocessing_sha256 for m in models}),1)
        self.assertTrue(all(np.array_equal(m.predict(x),x[:,22:]) for m in models))

    def test_fixed_ignores_selection(self):
        x,y=data(); a=create(config()); b=create(config())
        ra=a.fit(x,y,fixed=4); rb=b.fit(x,y,selection=object(),fixed=4)
        self.assertEqual(ra,rb); self.assertTrue(np.array_equal(a.predict(x),b.predict(x)))

    def test_selection_cannot_change_training(self):
        x,y=data(); a=create(config()); b=create(config())
        ra=a.fit(x,y,selection=(x,y)); rb=b.fit(x,y,selection=(x,y*1.3))
        self.assertEqual(ra['stage_events'],rb['stage_events'])
        for ca,cb in zip(ra['curves'],rb['curves']):
            self.assertEqual({k:v for k,v in ca.items() if k!='selection'},{k:v for k,v in cb.items() if k!='selection'})

    def test_query_grouping_and_frozen_scaler(self):
        x,y=data(); m=create(config()); m.fit(x,y,fixed=4); center=m.center.copy(); scale=m.scale.copy()
        np.testing.assert_allclose(m.predict(x),np.concatenate([m.predict(x[:7]),m.predict(x[7:])]),rtol=0,atol=1e-12)
        huge=np.full_like(x,100); huge[:,22:]=[300,120]
        np.testing.assert_allclose(m.predict(x),m.predict(np.concatenate([x,huge]))[:len(x)],rtol=0,atol=1e-12)
        self.assertTrue(np.array_equal(m.center,center) and np.array_equal(m.scale,scale))

    def test_direct_NaN_parent_blind(self):
        x,y=data(); q=x.copy(); q[:,22:]=np.nan
        a=create(config('direct')); b=create(config('direct'))
        self.assertEqual(a.fit(x,y,fixed=4),b.fit(q,y,selection=object(),fixed=4))
        self.assertTrue(np.array_equal(a.predict(x),b.predict(q)))

    def test_save_load_oldIron(self):
        x,y=data(); m=create(config()); m.fit(x,y,fixed=4); p=m.predict(x)
        self.assertTrue(np.array_equal(p,pickle.loads(pickle.dumps(m)).predict(x)))
        self.assertTrue(np.array_equal(p[:,0],x[:,22]))

    def test_real_gradient_function_motion(self):
        x,y=data(); m=create(config()); r=m.fit(x,y,fixed=4)
        self.assertGreater(sum(e['mask_gradient_norm'] for e in r['stage_events']),0)
        self.assertGreater(sum(e['shared_gradient_norm'] for e in r['stage_events']),0)
        self.assertGreater(r['curves'][-1]['mask_motion_RMS'],0)
        self.assertGreater(np.max(abs(m.predict(x)[:,1]-x[:,23])),0)

    def test_uniform_control_and_completed_selection(self):
        x,y=data(); m=create(config(mode='uniform')); r=m.fit(x,y,selection=(x,y))
        self.assertIn(r['steps'],[0,2,4]); self.assertEqual(len(r['stage_events']),4)
        self.assertEqual(sum(e['mask_gradient_norm'] for e in r['stage_events']),0)
        self.assertEqual(r['curves'][-1]['mask_motion_RMS'],0)

if __name__=='__main__': unittest.main()
