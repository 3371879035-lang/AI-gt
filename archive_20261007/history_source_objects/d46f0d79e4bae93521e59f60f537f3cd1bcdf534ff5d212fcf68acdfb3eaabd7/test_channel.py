import pickle
import unittest
import numpy as np
import torch
from torch import nn
from channel_model import PopulationNorm,ChannelNet,create,recommended_configs,parameter_hash,DTYPE
import sequential_model as base


def data():
    r=np.random.default_rng(76);x=r.normal(size=(48,24));x[:,22:]=[300,120]
    y=x[:,22:].copy();y[:,1]+=3*x[:,0]*x[:,1]+x[:,2];y[:,0]+=2*x[:,4]
    return x,y


def config(origin='time',mode='sparse',scheme='processing'):
    c=next(c for c in recommended_configs() if c['id']==f'N_{origin}_{mode}_{scheme}')
    c.update(max_steps=4,checkpoints=[0,2,4]);return c


class Tests(unittest.TestCase):
    def test_population_formula(self):
        old=nn.LayerNorm(4).double();n=PopulationNorm(old,2);x=torch.arange(20,dtype=DTYPE).reshape(5,4)
        actual=n(x,0);expected=(x-x.mean(0))/torch.sqrt(x.var(0,unbiased=False)+1e-5)
        self.assertTrue(torch.equal(actual,expected));self.assertTrue(torch.equal(n.means[0],x.mean(0)))
        self.assertTrue(torch.equal(n.variances[0],x.var(0,unbiased=False)))

    def test_population_gradcheck(self):
        n=PopulationNorm(nn.LayerNorm(3).double());torch.manual_seed(2)
        x=torch.randn(8,3,dtype=DTYPE,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(n,(x,),eps=1e-6,atol=1e-5))

    def test_stream_stats_no_last_call_contamination(self):
        n=PopulationNorm(nn.LayerNorm(3).double(),2);torch.manual_seed(2);a=torch.randn(9,3,dtype=DTYPE);b=a*7+100
        p=n(a,0);n(b,1);n.eval()
        self.assertTrue(torch.equal(p,n(a,0)))
        self.assertFalse(torch.equal(n.means[0],n.means[1]))

    def test_common_linear_affine_initialization(self):
        for origin in (1,2):
            torch.manual_seed(19);old=base.SequentialNet(origin,'sparse');h=parameter_hash(old)
            for scheme in ('processing','all'):
                torch.manual_seed(19);new=ChannelNet(origin,'sparse',scheme)
                self.assertEqual(h,parameter_hash(new));self.assertEqual(sum(p.numel() for p in old.parameters()),sum(p.numel() for p in new.parameters()))

    def test_shared_linear_private_statistics(self):
        torch.manual_seed(5);n=ChannelNet(1,'uniform','processing');x=torch.randn(9,22,dtype=DTYPE);n.recalibrate(x)
        self.assertEqual(n.shared_first.norm.means.shape,(4,64))
        self.assertGreater(float((n.shared_first.norm.means[0]-n.shared_first.norm.means[1]).norm()),0)
        self.assertEqual(sum(k=='shared_first.linear.weight' for k,_ in n.named_parameters()),1)

    def test_recalibration_keeps_parameters(self):
        torch.manual_seed(5);n=ChannelNet(1,'sparse','all');x=torch.randn(9,22,dtype=DTYPE)
        h=parameter_hash(n);n.recalibrate(x);self.assertEqual(h,parameter_hash(n));self.assertFalse(n.training)
        self.assertTrue(all(not m.training for m in n.modules()))

    def test_train_eval_FIT_consistency(self):
        torch.manual_seed(5);n=ChannelNet(1,'sparse','all');x=torch.randn(9,22,dtype=DTYPE)
        with torch.no_grad():n.head.weight.fill_(.03);p=n(x)[0];n.eval();q=n(x)[0]
        np.testing.assert_allclose(p.numpy(),q.numpy(),rtol=0,atol=1e-13)

    def test_query_partition_frozen_buffers(self):
        x,y=data();a=create(config(scheme='all'));a.fit(x,y,fixed=4)
        buffers=base.state_hash(dict(a.net.named_buffers()));p=a.predict(x)
        np.testing.assert_allclose(p,np.concatenate([a.predict(x[:7]),a.predict(x[7:])]),rtol=0,atol=1e-12)
        huge=x.copy();huge[:,:22]*=1e4
        np.testing.assert_allclose(p,a.predict(np.concatenate([x,huge]))[:len(x)],rtol=0,atol=1e-12)
        self.assertEqual(buffers,base.state_hash(dict(a.net.named_buffers())))

    def test_frozen_ignores_selection(self):
        x,y=data();a=create(config());b=create(config())
        self.assertEqual(a.fit(x,y,fixed=4),b.fit(x,y,selection=object(),fixed=4))
        self.assertTrue(np.array_equal(a.predict(x),b.predict(x)))

    def test_selection_labels_not_training(self):
        x,y=data();a=create(config());b=create(config());ra=a.fit(x,y,selection=(x,y));rb=b.fit(x,y,selection=(x,y*1.3))
        self.assertEqual(ra['stage_events'],rb['stage_events'])
        for ca,cb in zip(ra['curves'],rb['curves']):
            self.assertEqual({k:v for k,v in ca.items() if k!='selection'},{k:v for k,v in cb.items() if k!='selection'})

    def test_query_features_not_training(self):
        x,y=data();a=create(config());b=create(config());q=x.copy();q[:,:22]*=10
        ra=a.fit(x,y,selection=(x,y));rb=b.fit(x,y,selection=(q,y))
        self.assertEqual(ra['stage_events'],rb['stage_events'])
        for ca,cb in zip(ra['curves'],rb['curves']):
            self.assertEqual({k:v for k,v in ca.items() if k!='selection'},{k:v for k,v in cb.items() if k!='selection'})

    def test_save_load_old_Iron(self):
        x,y=data();a=create(config());a.fit(x,y,fixed=4)
        self.assertTrue(np.array_equal(a.predict(x),pickle.loads(pickle.dumps(a)).predict(x)))
        self.assertTrue(np.array_equal(a.predict(x)[:,0],x[:,22]))

    def test_direct_NaN_parent_blind(self):
        x,y=data();q=x.copy();q[:,22:]=np.nan;a=create(config('direct'));b=create(config('direct'))
        self.assertEqual(a.fit(x,y,fixed=4),b.fit(q,y,selection=object(),fixed=4))
        self.assertTrue(np.array_equal(a.predict(x),b.predict(q)))

    def test_actual_mask_and_function_motion(self):
        x,y=data();a=create(config(scheme='all'));r=a.fit(x,y,fixed=4)
        self.assertGreater(sum(e['mask_gradient_norm'] for e in r['stage_events']),0)
        self.assertGreater(r['curves'][-1]['parameters_RMS_motion'],0)
        self.assertGreater(r['curves'][-1]['mask_motion_RMS'],0)

    def test_completed_checkpoints_only(self):
        x,y=data();a=create(config());r=a.fit(x,y,selection=(x,y))
        self.assertIn(r['steps'],(0,2,4));self.assertEqual(len(r['stage_events']),4)

    def test_constant_population(self):
        n=PopulationNorm(nn.LayerNorm(3).double());x=torch.ones(8,3,dtype=DTYPE);p=n(x);n.eval()
        self.assertTrue(torch.equal(p,torch.zeros_like(x)));self.assertTrue(torch.equal(p,n(x)))

if __name__=='__main__':unittest.main()
