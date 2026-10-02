import math
import pickle
import unittest
import numpy as np
import torch
from embedding_model import Preprocessor,FieldEmbedding,Net,Model,recommended_configs,state_hash,DTYPE


def fixture(n=30):
    rng=np.random.default_rng(418)
    x=rng.normal(size=(n,24));x[:,21]=np.arange(n)%3
    x[:,22]=400+5*x[:,0];x[:,23]=120+2*x[:,1]
    y=np.column_stack([x[:,22]+2*np.sin(x[:,2]),x[:,23]+np.cos(x[:,3])])
    return x,y


def config(origin='time',rep='learned_periodic',backbone='mlp',budget=4):
    return dict(id='tiny',method='numerical_embedding',origin=origin,representation=rep,backbone=backbone,
                max_steps=budget,checkpoints=[0,2,budget],lr=.002,weight_decay=.0001,auxiliary_weight=.01)


class EmbeddingChecks(unittest.TestCase):
    def test_periodic_exact_values(self):
        e=FieldEmbedding(1,'fixed_periodic',fields=1,frequencies=1,width=1)
        with torch.no_grad():
            e.frequency.fill_(1);e.weight.fill_(1);e.bias.fill_(2)
        z=torch.tensor([[0.],[.25],[.5]],dtype=DTYPE)
        torch.testing.assert_close(e.continuous(z)[:,0,0],torch.tensor([3.,3.,1.],dtype=DTYPE),rtol=0,atol=1e-14)

    def test_frequency_and_input_derivative(self):
        e=FieldEmbedding(1,'learned_periodic',fields=1,frequencies=1,width=1)
        with torch.no_grad():e.frequency.fill_(.7);e.weight.fill_(1);e.bias.fill_(3)
        z=torch.tensor([[.13]],dtype=DTYPE,requires_grad=True)
        value=e.continuous(z).sum();gz,gc=torch.autograd.grad(value,(z,e.frequency))
        phase=2*math.pi*.7*.13
        self.assertAlmostEqual(gz.item(),2*math.pi*.7*(math.cos(phase)-math.sin(phase)),places=12)
        self.assertAlmostEqual(gc.item(),2*math.pi*.13*(math.cos(phase)-math.sin(phase)),places=12)

    def test_field_separation(self):
        torch.manual_seed(3);e=FieldEmbedding(3,'learned_periodic')
        z=torch.randn(4,21,dtype=DTYPE);other=z.clone();other[:,7]+=1
        a=e.continuous(z);b=e.continuous(other)
        ids=[i for i in range(21) if i!=7]
        self.assertTrue(torch.equal(a[:,ids],b[:,ids]));self.assertFalse(torch.equal(a[:,7],b[:,7]))
        self.assertFalse(torch.equal(e.weight[0],e.weight[1]))

    def test_common_periodic_initial_function(self):
        z=torch.randn(8,21,dtype=DTYPE);c=torch.zeros(8,dtype=torch.long)
        torch.manual_seed(11);a=Net(3,2,'fixed_periodic','mlp')
        torch.manual_seed(11);b=Net(3,2,'learned_periodic','mlp')
        self.assertEqual(state_hash(a.state_dict()),state_hash(b.state_dict()))
        self.assertTrue(torch.equal(a.embedding(z,c),b.embedding(z,c)))
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))

    def test_fixed_frequency_freeze_and_learned_motion(self):
        x,y=fixture();a=Model(config(rep='fixed_periodic'));b=Model(config())
        ra=a.fit(x,y,fixed=4);rb=b.fit(x,y,fixed=4)
        self.assertEqual(ra['curves'][-1]['frequency_RMS_motion'],0.)
        self.assertGreater(rb['curves'][-1]['frequency_RMS_motion'],0.)
        self.assertTrue(all(e['frequency_gradient_norm']==0 for e in ra['stage_events']))
        self.assertGreater(sum(e['frequency_gradient_norm'] for e in rb['stage_events']),0.)

    def test_category_unknown_and_constants(self):
        x,y=fixture();x[:,3]=7;p=Preprocessor().fit(x);before=p.digest()
        q=x[:2].copy();q[0,21]=800;q[:,3]=7
        z,c=p.transform(q);self.assertEqual(c[0].item(),len(p.categories));self.assertTrue(torch.equal(z[:,3],torch.zeros(2,dtype=DTYPE)))
        self.assertEqual(before,p.digest())
        q[:,3]=8;self.assertTrue(torch.isfinite(p.transform(q)[0]).all())

    def test_normalization_only_FIT(self):
        x,y=fixture();p=Preprocessor().fit(x);q=x.copy();q[:,:21]+=1e3
        h=p.digest();p.transform(q);self.assertEqual(h,p.digest())
        np.testing.assert_array_equal(p.center,x[:,:21].mean(0))

    def test_PC_energy_descent_and_state_movement(self):
        torch.manual_seed(3);a=Net(3,1,'learned_periodic','attention_pc');a.train()
        h=torch.randn(8,32,dtype=DTYPE,requires_grad=True);z=torch.randn(8,21,dtype=DTYPE)
        moved,e0,e1=a.correct(h,z)
        self.assertTrue(torch.all(e1<=e0+1e-12));self.assertGreater(float((moved-h).detach().norm()),0.)
        moved.square().sum().backward();self.assertIsNotNone(a.decoder.weight.grad)

    def test_attention_PC_auxiliary_exposure_and_initial_state(self):
        torch.manual_seed(8);a=Net(3,1,'learned_periodic','attention')
        torch.manual_seed(8);b=Net(3,1,'learned_periodic','attention_pc')
        self.assertEqual(state_hash(a.state_dict()),state_hash(b.state_dict()))
        x=torch.randn(5,21,dtype=DTYPE);c=torch.zeros(5,dtype=torch.long)
        _,aa,da=a(x,c);_,ab,db=b(x,c)
        self.assertTrue(torch.equal(aa,ab));self.assertEqual(da['state_update_RMS'],0.);self.assertGreater(db['state_update_RMS'],0.)

    def test_query_group_invariance(self):
        x,y=fixture();m=Model(config(backbone='attention_pc'));m.fit(x,y,fixed=4)
        state=state_hash(m.net.state_dict());p=m.predict(x[:6]);q=np.vstack([m.predict(x[i:i+1]) for i in range(6)])
        np.testing.assert_allclose(p,q,rtol=0,atol=1e-10);self.assertEqual(state,state_hash(m.net.state_dict()))

    def test_fixed_does_not_touch_selection(self):
        class Poison:
            def __getitem__(self,key):raise AssertionError('Selection touched')
        x,y=fixture();a=Model(config());b=Model(config())
        ra=a.fit(x,y,fixed=4,selection=Poison());rb=b.fit(x,y,fixed=4)
        self.assertEqual(ra,rb);np.testing.assert_array_equal(a.predict(x),b.predict(x))

    def test_query_labels_do_not_change_optimizer_trajectory(self):
        x,y=fixture();a=Model(config(backbone='attention_pc'));b=Model(config(backbone='attention_pc'))
        ra=a.fit(x,y,selection=(x[:5],y[:5]));rb=b.fit(x,y,selection=(x[:5],y[:5]*3))
        self.assertEqual(ra['stage_events'],rb['stage_events'])
        for ca,cb in zip(ra['curves'],rb['curves']):
            self.assertEqual({k:v for k,v in ca.items() if k!='selection'},{k:v for k,v in cb.items() if k!='selection'})

    def test_independent_direct_parent_NaNs_ignored(self):
        x,y=fixture();a=Model(config(origin='direct'));a.fit(x,y,fixed=4)
        q=x.copy();q[:,22:]=np.nan
        np.testing.assert_array_equal(a.predict(q),a.predict(x))

    def test_residual_zero_and_oldIron_exact(self):
        x,y=fixture();a=Model(config(backbone='attention_pc'));a.fit(x,y,fixed=0)
        np.testing.assert_array_equal(a.predict(x),x[:,22:24]);a.fit(x,y,fixed=4)
        np.testing.assert_array_equal(a.predict(x)[:,0],x[:,22])

    def test_serialization_PC_inference_exact(self):
        x,y=fixture();a=Model(config(backbone='attention_pc'));a.fit(x,y,fixed=4)
        np.testing.assert_array_equal(a.predict(x),pickle.loads(pickle.dumps(a,protocol=5)).predict(x))

    def test_finite_grammar_has_mechanisms_not_parameter_sweep(self):
        cs=recommended_configs();self.assertEqual(len(cs),10)
        self.assertEqual({c['max_steps'] for c in cs},{120});self.assertEqual({c['lr'] for c in cs},{.002})
        self.assertEqual({c['backbone'] for c in cs},{'mlp','attention','attention_pc'})
        self.assertTrue(all(c['representation']=='learned_periodic' for c in cs if c['backbone']!='mlp'))


if __name__=='__main__':unittest.main()
