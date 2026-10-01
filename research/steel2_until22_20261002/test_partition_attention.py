import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
import partition_attention as m
ROOT=Path(__file__).resolve().parent
NAMES=['x'+str(i) for i in range(21)]+['spout_no']

class PartitionContracts(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(12)
    def data(self):
        rng=np.random.default_rng(4);x=rng.normal(size=(32,22));x[:,-1]=rng.integers(1,4,32)
        y=np.c_[500+20*x[:,0]*x[:,1],125+6*np.maximum(x[:,2],0)]
        p=y+np.c_[3*x[:,3],x[:,4]]
        return x,y,p
    def config(self,**kwargs):return {**m.DEFAULTS,'trees':4,'channels':3,'depth':2,'width':8,'max_epochs':2,**kwargs}
    def test_sparse_simplex_projection_and_active_derivatives(self):
        x=torch.tensor([[.6,.3,0.],[2.,0.,-3.]],requires_grad=True);p=m.sparsemax(x)
        torch.testing.assert_close(p,torch.tensor([[.6333333,.3333333,.0333333],[1.,0.,0.]]))
        (p*torch.tensor([[1.,2.,3.],[3.,2.,1.]])).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all());self.assertGreater(float(x.grad[0].abs().sum()),0)
    def test_leaf_path_probabilities_are_normalized(self):
        net=m.PartitionLayer(5,3,2,2,True);x=torch.randn(7,5);p=net.probabilities(x)
        self.assertTrue((p>=0).all());torch.testing.assert_close(p.sum(-1),torch.ones(7,3))
        with torch.no_grad():net.logits.zero_();net.threshold.zero_();net.log_temperature.zero_()
        torch.testing.assert_close(net.probabilities(torch.zeros(2,5)),torch.full((2,3,4),.25))
    def test_fixed_control_freezes_only_routing_and_learned_path_updates(self):
        x=torch.randn(9,25);target=torch.randn(9,2)
        for learn in (False,True):
            net=m.PartitionNet(25,self.config(learn_routing=learn));p,_=net(x);loss=(p[:,0]-target).square().mean();loss.backward()
            if learn:self.assertGreater(float(net.partitions.logits.grad.abs().sum()),0)
            else:self.assertIsNone(net.partitions.logits.grad);self.assertFalse(net.partitions.threshold.requires_grad)
            self.assertGreater(float(net.partitions.leaves.grad.abs().sum()),0)
    def test_joint_pc_moves_target_reduces_energy_and_learns_attention_routing(self):
        net=m.PartitionNet(25,self.config(use_attention=True,use_pc=True));x=torch.randn(9,25)
        p,t=net(x,training_graph=True);loss=p.square().mean()+.2*t['initial'].square().mean();loss.backward()
        for tensor in (net.partitions.logits.grad,net.blocks[0].qkv.weight.grad,net.decoder[0].weight.grad):
            self.assertTrue(torch.isfinite(tensor).all());self.assertGreater(float(tensor.abs().sum()),0)
        p0,_=net(x,steps=0);p3,tr=net(x,steps=3)
        self.assertGreater(float((p0-p3).abs().mean()),1e-6)
        self.assertLess(float(tr['energy'][-1].detach().mean()),float(tr['energy'][0].detach().mean()))
    def test_query_population_cannot_change_fit_weights_or_preprocessing(self):
        x,y,p=self.data();c=self.config(use_attention=True,use_pc=True)
        a=m.fit_predict(c,x[:24],y[:24],p[:24],x[24:],p[24:],NAMES,5,selected_settings={'epochs':2})
        b=m.fit_predict(c,x[:24],y[:24],p[:24],x[24:]*500,p[24:],NAMES,5,selected_settings={'epochs':2})
        for k,v in a['model'].net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
        np.testing.assert_array_equal(a['model'].prep.scale,b['model'].prep.scale)
        self.assertIsNone(a['model'].memory_y)
        with self.assertRaisesRegex(ValueError,'never both'):
            m.fit_predict(c,x[:24],y[:24],p[:24],x[24:],p[24:],NAMES,5,selection_y=y[24:],selected_settings={'epochs':1})
    def test_direct_origin_and_residual_parent_added_once(self):
        x,y,p=self.data()
        for mode in ('direct','parent_residual'):
            a=m.fit_predict(self.config(target_mode=mode),x[:24],y[:24],p[:24],x[24:],p[24:],NAMES,5,selected_settings={'epochs':2});model=a['model']
            delta=model.predict(x[24:],p[24:]+7)-model.predict(x[24:],p[24:])
            np.testing.assert_allclose(delta,np.zeros_like(delta) if mode=='direct' else np.full_like(delta,7),atol=1e-10)
    def test_exact_reload_and_same_checkpoint_step_diagnostics(self):
        x,y,p=self.data();(ROOT/'.test_temp').mkdir(exist_ok=True)
        for use_pc in (False,True):
            a=m.fit_predict(self.config(use_attention=True,use_pc=use_pc),x[:24],y[:24],p[:24],x[24:],p[24:],NAMES,5,selected_settings={'epochs':2});model=a['model']
            with tempfile.TemporaryDirectory(dir=ROOT/'.test_temp') as d:
                path=Path(d)/'model.pt';model.save(path);loaded=m.PartitionModel.load(path)
                np.testing.assert_array_equal(loaded.predict(x[24:],p[24:]),a['prediction'])
            k3,energy=model.predict_with_steps(x[24:],p[24:],steps=3,diagnostics=True)
            np.testing.assert_array_equal(k3,a['prediction']);self.assertEqual(len(energy),4 if use_pc else 0)
            np.testing.assert_allclose(model.predict(x[24:25]),model.predict(x[24:])[:1],rtol=1e-6,atol=1e-4)

if __name__=='__main__':unittest.main()
