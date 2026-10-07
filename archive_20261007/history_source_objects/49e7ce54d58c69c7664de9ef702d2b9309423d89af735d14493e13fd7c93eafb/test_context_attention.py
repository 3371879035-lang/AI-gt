import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
import context_attention as ctx
NAMES=['x'+str(i) for i in range(21)]+['spout_no']

class ContextContracts(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(31);x=rng.normal(size=(24,22));x[:,-1]=rng.integers(1,4,24)
        y=np.c_[500+15*x[:,0],125+5*x[:,1]]
        return x,y

    def test_self_label_excluded_even_from_learned_pair_values(self):
        torch.set_num_threads(1);torch.manual_seed(31)
        net=ctx.ContextNet(4,{**ctx.DEFAULTS,'neighbors':2,'joint_pc':True})
        torch.nn.init.normal_(net.pair_value[-1].weight,std=.1)
        net.eval();x=torch.randn(5,4);y=torch.randn(5,2)
        p,_=net(x[:1],x,y,exclude=torch.tensor([0]))
        y[0]=torch.tensor([99999.,-99999.])
        q,_=net(x[:1],x,y,exclude=torch.tensor([0]))
        torch.testing.assert_close(p,q,rtol=0,atol=0)

    def test_pc_moves_target_and_body_decoder_learn(self):
        torch.set_num_threads(1);torch.manual_seed(39)
        net=ctx.ContextNet(6,{**ctx.DEFAULTS,'neighbors':3,'joint_pc':True})
        q=torch.randn(4,6);mem=torch.randn(8,6);labels=torch.randn(8,2)
        p,t=net(q,mem,labels)
        self.assertGreater(float((p-t['initial']).detach().abs().sum()),0)
        p.square().mean().backward()
        for parameter in (net.encode[0].weight,net.target_decoder.weight,net.pair_value[-1].weight,net.log_temperature):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()),0)

    def test_fit_only_memory_and_saved_joint_pc_predictions(self):
        x,y=self.data();parent=y[:16]+np.c_[x[:16,2],x[:16,3]];qp=y[16:]+1
        out=ctx.fit_predict({'width':12,'neighbors':5,'max_epochs':2,'joint_pc':True},x[:16],y[:16],parent,x[16:],qp,NAMES,31,selection_y=y[16:])
        model=out['model'];self.assertEqual(len(model.memory_x),16)
        np.testing.assert_array_equal(model.memory_x,model.prep.transform(x[:16]))
        np.testing.assert_allclose(model.memory_y*model.ys+model.yc,y[:16]-parent,atol=1e-6)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt';model.save(path);loaded=ctx.RetrievalContextModel.load(path)
            np.testing.assert_array_equal(loaded.predict(x[16:],qp),out['prediction'])
        p,energy=model.predict_with_steps(x[16:],qp,steps=3,diagnostics=True)
        np.testing.assert_array_equal(p,out['prediction']);self.assertEqual(len(energy),4)
        k0=model.predict_with_steps(x[16:],qp,steps=0)
        self.assertGreater(np.abs(k0-p).sum(),0)

    def test_query_population_does_not_change_context(self):
        x,y=self.data();out=ctx.fit_predict({'width':12,'neighbors':5,'max_epochs':1},x[:16],y[:16],y[:16]+1,x[16:],y[16:]+1,NAMES,32,selection_y=y[16:])
        model=out['model'];q=np.r_[x[16:18],x[18:]*100]
        parent=np.r_[y[16:18]+1,y[18:]+1]
        np.testing.assert_allclose(model.predict(q,parent)[:2],model.predict(x[16:18],y[16:18]+1),rtol=0,atol=1e-5)

    def test_refit_disallows_query_labels(self):
        x,y=self.data()
        with self.assertRaisesRegex(ValueError,'never both'):
            ctx.fit_predict({},x[:16],y[:16],y[:16],x[16:],y[16:],NAMES,31,selection_y=y[16:],selected_settings={'epochs':1})

if __name__=='__main__':unittest.main()
