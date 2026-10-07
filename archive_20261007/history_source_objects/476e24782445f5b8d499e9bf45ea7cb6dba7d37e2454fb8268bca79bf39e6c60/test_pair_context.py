import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
import pair_context as pair
from pair_training import pair_absolute_loss
NAMES=['x'+str(i) for i in range(21)]+['spout_no']

class PairContracts(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(91);x=rng.normal(size=(24,22));x[:,-1]=rng.integers(1,4,24)
        y=np.c_[500+20*x[:,0],125+6*x[:,1]]
        return x,y

    def test_pair_loss_exposes_errors_cancelled_by_pooling(self):
        estimates=torch.tensor([[[0.,2.],[2.,0.]]],requires_grad=True)
        truth=torch.tensor([[1.,1.]])
        self.assertEqual(float((estimates.mean(1)-truth).detach().abs().mean()),0)
        loss=pair_absolute_loss(estimates,truth,torch.ones(2));self.assertEqual(float(loss.detach()),1)
        loss.backward();torch.testing.assert_close(estimates.grad,torch.tensor([[[-.25,.25],[.25,-.25]]]))

    def test_self_label_excluded_from_each_relation(self):
        torch.set_num_threads(1);torch.manual_seed(91)
        net=pair.PairContextNet(5,{**pair.DEFAULTS,'neighbors':3})
        x=torch.randn(8,5);y=torch.randn(8,2);net.eval()
        p,t=net(x[:1],x,y,exclude=torch.tensor([0]))
        y[0]=torch.tensor([1e6,-1e6])
        q,u=net(x[:1],x,y,exclude=torch.tensor([0]))
        torch.testing.assert_close(p,q,rtol=0,atol=0)
        torch.testing.assert_close(t['pair_predictions'],u['pair_predictions'],rtol=0,atol=0)

    def test_pair_heads_learn_while_context_encoder_is_frozen(self):
        x,y=self.data();c={**pair.DEFAULTS,'width':12,'target_mode':'direct','pair_supervision':True}
        torch.manual_seed(91);initial=pair.PairContextNet(21*5+4,c)
        out=pair.fit_predict({'width':12,'target_mode':'direct','pair_supervision':True,'max_epochs':2},x[:16],y[:16],None,x[16:],None,NAMES,91,selection_y=y[16:])
        net=out['model'].net
        for p,q in zip(initial.encode.parameters(),net.encode.parameters()):torch.testing.assert_close(p,q,rtol=0,atol=0)
        self.assertTrue(all(not p.requires_grad for p in net.encode.parameters()))
        self.assertGreater(float(net.pair_value[-1].weight.detach().abs().sum()),0)

    def test_direct_pc_and_save_load_do_not_add_parent(self):
        x,y=self.data();c=dict(width=12,target_mode='direct',pair_supervision=True,joint_pc=True,max_epochs=2)
        out=pair.fit_predict(c,x[:16],y[:16],None,x[16:],None,NAMES,91,selection_y=y[16:]);model=out['model']
        a=model.predict(x[16:],y[16:]+9999);b=model.predict(x[16:],y[16:]-9999)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(model.predict_with_steps(x[16:],None,steps=3),a)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt';model.save(p);loaded=pair.RetrievalPairContextModel.load(p)
            np.testing.assert_array_equal(loaded.predict(x[16:]),a)
        k0=model.predict_with_steps(x[16:],None,steps=0)
        self.assertGreater(np.abs(k0-a).sum(),0)

    def test_refit_excludes_query_targets(self):
        x,y=self.data()
        with self.assertRaisesRegex(ValueError,'never both'):
            pair.fit_predict({},x[:16],y[:16],y[:16],x[16:],y[16:],NAMES,91,selection_y=y[16:],selected_settings={'epochs':1})

    def test_fit_memory_has_no_query_population(self):
        x,y=self.data();out=pair.fit_predict(dict(width=12,target_mode='direct',pair_supervision=True,max_epochs=1),x[:16],y[:16],None,x[16:],None,NAMES,91,selection_y=y[16:])
        model=out['model'];self.assertEqual(len(model.memory_x),16)
        np.testing.assert_array_equal(model.memory_x,model.prep.transform(x[:16]))
        np.testing.assert_allclose(model.memory_y*model.ys+model.yc,y[:16],rtol=0,atol=1e-5)

if __name__=='__main__':unittest.main()
