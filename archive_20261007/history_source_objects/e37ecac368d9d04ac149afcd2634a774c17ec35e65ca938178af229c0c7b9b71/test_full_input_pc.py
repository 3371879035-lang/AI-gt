"""Synthetic unit checks only; no official data or research training runs."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from full_input_pc import Network, DEFAULTS, FullInputPC, fit_predict


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng=np.random.default_rng(71)
        self.x=rng.normal(size=(12,22)); self.q=rng.normal(size=(5,22))
        self.y=np.column_stack((20+self.x[:,0]*2,80+self.x[:,1]*3))
        self.names=['field_'+str(i) for i in range(22)]
        self.c=dict(width=8,heads=2,layers=1,latent_dim=4,pc_steps=3,max_epochs=2,patience=2)

    def fit(self,**kw):
        return fit_predict(self.c,self.x,self.y,np.zeros((12,2)),self.q,np.zeros((5,2)),
                           self.names,9,**kw)

    def test_joint_pc_is_supervised_and_trainable(self):
        torch.manual_seed(9); net=Network({**DEFAULTS,**self.c})
        x=torch.tensor(self.x,dtype=torch.float32)
        ps,es=net(x,training_graph=True)
        self.assertGreater(float((ps[3]-ps[0]).detach().abs().mean()),0)
        self.assertLess(float(es[-1].detach().mean()),float(es[0].detach().mean()))
        loss=(ps[-1]-torch.ones_like(ps[-1])).abs().mean()
        loss.backward()
        for block in (net.encoder,net.to_latent,net.initial_target,net.target_decoder,net.feature_decoder):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in block.parameters()))
        before=net.value.detach().clone()
        torch.optim.SGD(net.parameters(),lr=.01).step()
        self.assertFalse(torch.equal(before,net.value))

    def test_fixed_refit_save_load_batch_and_parent_independence(self):
        r=self.fit(selected_settings={'epochs':2}); m=r['model']
        self.assertEqual(r['selected_settings']['epochs'],2)
        self.assertFalse(r['selected_settings']['parent_used'])
        p=m.predict(self.q)
        np.testing.assert_array_equal(p,m.predict(self.q,np.full((5,2),1e9)))
        np.testing.assert_allclose(p,np.concatenate([m.predict(self.q[:2]),m.predict(self.q[2:])]),rtol=1e-6,atol=1e-6)
        larger=np.tile(self.q,(57,1))
        np.testing.assert_allclose(m.predict(larger),np.concatenate([m.predict(larger[:111]),m.predict(larger[111:])]),rtol=1e-6,atol=1e-6)
        self.assertEqual(r['selected_settings']['prediction_chunk_size'],256)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'; m.save(path)
            np.testing.assert_array_equal(p,FullInputPC.load(path).predict(self.q))
            np.testing.assert_array_equal(m.predict(larger),FullInputPC.load(path).predict(larger))
        self.assertGreater(r['curves'][0]['normalized_target_movement'],0)
        self.assertEqual(len(m.predict_with_steps(self.q,steps=1,diagnostics=True)[1]),2)

    def test_selection_only_epoch_and_no_query_label_refit(self):
        sy=np.tile([20.,80.],(5,1))
        chosen=self.fit(selection_y=sy)
        self.assertGreaterEqual(chosen['selected_settings']['epochs'],1)
        with self.assertRaises(ValueError):
            self.fit(selection_y=sy,selected_settings=chosen['selected_settings'])
        result=self.fit(selected_settings=chosen['selected_settings'])
        self.assertTrue(all(c['selection_normalized_mae'] is None for c in result['curves']))
        with self.assertRaises(ValueError): self.fit(selected_settings={'epochs':0})

    def test_matched_no_pc_and_fit_only_preprocessing(self):
        c={**DEFAULTS,**self.c}; torch.manual_seed(11); a=Network(c)
        torch.manual_seed(11); b=Network({**c,'pc_steps':0})
        for key in a.state_dict(): torch.testing.assert_close(a.state_dict()[key],b.state_dict()[key],rtol=0,atol=0)
        original=self.c; self.c={**self.c,'use_pc':False}
        r=self.fit(selected_settings={'epochs':1,'pc_steps':3}); self.c=original
        self.assertEqual(r['model'].config['pc_steps'],0)
        self.assertEqual(r['curves'][0]['normalized_target_movement'],0)
        np.testing.assert_array_equal(r['model'].x_center,np.median(self.x,axis=0))
        p=r['model'].predict_with_steps(self.q,steps=0)
        np.testing.assert_array_equal(p,r['prediction'])

    def test_independent_mlp_joint_pc_branch(self):
        config={**DEFAULTS,**self.c,'use_attention':False,'use_pc':True}
        torch.manual_seed(9); initial=Network(config)
        self.assertFalse(any(isinstance(m,torch.nn.MultiheadAttention) for m in initial.modules()))
        self.assertFalse(hasattr(initial,'encoder'))
        ps,es=initial(torch.tensor(self.x,dtype=torch.float32),training_graph=True)
        self.assertGreater(float((ps[-1]-ps[0]).detach().abs().mean()),0)
        (ps[-1]-torch.ones_like(ps[-1])).abs().mean().backward()
        for block in (initial.token_mlp,initial.field_projection,initial.target_decoder):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in block.parameters()))
        before=initial.field_projection[0].weight.detach().clone()
        torch.optim.SGD(initial.parameters(),lr=.01).step()
        self.assertFalse(torch.equal(before,initial.field_projection[0].weight))
        self.c=config; result=self.fit(selected_settings={'epochs':1})
        model=result['model']
        self.assertFalse(result['selected_settings']['use_attention'])
        self.assertEqual(model.config['pc_steps'],3)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'mlp_pc.pt'; model.save(path)
            restored=FullInputPC.load(path)
            self.assertFalse(any(isinstance(m,torch.nn.MultiheadAttention) for m in restored.net.modules()))
            np.testing.assert_array_equal(model.predict(self.q),restored.predict(self.q))


if __name__=='__main__': unittest.main()
