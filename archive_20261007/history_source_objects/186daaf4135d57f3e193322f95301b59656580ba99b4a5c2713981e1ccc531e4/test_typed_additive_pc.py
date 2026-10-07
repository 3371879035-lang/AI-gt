"""Synthetic checks only; official training and frozen modules stay untouched."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from typed_additive_pc import fit_predict, TypedAdditivePC

NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate',
       'humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff',
       'total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed',
       'furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); rng=np.random.default_rng(81)
        self.x=rng.normal(size=(24,22)); self.x[:,-1]=np.tile([1,3,9],8)
        self.q=rng.normal(size=(7,22)); self.q[:,-1]=[1,3,9,999,np.nan,1,9]
        self.y=np.column_stack((500+self.x[:,0]*20,130+self.x[:,1]*8))
        self.c=dict(width=8,heads=2,latent_dim=4,max_epochs=2,patience=2)

    def fit(self,**kwargs):
        return fit_predict(self.c,self.x,self.y,None,self.q,None,NAMES,23,**kwargs)

    def test_additive_nominal_sparse_pc_gradients(self):
        r=self.fit(selected_settings={'epochs':1}); m=r['model']; net=m.net
        self.assertEqual(m.config['spout_categories'],[1.,3.,9.])
        encoded=m._x(self.q); np.testing.assert_array_equal(encoded[:,-1],[1,2,3,0,0,1,3])
        self.assertTrue(net.attention_mask.any()); self.assertFalse(net.attention_mask.diagonal().any())
        self.assertFalse(hasattr(net,'feature_decoder'))
        net.zero_grad(); ps,es=net(torch.from_numpy(m._x(self.x)),training_graph=True)
        (ps[-1]-torch.ones_like(ps[-1])).abs().mean().backward()
        for param in (net.main_coeff,net.category_main.weight,net.interaction_gate):
            self.assertGreater(float(param.grad.abs().sum()),0)
        for block in (net.attention,net.to_latent,net.initial_target,net.target_decoder):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in block.parameters()))
        before=net.main_coeff.detach().clone(); torch.optim.SGD(net.parameters(),lr=.01).step()
        self.assertFalse(torch.equal(before,net.main_coeff))
        self.assertGreater(float((ps[-1]-ps[0]).detach().abs().mean()),0)
        self.assertLess(float(es[-1].detach().mean()),float(es[0].detach().mean()))
        self.assertGreater(r['curves'][0]['normalized_target_movement'],0)

    def test_save_batch_and_no_parent(self):
        r=self.fit(selected_settings={'epochs':2}); m=r['model']; q=np.tile(self.q,(41,1))
        p=m.predict(q)
        np.testing.assert_array_equal(p,m.predict(q,np.ones((len(q),2))*1e9))
        np.testing.assert_allclose(p,np.concatenate([m.predict(q[:113]),m.predict(q[113:])]),rtol=1e-6,atol=1e-6)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'typed.pt'; m.save(path)
            np.testing.assert_array_equal(p,TypedAdditivePC.load(path).predict(q))
        self.assertEqual(len(m.predict_with_steps(self.q,steps=3,diagnostics=True)[1]),4)

    def test_epoch_label_contract_and_matched_initialization(self):
        sy=np.tile([500.,130.],(7,1)); selected=self.fit(selection_y=sy)
        fixed=selected['selected_settings']; refit=self.fit(selected_settings=fixed)
        self.assertTrue(all(v['selection_normalized_mae'] is None for v in refit['curves']))
        with self.assertRaises(ValueError): self.fit(selection_y=sy,selected_settings=fixed)
        with self.assertRaises(ValueError): self.fit(selected_settings={'epochs':0})
        # lr=0 preserves the exact same random initialization in both branches.
        self.c={**self.c,'lr':0}; pc=self.fit(selected_settings={'epochs':1})
        self.c={**self.c,'use_pc':False}; direct=self.fit(selected_settings={'epochs':1})
        for key in pc['model'].net.state_dict():
            torch.testing.assert_close(pc['model'].net.state_dict()[key],direct['model'].net.state_dict()[key],rtol=0,atol=0)
        np.testing.assert_array_equal(pc['model'].predict_with_steps(self.q,steps=0),direct['prediction'])
        self.assertEqual(direct['curves'][0]['normalized_target_movement'],0)


if __name__=='__main__': unittest.main()
