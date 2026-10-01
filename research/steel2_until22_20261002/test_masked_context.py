import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
import masked_context as masked
from model_common import Preprocessor
NAMES=['x'+str(i) for i in range(21)]+['spout_no']

class MaskedContracts(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(77);x=rng.normal(size=(24,22));x[:,-1]=rng.integers(1,4,24)
        x[:,2]=x[:,0]*.7+x[:,1]*.2
        y=np.c_[500+20*x[:,0],125+6*x[:,1]]
        return x,y

    def test_all_ramp_channels_of_masked_field_hidden(self):
        x,y=self.data();prep=Preprocessor(x,NAMES,4);tx=torch.from_numpy(prep.transform(x))
        net=masked.MaskedContextNet(prep.output_dim,masked.DEFAULTS)
        fields=torch.zeros((len(x),22),dtype=torch.bool);fields[:,3]=True;fields[:,21]=True
        hidden=net.corrupt_fields(tx,fields)
        torch.testing.assert_close(hidden[:,:15],tx[:,:15],rtol=0,atol=0)
        self.assertEqual(float(hidden[:,15:20].abs().sum()),0)
        torch.testing.assert_close(hidden[:,20:105],tx[:,20:105],rtol=0,atol=0)
        self.assertEqual(float(hidden[:,105:].abs().sum()),0)

    def test_pretraining_changes_encoder_and_then_freezes_it(self):
        torch.set_num_threads(1);torch.manual_seed(77)
        x,y=self.data();prep=Preprocessor(x,NAMES,4);tx=torch.from_numpy(prep.transform(x))
        c={**masked.DEFAULTS,'pretrain_epochs':5}
        net=masked.MaskedContextNet(prep.output_dim,c)
        initial=[p.detach().clone() for p in net.encode.parameters()]
        net.pretrain_fit(tx,c,77)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(initial,net.encode.parameters())))
        self.assertTrue(all(not p.requires_grad for p in net.encode.parameters()))
        self.assertLess(net.pretraining_curves[-1]['fit_masked_reconstruction_loss'],net.pretraining_curves[0]['fit_masked_reconstruction_loss'])
        self.assertTrue(all(not v['query_used'] for v in net.pretraining_curves))

    def test_random_control_has_no_pretraining(self):
        x,y=self.data();prep=Preprocessor(x,NAMES,4);tx=torch.from_numpy(prep.transform(x))
        c={**masked.DEFAULTS,'pretrain':False};net=masked.MaskedContextNet(prep.output_dim,c)
        initial=[p.detach().clone() for p in net.encode.parameters()];net.pretrain_fit(tx,c,77)
        self.assertEqual(net.pretraining_curves,[])
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(initial,net.encode.parameters())))

    def test_query_inputs_do_not_change_fit_pretraining(self):
        x,y=self.data();c=dict(width=12,pretrain_epochs=3,max_epochs=1)
        args=[c,x[:16],y[:16],y[:16]+1]
        a=masked.fit_predict(*args,x[16:],y[16:]+1,NAMES,77,selection_y=y[16:])
        b=masked.fit_predict(*args,x[16:]*1000,y[16:]+1,NAMES,77,selection_y=y[16:])
        self.assertEqual(a['pretraining_curves'],b['pretraining_curves'])
        self.assertEqual(a['encoder_pretrain_sha256'],b['encoder_pretrain_sha256'])
        for p,q in zip(a['model'].net.encode.parameters(),b['model'].net.encode.parameters()):
            torch.testing.assert_close(p,q,rtol=0,atol=0)

    def test_joint_pc_fit_and_saved_context_are_self_contained(self):
        x,y=self.data();c=dict(width=12,pretrain_epochs=2,max_epochs=1,joint_pc=True,freeze_encoder=False)
        a=masked.fit_predict(c,x[:16],y[:16],y[:16]+np.c_[x[:16,3],x[:16,4]],x[16:],y[16:]+1,NAMES,77,selection_y=y[16:])
        model=a['model'];self.assertEqual(len(model.memory_x),16)
        self.assertGreater(len(a['pretraining_curves']),0)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt';model.save(p);loaded=masked.RetrievalMaskedContextModel.load(p)
            np.testing.assert_array_equal(loaded.predict(x[16:],y[16:]+1),a['prediction'])
        k0=model.predict_with_steps(x[16:],y[16:]+1,steps=0)
        self.assertGreater(np.abs(k0-a['prediction']).sum(),0)

    def test_refit_cannot_receive_query_targets(self):
        x,y=self.data()
        with self.assertRaisesRegex(ValueError,'never both'):
            masked.fit_predict({},x[:16],y[:16],y[:16],x[16:],y[16:],NAMES,77,selection_y=y[16:],selected_settings={'epochs':1})

if __name__=='__main__':unittest.main()
