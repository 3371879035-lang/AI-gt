import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from model_common import Preprocessor
import ensemble_models as ens
import retrieval_models as ret

NAMES=['x'+str(i) for i in range(21)]+['spout_no']

class MechanismContracts(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(17); x=rng.normal(size=(24,22)); x[:,-1]=rng.integers(1,5,24)
        y=np.column_stack((500+20*x[:,0],125+6*x[:,1]))
        return x,y

    def test_preprocessing_fit_only_and_nominal_unknown(self):
        x,y=self.data(); prep=Preprocessor(x[:16],NAMES,4); saved=prep.knots.copy()
        q=x[16:].copy(); q[:,-1]=999; a=prep.transform(q)
        np.testing.assert_array_equal(prep.knots,saved)
        np.testing.assert_array_equal(a[:,-1],np.ones(len(q)))
        np.testing.assert_array_equal(a,prep.transform(np.r_[q,q*100])[:len(q)])

    def test_ensemble_members_learn_separately_and_save_load(self):
        x,y=self.data()
        r=ens.fit_predict(dict(members=4,width=16,n_bins=3,max_epochs=3),x[:16],y[:16],None,x[16:],None,NAMES,1,selection_y=y[16:])
        net=r['model'].net
        self.assertGreater(float(net.out_weight.detach().std(0).mean()),0)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt'; r['model'].save(p); m=ens.EnsembleModel.load(p)
            np.testing.assert_array_equal(m.predict(x[16:]),r['prediction'])
        np.testing.assert_allclose(r['model'].predict(x[16:]),np.r_[r['model'].predict(x[16:19]),r['model'].predict(x[19:])],rtol=1e-6,atol=1e-6)

    def test_pc_moves_joint_target_and_has_backbone_gradient(self):
        torch.set_num_threads(1); torch.manual_seed(2)
        c={**ens.DEFAULTS,'members':4,'width':16,'use_pc':True}
        n=ens.EnsembleNet(12,c); x=torch.randn(8,12)
        p,t=n(x,training_graph=True)
        self.assertGreater(float((p-t['initial']).detach().abs().mean()),0)
        p.square().mean().backward()
        self.assertGreater(float(n.blocks[0].shared.weight.grad.abs().sum()),0)
        self.assertGreater(float(n.decoder[-1].weight.grad.abs().sum()),0)

    def test_retrieval_self_label_exclusion(self):
        c={**ret.DEFAULTS,'fixed_metric':True}; n=ret.RetrievalNet(4,c)
        x=torch.tensor([[0.,0,0,0],[1.,0,0,0],[2.,0,0,0]])
        y=torch.tensor([[99999.,99999.],[10.,20.],[30.,40.]])
        p,_=n(x[:1],x,y,exclude=torch.tensor([0]))
        y[0]=torch.tensor([-99999.,-99999.]); q,_=n(x[:1],x,y,exclude=torch.tensor([0]))
        torch.testing.assert_close(p,q,rtol=0,atol=0)
        self.assertTrue(bool((p<41).all()))

    def test_retrieval_temperature_gradient_remains_finite_with_self_mask(self):
        torch.manual_seed(7); n=ret.RetrievalNet(4,ret.DEFAULTS)
        x=torch.randn(8,4); y=torch.randn(8,2)
        p,_=n(x[:4],x,y,exclude=torch.arange(4))
        p.square().mean().backward()
        self.assertTrue(torch.isfinite(n.log_temperature.grad).all())

    def test_retrieval_memory_is_fit_only_and_roundtrip(self):
        x,y=self.data()
        r=ret.fit_predict(dict(width=16,n_bins=3,max_epochs=2),x[:16],y[:16],None,x[16:],None,NAMES,2,selection_y=y[16:])
        self.assertEqual(len(r['model'].memory_x),16)
        np.testing.assert_array_equal(r['model'].memory_x,r['model'].prep.transform(x[:16]))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt'; r['model'].save(p); m=ret.RetrievalModel.load(p)
            np.testing.assert_array_equal(m.predict(x[16:]),r['prediction'])

    def test_outer_refit_rejects_query_labels(self):
        x,y=self.data()
        for mod in (ens,ret):
            with self.assertRaisesRegex(ValueError,'never both'):
                mod.fit_predict({},x[:16],y[:16],None,x[16:],None,NAMES,1,selection_y=y[16:],selected_settings={'epochs':1})

    def test_residual_parent_is_required_and_added_once(self):
        x,y=self.data(); parent=y[:16]+1
        r=ret.fit_predict(dict(target_mode='parent_residual',fixed_metric=True,n_bins=3,max_epochs=1),x[:16],y[:16],parent,x[16:],y[16:]+1,NAMES,3,selection_y=y[16:])
        np.testing.assert_allclose(r['prediction'],y[16:],rtol=0,atol=1e-6)
        with self.assertRaisesRegex(ValueError,'matching parent'):r['model'].predict(x[16:])

if __name__=='__main__':unittest.main()
