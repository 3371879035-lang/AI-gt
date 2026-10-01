import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
import edge_function_models as edge
import gaussian_models as gp
NAMES=['x'+str(i) for i in range(21)]+['spout_no']

class Contracts(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(15);x=rng.normal(size=(24,22));x[:,-1]=1
        y=np.column_stack((500+25*x[:,0]*x[:,1],125+5*x[:,2]));return x,y
    def test_composed_edge_pc_supervises_real_target_and_latent(self):
        torch.set_num_threads(1);torch.manual_seed(1)
        n=edge.EdgeNet(22,{**edge.DEFAULTS,'use_pc':True});x=torch.randn(8,22)
        p,trace=n(x,training_graph=True)
        self.assertGreater(float((p-trace['initial']).detach().abs().mean()),0)
        p.square().mean().backward();self.assertGreater(float(n.first.weight.grad.abs().sum()),0)
    def test_edge_roundtrip(self):
        x,y=self.data();r=edge.fit_predict(dict(max_epochs=2,width=6),x[:16],y[:16],None,x[16:],None,NAMES,1,selection_y=y[16:])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.pt';r['model'].save(p);m=edge.EdgeModel.load(p);np.testing.assert_array_equal(m.predict(x[16:]),r['prediction'])
    def test_gp_fit_only_noise_and_roundtrip(self):
        x,y=self.data();c=dict(max_optimizer_iterations=2)
        a=gp.fit_predict(c,x[:16],y[:16],None,x[16:],None,NAMES,1,selection_y=y[16:])
        b=gp.fit_predict(c,x[:16],y[:16],None,x[16:],None,NAMES,1,selection_y=y[16:]+1e6)
        np.testing.assert_array_equal(a['prediction'],b['prediction']);self.assertEqual(len(a['model'].gps[0].X_train_),16)
        self.assertIn('WhiteKernel',str(type(a['model'].gps[0].kernel_.k2)))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.pt';a['model'].save(p);m=gp.GaussianModel.load(p);np.testing.assert_array_equal(m.predict(x[16:]),a['prediction'])
    def test_gp_refit_blocks_query_labels(self):
        x,y=self.data()
        with self.assertRaisesRegex(ValueError,'never both'):gp.fit_predict({},x,y,None,x,None,NAMES,1,selection_y=y,selected_settings={'epochs':1})

if __name__=='__main__':unittest.main()
