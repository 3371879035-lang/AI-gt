import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
import distribution_attention as model

NAMES=['x'+str(i) for i in range(21)]+['spout_no']

class DistributionContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
    def data(self):
        rng=np.random.default_rng(89);x=rng.normal(size=(30,22));x[:,-1]=rng.integers(1,4,30)
        y=np.c_[500+20*x[:,0],125+6*x[:,1]];p=y+np.c_[2*x[:,2],x[:,3]]
        return x,y,p
    def test_exact_crps_matches_numerical_cdf_integral(self):
        probabilities=torch.tensor([[[.2,.8],[.6,.4]]],dtype=torch.float64,requires_grad=True)
        edges=torch.tensor([[0.,1.,3.],[-2.,0.,1.]],dtype=torch.float64)
        truth=torch.tensor([[1.7,-3.]],dtype=torch.float64)
        score=model.histogram_crps(probabilities,edges,truth)
        for j in range(2):
            grid=np.linspace(-4,4,100001);cdf=np.zeros_like(grid)
            for k in range(2):cdf+=float(probabilities[0,j,k].detach())*np.clip((grid-float(edges[j,k]))/float(edges[j,k+1]-edges[j,k]),0,1)
            numeric=np.trapezoid((cdf-(grid>=float(truth[0,j])).astype(float))**2,grid)
            self.assertAlmostEqual(float(score[0,j].detach()),numeric,places=4)
        score.sum().backward();self.assertTrue(torch.isfinite(probabilities.grad).all())
    def test_median_is_continuous_quantile_and_not_mean(self):
        p=torch.tensor([[[.8,.2],[.2,.8]]]);e=torch.tensor([[0.,1.,10.],[0.,1.,10.]])
        m=model.histogram_median(p,e)
        torch.testing.assert_close(m,torch.tensor([[.625,4.375]]))
        self.assertGreater(float((m-torch.tensor([[1.5,4.5]])).abs().sum()),0)
    def test_support_and_prior_use_current_fit_not_selection_settings(self):
        x,y,p=self.data();c=dict(backbone='mlp',width=8,target_bins=8,max_epochs=1)
        s=model.fit_predict(c,x[:18],y[:18],p[:18],x[18:22],p[18:22],NAMES,9,selection_y=y[18:22])
        settings={**s['selected_settings'],'cdf_edges':[[999.]*9]*2,'cdf_log_prior':[[999.]*8]*2}
        a=model.fit_predict(c,x[:22],y[:22],p[:22],x[22:],p[22:],NAMES,9,selected_settings=settings)
        b=model.fit_predict(c,x[:22],y[:22],p[:22],x[22:],p[22:],NAMES,9,selected_settings=s['selected_settings'])
        np.testing.assert_array_equal(a['prediction'],b['prediction'])
        expected=model.fit_support((y[:22]-p[:22]-a['model'].yc)/a['model'].ys,8)[0]
        np.testing.assert_array_equal(a['selected_settings']['cdf_edges'],expected)
    def test_outer_targets_rejected_and_query_population_is_not_memory(self):
        x,y,p=self.data()
        with self.assertRaisesRegex(ValueError,'never both'):
            model.fit_predict({},x[:20],y[:20],p[:20],x[20:],p[20:],NAMES,9,selection_y=y[20:],selected_settings={'epochs':1})
        c=dict(backbone='mlp',width=8,target_bins=8)
        a=model.fit_predict(c,x[:20],y[:20],p[:20],x[20:],p[20:],NAMES,9,selected_settings={'epochs':1})
        changed=x[20:]*1000
        b=model.fit_predict(c,x[:20],y[:20],p[:20],changed,p[20:],NAMES,9,selected_settings={'epochs':1})
        for k in a['model'].net.state_dict():torch.testing.assert_close(a['model'].net.state_dict()[k],b['model'].net.state_dict()[k],rtol=0,atol=0)
        self.assertIsNone(a['model'].memory_y)
        np.testing.assert_array_equal(a['model'].prep.knots,b['model'].prep.knots)
    def test_attention_and_distribution_heads_receive_finite_gradients(self):
        c={**model.DEFAULTS,'width':8,'target_bins':8,'dropout':0.}
        c['cdf_edges'],c['cdf_log_prior']=model.fit_support(np.random.default_rng(7).normal(size=(30,2)),8)
        net=model.DistributionNet(21*5+4,c);x=torch.randn(5,21*5+4);y=torch.randn(5,2)
        opt=torch.optim.Adam(net.parameters(),lr=.001)
        for _ in range(2):
            opt.zero_grad();p,t=net(x);loss=model.histogram_crps(t['probabilities'],net.edges,y).mean();loss.backward();opt.step()
        self.assertGreater(float(net.blocks[0].attention.in_proj_weight.grad.abs().sum()),0)
        self.assertTrue(torch.isfinite(net.head.weight.grad).all())
        self.assertTrue(bool((t['probabilities'].cumsum(-1).diff(dim=-1)>=0).all()))
    def test_save_load_direct_parent_independence_and_row_batch_invariance(self):
        x,y,p=self.data();c=dict(width=8,layers=1,target_bins=8,target_mode='direct',dropout=0.)
        a=model.fit_predict(c,x[:20],y[:20],None,x[20:],None,NAMES,9,selected_settings={'epochs':2});m=a['model']
        np.testing.assert_array_equal(m.predict(x[20:],p[20:]+1e6),a['prediction'])
        # Each example's field Attention is independent of other query rows.
        np.testing.assert_allclose(m.predict(x[20:21]),m.predict(x[20:])[:1],atol=1e-4,rtol=1e-6)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt';m.save(path);loaded=model.DistributionModel.load(path)
            np.testing.assert_array_equal(loaded.predict(x[20:]),a['prediction'])
    def test_degenerate_support_is_finite_and_strictly_ordered(self):
        e,p=model.fit_support(np.ones((20,2)),8)
        self.assertTrue(np.isfinite(e).all());self.assertTrue((np.diff(e,axis=1)>0).all())
        self.assertTrue(np.isfinite(p).all())

if __name__=='__main__':unittest.main()
