import itertools
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
import tensor_anova as m
from model_common import Preprocessor
ROOT=Path(__file__).resolve().parent
NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp',
 'coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff',
 'lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg',
 'air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
class TensorContracts(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(19)
    def data(self):
        g=np.random.default_rng(11);x=g.normal(size=(36,22));x[:,-1]=g.integers(1,4,len(x))
        y=np.c_[500+20*x[:,3]+5*x[:,1]*x[:,2],125+5*x[:,11]+2*x[:,5]*x[:,17]]
        parent=y+np.c_[2*x[:,4],x[:,6]]
        return x,y,parent
    def config(self,**kw):return {**m.DEFAULTS,'n_bins':2,'field_hidden':4,'rank':3,'max_epochs':3,**kw}
    def test_tensor_polynomial_matches_brute_distinct_products_and_derivatives(self):
        x=torch.randn(4,2,5,3,dtype=torch.float64,requires_grad=True)
        for k in (2,3):
            expected=sum(torch.stack([x[:,:,i,:] for i in ids],-2).prod(-2) for ids in itertools.combinations(range(5),k))
            actual=m.distinct_interactions(x,k)
            torch.testing.assert_close(actual,expected)
            ga=torch.autograd.grad(actual.square().sum(),x,retain_graph=True)[0]
            ge=torch.autograd.grad(expected.square().sum(),x,retain_graph=True)[0]
            torch.testing.assert_close(ga,ge)
    def test_fit_anchor_removes_field_and_interaction_effects(self):
        x,y,p=self.data();a=m.fit_predict(self.config(),x[:28],y[:28],p[:28],x[28:],p[28:],NAMES,6,selected_settings={'epochs':1})
        net=a['model'].net;main,terms=net.components(net.anchor[None])
        torch.testing.assert_close(main,torch.zeros_like(main),rtol=0,atol=0)
        for t in terms:torch.testing.assert_close(t,torch.zeros_like(t),rtol=0,atol=0)
    def test_target_schema_masks_time_but_does_not_treat_spout_as_ordinal(self):
        x,y,p=self.data();a=m.fit_predict(self.config(),x[:28],y[:28],p[:28],x[28:],p[28:],NAMES,6,selected_settings={'epochs':2})
        model=a['model'];q=x[28:].copy();q[:,0]+=50
        np.testing.assert_array_equal(model.predict(q)[:,1],model.predict(x[28:])[:,1])
        cat=model.prep.transform(x[28:])[:,21*3:]
        self.assertTrue(np.all(cat.sum(1)==1));self.assertEqual(model.net.mask[1].sum(),10)
        self.assertGreater(np.abs(model.predict(q)[:,0]-model.predict(x[28:])[:,0]).max(),0)
    def test_main_and_interaction_parameters_have_finite_learning_gradients(self):
        x,y,p=self.data();prep=Preprocessor(x,NAMES,2);c=self.config()
        c.update(fit_anchor=prep.transform(x).mean(0).tolist(),target_field_mask=np.ones((2,22)).tolist())
        net=m.TensorANOVANet(prep.output_dim,c);out,_=net(torch.from_numpy(prep.transform(x)))
        out.square().mean().backward()
        for grad in (net.field_w.grad,net.factor_w.grad,net.factor_coeff.grad):
            self.assertTrue(torch.isfinite(grad).all());self.assertGreater(float(grad.abs().sum()),0)
        add=m.TensorANOVANet(prep.output_dim,{**c,'interaction_order':1})
        self.assertFalse(hasattr(add,'factor_w'))
    def test_query_population_and_parent_cannot_change_fit_parameters_or_anchors(self):
        x,y,p=self.data();c=self.config(target_mode='parent_residual')
        a=m.fit_predict(c,x[:28],y[:28],p[:28],x[28:],p[28:],NAMES,6,selected_settings={'epochs':2})
        b=m.fit_predict(c,x[:28],y[:28],p[:28],x[28:]*200,p[28:]+100,NAMES,6,selected_settings={'epochs':2})
        for k,v in a['model'].net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
        np.testing.assert_array_equal(a['model'].prep.scale,b['model'].prep.scale)
        self.assertIsNone(a['model'].memory_y)
    def test_outer_refit_rebuilds_anchor_and_selects_only_inner_epoch(self):
        x,y,p=self.data();c=self.config()
        inner=m.fit_predict(c,x[:24],y[:24],p[:24],x[24:28],p[24:28],NAMES,6,selection_y=y[24:28])
        best=min(inner['curves'],key=lambda row:row['selection_wmape'])['epoch']
        self.assertEqual(best,inner['selected_settings']['epochs']);self.assertNotIn('fit_anchor',inner['selected_settings'])
        outer=m.fit_predict(c,x[:28],y[:28],p[:28],x[28:],p[28:],NAMES,6,selected_settings=inner['selected_settings'])
        prep=outer['model'].prep
        np.testing.assert_array_equal(outer['model'].net.anchor.detach().numpy(),prep.transform(x[:28]).mean(0))
        with self.assertRaisesRegex(ValueError,'never both'):
            m.fit_predict(c,x[:28],y[:28],p[:28],x[28:],p[28:],NAMES,6,selection_y=y[28:],selected_settings={'epochs':1})
    def test_bitwise_cold_reload_direct_origin_and_residual_parent_once(self):
        x,y,p=self.data();(ROOT/'.test_temp').mkdir(exist_ok=True)
        for mode in ('direct','parent_residual'):
            a=m.fit_predict(self.config(target_mode=mode),x[:28],y[:28],p[:28],x[28:],p[28:],NAMES,6,selected_settings={'epochs':2});model=a['model']
            with tempfile.TemporaryDirectory(dir=ROOT/'.test_temp') as d:
                path=Path(d)/'model.pt';model.save(path);loaded=m.TensorANOVAModel.load(path)
                np.testing.assert_array_equal(loaded.predict(x[28:],p[28:]),a['prediction'])
            delta=model.predict(x[28:],p[28:]+7)-model.predict(x[28:],p[28:])
            np.testing.assert_allclose(delta,np.zeros_like(delta) if mode=='direct' else np.full_like(delta,7),atol=1e-10)
if __name__=='__main__':unittest.main()
