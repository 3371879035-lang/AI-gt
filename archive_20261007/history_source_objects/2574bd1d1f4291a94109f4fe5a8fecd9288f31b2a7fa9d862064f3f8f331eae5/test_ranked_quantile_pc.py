import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from ranked_quantile_pc import DEFAULTS,Block,QuantileNet,QuantilePCModel,fit_field_order,initial_raw,fit_predict
from model_common import Preprocessor,threads

NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp',
 'coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff',
 'lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg',
 'air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
ROOT=Path(__file__).resolve().parent
def fixture():
    r=np.random.default_rng(54);x=r.normal(size=(80,22));x[:,-1]=r.choice([2,7],len(x))
    y=np.c_[550+10*x[:,16],130+14*x[:,11]-9*x[:,15]+2*x[:,4]*x[:,5]]
    p=y.copy();p[:,1]=130+12*x[:,11]-7*x[:,15]
    return x,y,p

class Contracts(unittest.TestCase):
    def setUp(self):threads();self.x,self.y,self.p=fixture();torch.manual_seed(3)
    def fit(self,c=None,**kw):
        return fit_predict(c or dict(max_epochs=3),self.x[:56],self.y[:56],self.p[:56],self.x[56:],self.p[56:],NAMES,12,**kw)
    def net(self,mask=True,steps=3):
        prep=Preprocessor(self.x[:56],NAMES,4);c={**DEFAULTS,'mask':mask,'steps':steps,
            'initial_raw':initial_raw((self.y[:56,1]-130)/20),'field_order':list(range(22))}
        return QuantileNet(prep.output_dim,c),torch.from_numpy(prep.transform(self.x[:56])),prep
    def test_feature_mask_blocks_lower_rank_mix_and_full_control_changes_earlier_token(self):
        c={**DEFAULTS,'dropout':0.};torch.manual_seed(53);masked=Block(c);torch.manual_seed(53);full=Block({**c,'mask':False})
        for k,v in masked.state_dict().items():torch.testing.assert_close(v,full.state_dict()[k],rtol=0,atol=0)
        x=torch.randn(5,22,32);perturbed=x.clone();perturbed[:,-1]=torch.randn(5,32)*8
        np.testing.assert_array_equal(masked(x).detach().numpy()[:,:-1],masked(perturbed).detach().numpy()[:,:-1])
        self.assertGreater(float((full(x)[:,0]-full(perturbed)[:,0]).abs().sum().detach()),1e-6)
    def test_information_order_is_supervised_fit_only_and_nominal_grouped(self):
        prep=Preprocessor(self.x[:56],NAMES,4)
        order,scores=fit_field_order(prep,self.x[:56],self.y[:56,1],'mutual_information',12)
        self.assertEqual(sorted(order),list(range(22)))
        self.assertIn(11,order[:3]);self.assertTrue(np.isfinite(scores).all())
        reverse,other=fit_field_order(prep,self.x[:56],self.x[:56,0],'mutual_information',12)
        self.assertEqual(reverse[0],0);self.assertNotEqual(order,reverse)
        canonical,zeros=fit_field_order(prep,self.x[:56],self.y[:56,1],'canonical',12)
        self.assertEqual(canonical,list(range(22)));self.assertEqual(zeros,[0.]*22)
        tx=prep.transform(self.x[:56]);self.assertEqual(tx[:,105:].shape[1],3)
        np.testing.assert_array_equal(tx[:,105:].sum(1),np.ones(56))
    def test_actual_joint_partial_jacobian_and_both_state_motion(self):
        net,tx,_=self.net();net.eval()
        with torch.no_grad():net.head.weight.normal_(std=.1);net.decoder_head.weight.normal_(std=.1)
        anchor=net.representation(tx).detach();z=anchor.clone().requires_grad_();q=net(tx,steps=0)[0].detach().requires_grad_()
        energy=net.energy(z,q,anchor);az,aq=torch.autograd.grad(energy.sum(),(z,q))
        gz,gq=net.partial_gradients(z,q,anchor)
        torch.testing.assert_close(gz,az,rtol=1e-5,atol=1e-6);torch.testing.assert_close(gq,aq,rtol=1e-5,atol=1e-6)
        result,trace=net(tx,steps=3)
        self.assertGreater(float(sum(trace['latent_motion']).detach()),0)
        self.assertGreater(float(sum(trace['quantile_motion']).detach()),0)
        self.assertTrue(all(torch.all(b<=a+2e-8) for a,b in zip(trace['energy'],trace['energy'][1:])))
        self.assertGreater(float(result.diff(dim=1).min().detach()),0)
        result[:,4].square().mean().backward()
        self.assertGreater(float(net.blocks[0].qkv.weight.grad.abs().sum()),0)
        self.assertGreater(float(net.maps[0].gate.weight.grad.abs().sum()),0)
    def test_initialized_mask_and_noinference_control_capacity_identical(self):
        torch.manual_seed(17);a,tx,_=self.net()
        torch.manual_seed(17);b,_,_=self.net(mask=False)
        torch.manual_seed(17);c,_,_=self.net(steps=0)
        for k,v in a.state_dict().items():
            torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
            torch.testing.assert_close(v,c.state_dict()[k],rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
    def test_query_population_and_inner_labels_do_not_fit_field_order_or_trajectory(self):
        c=dict(max_epochs=3);s={**DEFAULTS,**c,'epochs':3};a=self.fit(c,selected_settings=s)
        q=np.r_[self.x[56:],np.full((4,22),1e5)];p=np.r_[self.p[56:],self.p[:4]]
        b=fit_predict(c,self.x[:56],self.y[:56],self.p[:56],q,p,NAMES,12,selected_settings=s)
        for k,v in a['model'].net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
        self.assertEqual(a['model'].config['field_order'],b['model'].config['field_order'])
        z=self.fit(c,selection_y=self.y[56:]);w=self.fit(c,selection_y=self.y[56:]+[0,20])
        self.assertEqual([r['fit_time_mae'] for r in z['curves']],[r['fit_time_mae'] for r in w['curves']])
        self.assertEqual(z['curves'][0]['fit_field_information'],w['curves'][0]['fit_field_information'])
    def test_currentfit_refit_residualzero_exactparent_and_samecheckpoint_reload(self):
        c=dict(max_epochs=3);s=self.fit(c,selection_y=self.y[56:])['selected_settings']
        refit=fit_predict(c,self.x,self.y,self.p,self.x[:3],self.p[:3],NAMES,12,selected_settings=s)
        self.assertFalse(np.array_equal(refit['model'].prep.center,Preprocessor(self.x[:56],NAMES,4).center))
        d=dict(max_epochs=3,origin='residual');zero={**DEFAULTS,**d,'epochs':0}
        v=self.fit(d,selected_settings=zero);np.testing.assert_array_equal(v['prediction'],self.p[56:])
        z=self.fit(c,selected_settings={**DEFAULTS,**c,'epochs':3})
        with tempfile.TemporaryDirectory(dir=ROOT,prefix='ranked_contract_') as td:
            path=Path(td)/'model.pt';z['model'].save(path);loaded=QuantilePCModel.load(path)
            for k in (0,1,3):
                p1,t1=z['model'].predict_with_steps(self.x[56:],self.p[56:],k,True)
                p2,t2=loaded.predict_with_steps(self.x[56:],self.p[56:],k,True)
                np.testing.assert_array_equal(p1,p2);self.assertEqual(t1,t2)
            np.testing.assert_array_equal(z['prediction'][:,0],self.p[56:,0])
    def test_bad_mechanisms_budgets_boundaries_and_callback_fail_closed(self):
        for c in [dict(max_epochs=181),dict(width=64),dict(init_scale=1),dict(ordering='query'),dict(backbone='mlp')]:
            with self.assertRaises(ValueError):self.fit(c,selection_y=self.y[56:])
        with self.assertRaises(ValueError):self.fit(selection_y=self.y[56:],selected_settings={**DEFAULTS,'epochs':1})
        def stop():raise RuntimeError('owned session cancelled')
        with self.assertRaisesRegex(RuntimeError,'owned session'):self.fit(selection_y=self.y[56:],callback=stop)

if __name__=='__main__':unittest.main()
