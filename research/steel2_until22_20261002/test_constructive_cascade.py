import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from constructive_cascade import DEFAULTS,Cascade,CascadeModel,columns,schedule,fit_predict
from model_common import Preprocessor,threads

NAMES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp',
 'coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff',
 'lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg',
 'air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
ROOT=Path(__file__).resolve().parent

def fixture():
    r=np.random.default_rng(901);x=r.normal(size=(64,22));x[:,-1]=r.choice([1,5],len(x))
    y=np.c_[520+10*x[:,16],np.exp(4.8+.2*x[:,11]-.1*x[:,15]+.05*x[:,4]*x[:,5])]
    p=y.copy();p[:,1]=np.exp(4.8+.17*x[:,11]-.07*x[:,15])
    return x,y,p

class Contracts(unittest.TestCase):
    def setUp(self):threads();self.x,self.y,self.p=fixture();torch.manual_seed(4)
    def fit(self,c=None,**kw):
        return fit_predict(c or dict(max_epochs=6,patience=10),self.x[:44],self.y[:44],self.p[:44],self.x[44:],self.p[44:],NAMES,123,**kw)
    def net(self,c=None):
        c={**DEFAULTS,**(c or {})};prep=Preprocessor(self.x[:44],NAMES,4);cols,sizes,lin=columns(prep)
        tx=torch.from_numpy(prep.transform(self.x[:44])[:,cols]);net=Cascade(len(cols),sizes,lin,c,np.zeros(len(lin)+1),123)
        return net,tx,prep
    def test_new_stage_preserves_prefix_and_warm_changes_only_newest(self):
        net,tx,_=self.net();net.active=1
        with torch.no_grad():net.modules_list[0].head.weight.fill_(.1)
        before=net(tx).detach().clone();old={k:v.clone() for k,v in net.modules_list[0].state_dict().items()}
        net.active=2;torch.testing.assert_close(net(tx),before,rtol=0,atol=0)
        with torch.no_grad():prev,h=net.prefix(tx,1)
        opt=torch.optim.Adam(net.modules_list[1].parameters(),lr=.02)
        targets=torch.sin(tx[:,0])+.7
        first=None
        for _ in range(8):
            net.zero_grad(set_to_none=True);delta,_=net.modules_list[1](tx,h)
            loss=torch.nn.functional.smooth_l1_loss(delta,targets,beta=.1)
            if first is None:first=float(loss.detach())
            loss.backward();opt.step()
        self.assertLess(float(loss.detach()),first)
        for k,v in old.items():torch.testing.assert_close(v,net.modules_list[0].state_dict()[k],rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for p in net.modules_list[0].parameters()))
        self.assertIsNone(net.base.grad)
        self.assertGreater(float(net.modules_list[1].body[0].weight.grad.abs().sum()),0)
    def test_joint_gradients_and_exact_flat_capacity_control(self):
        net,tx,_=self.net();flat,_,_=self.net(dict(training='flat'))
        for k,v in net.state_dict().items():torch.testing.assert_close(v,flat.state_dict()[k],rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in net.parameters()),sum(p.numel() for p in flat.parameters()))
        net.active=6;torch.testing.assert_close(net(tx),flat(tx),rtol=0,atol=0)
        with torch.no_grad():
            for m in net.modules_list:m.head.weight.fill_(.05)
        (net(tx)-torch.sin(tx[:,0])).square().mean().backward()
        for i in [0,5]:self.assertGreater(float(net.modules_list[i].body[0].weight.grad.abs().sum()),0)
        self.assertGreater(float(net.base.grad.abs().sum()),0)
    def test_physical_link_loss_and_attention_actual_gradients(self):
        net,tx,prep=self.net(dict(backbone='attention'));net.active=1
        with torch.no_grad():net.modules_list[0].head.weight.fill_(.07)
        m=CascadeModel({**DEFAULTS,'backbone':'attention'},prep,4.8,.2,net,123)
        v=torch.tensor([.2,-.1],requires_grad=True);pr=m.physical(v,torch.zeros(2));pr.sum().backward()
        torch.testing.assert_close(v.grad,.2*pr.detach())
        error=pr.detach()-torch.tensor([150.,90.]);q=error.clone().requires_grad_()
        (torch.sqrt(q.square()+1)-1).sum().backward();torch.testing.assert_close(q.grad,error/torch.sqrt(error.square()+1))
        loss=(m.physical(net(tx),torch.zeros(len(tx)))-torch.tensor(self.y[:44,1],dtype=torch.float32)).square().mean();loss.backward()
        self.assertTrue(torch.isfinite(net.modules_list[0].att.in_proj_weight.grad).all())
        self.assertGreater(float(net.modules_list[0].att.in_proj_weight.grad.abs().sum()),0)
    def test_query_population_isolation_schema_and_exact_reload(self):
        c=dict(max_epochs=6,patience=10);s={**DEFAULTS,**c,'epochs':6}
        a=self.fit(c,selected_settings=s)
        q=self.x[44:].copy();q[:,16]=1e6;q[:,0]=-1e6
        np.testing.assert_array_equal(a['model'].predict(q,self.p[44:]),a['prediction'])
        extended=np.r_[self.x[44:],np.full((3,22),1e5)]
        b=fit_predict(c,self.x[:44],self.y[:44],self.p[:44],extended,np.r_[self.p[44:],self.p[:3]],NAMES,123,selected_settings=s)
        for k,v in a['model'].net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
        np.testing.assert_array_equal(a['prediction'][:,0],self.p[44:,0])
        with tempfile.TemporaryDirectory(dir=ROOT,prefix='cascade_contract_') as td:
            path=Path(td)/'model.pt';self.assertTrue(path.resolve().is_relative_to(ROOT));a['model'].save(path)
            np.testing.assert_array_equal(CascadeModel.load(path).predict(self.x[44:],self.p[44:]),a['prediction'])
    def test_inner_truth_only_selects_checkpoint_and_budget_fails_closed(self):
        a=self.fit(selection_y=self.y[44:]);b=self.fit(selection_y=self.y[44:]+np.array([0,35]))
        self.assertEqual([q['fit_time_mae'] for q in a['curves']],[q['fit_time_mae'] for q in b['curves']])
        for c in [dict(max_epochs=145),dict(stages=7),dict(origin='residual',link='log')]:
            with self.assertRaises(ValueError):self.fit(c,selection_y=self.y[44:])
        with self.assertRaises(ValueError):self.fit(selection_y=self.y[44:],selected_settings={**DEFAULTS,'epochs':1})
        with self.assertRaises(ValueError):self.fit(selected_settings={**DEFAULTS,'max_epochs':6,'patience':10,'epochs':7})
    def test_refit_rebuilds_start_stats_and_residual_zero_is_parent(self):
        c=dict(max_epochs=6,patience=10);a=self.fit(c,selection_y=self.y[44:])
        b=fit_predict(c,self.x,self.y,self.p,self.x[:2],self.p[:2],NAMES,123,selected_settings=a['selected_settings'])
        self.assertNotEqual(a['model'].center,b['model'].center)
        self.assertFalse(np.array_equal(a['model'].prep.center,b['model'].prep.center))
        d=dict(c,origin='residual',link='physical');zero={**DEFAULTS,**d,'epochs':0}
        r=self.fit(d,selected_settings=zero);np.testing.assert_array_equal(r['prediction'],self.p[44:])
        p=self.p[44:].copy();p[:,1]+=2
        np.testing.assert_allclose(r['model'].predict(self.x[44:],p)[:,1],r['prediction'][:,1]+2,atol=1e-6)
    def test_partial_refit_stage_schedule_and_owned_cancel(self):
        c=dict(max_epochs=30,patience=36);s={**DEFAULTS,**c,'epochs':25}
        a=self.fit(c,selected_settings=s);self.assertEqual(a['model'].net.active,2)
        self.assertEqual(a['curves'][-1]['phase'],'warm');self.assertEqual(schedule(24,{**DEFAULTS,**c}),(1,'joint'))
        self.assertEqual(schedule(25,{**DEFAULTS,**c}),(2,'warm'))
        def cancel():raise RuntimeError('Owned cancellation')
        with self.assertRaisesRegex(RuntimeError,'Owned cancellation'):self.fit(selection_y=self.y[44:],callback=cancel)

if __name__=='__main__':unittest.main()
