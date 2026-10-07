from pathlib import Path
import json, tempfile, unittest
import numpy as np
import torch
from robust_ntp_mlp import (RobustPrep,DenseNTP,NTPLinear,RobustNTPModel,
                           DEFAULTS,parameter_groups,rate_value,loss_value,fit_predict)
from model_common import threads
ROOT=Path(__file__).resolve().parent

def fixture():
    rng=np.random.default_rng(28);x=rng.normal(size=(48,22));x[:,21]=rng.choice([10,30],48)
    y=np.c_[500+20*x[:,2],120+12*np.sin(x[:,0])+7*x[:,1]];p=y-np.c_[2*x[:,3],2*x[:,4]]
    return x,y,p,[f'field_{i}' for i in range(21)]+['spout_no']

class Contracts(unittest.TestCase):
    def setUp(self): threads();self.x,self.y,self.p,self.names=fixture()
    def fit(self,c=None,sel=None,fixed=None,q=None):
        return fit_predict({'max_epochs':8,**(c or {})},self.x[:32],self.y[:32],self.p[:32],
          self.x[32:] if q is None else q,self.p[32:] if q is None else np.tile(self.p[32],(len(q),1)),
          self.names,19,selection_y=self.y[32:] if sel is None and fixed is None else sel,selected_settings=fixed)
    def test_robust_scope_nominal_and_constant(self):
        x=self.x.copy();x[:,5]=4; x[0,0]=np.nan
        prep=RobustPrep(x[:32],self.names);q=x[32:].copy();q[0,5]=1e8;q[1,21]=90;q[2,21]=np.nan
        z=prep.transform(q);self.assertTrue(np.isfinite(z).all());self.assertTrue((np.abs(z[:,:21])<=3.000001).all())
        self.assertTrue((z[:,5]==0).all());self.assertEqual(z[1,-1],1);self.assertEqual(z[2,-1],1)
        self.assertTrue((z[:,21:].sum(1)==1).all())
        original=prep.center.copy();prep.transform(np.r_[q,self.x*100]);np.testing.assert_array_equal(prep.center,original)
        self.assertFalse(np.array_equal(RobustPrep(self.x[:32],self.names).center,RobustPrep(self.x[16:],self.names).center))
    def test_exact_ntp_and_zero_head(self):
        torch.manual_seed(2);layer=NTPLinear(4,2);q=torch.randn(5,4)
        torch.testing.assert_close(layer(q),q@layer.weight/2+layer.bias)
        net=DenseNTP(24,DEFAULTS);self.assertTrue(torch.equal(net(torch.randn(9,24)),torch.zeros(9)))
        self.assertEqual(len(net.blocks),3);self.assertEqual(net.blocks[1].weight.shape,(256,256))
    def test_optimizer_groups_horizon_and_real_learning(self):
        r=self.fit();net=r['model'].net
        groups=parameter_groups(net);self.assertEqual([g['role'] for g in groups],['input_scale','ntp_weights','biases'])
        ids=[id(p) for g in groups for p in g['params']];self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(set(ids),set(id(p) for p in net.parameters()))
        self.assertTrue(any(t.get('base_lr_last',0)>0 for t in r['curves']))
        self.assertFalse(torch.equal(net.head.weight,torch.zeros_like(net.head.weight)))
        self.assertFalse(torch.equal(net.scale,torch.ones_like(net.scale)))
        self.assertEqual(rate_value(1,0,4,DEFAULTS),0.)
        self.assertAlmostEqual(rate_value(65,0,4,DEFAULTS),.07*(.5-.5*np.cos(2*np.pi*np.log2(1+15*.25))))
        fixed=self.fit(fixed=r['selected_settings']);self.assertEqual(fixed['curves'][-1]['fixed_schedule_horizon'],8)
        if len(fixed['curves'])>1:self.assertEqual(fixed['curves'][1]['base_lr_first'],r['curves'][1]['base_lr_first'])
    def test_identical_capacity_initialized_mechanism_controls(self):
        models=[]
        for c in ({},{'learned_scale':False},{'smooth_clip':False},{'objective':'physical_l1'}):
            torch.manual_seed(7);models.append(DenseNTP(24,{**DEFAULTS,**c}))
        for m in models[1:]:
            for k,v in models[0].state_dict().items():torch.testing.assert_close(v,m.state_dict()[k],rtol=0,atol=0)
        self.assertFalse(models[1].scale.requires_grad)
        self.assertTrue(all(p.requires_grad for p in models[0].parameters()))
        a=RobustPrep(self.x,self.names,True).transform(self.x);b=RobustPrep(self.x,self.names,False).transform(self.x)
        self.assertFalse(np.array_equal(a[:,:21],b[:,:21]));np.testing.assert_array_equal(a[:,21:],b[:,21:])
    def test_physical_l1_is_actual_error_and_gradient(self):
        c={**DEFAULTS,'objective':'physical_l1'};torch.manual_seed(3)
        prep=RobustPrep(self.x,self.names);m=RobustNTPModel(c,prep,np.log(120),.2,DenseNTP(prep.output_dim,c))
        z=torch.tensor([.2,-.4],requires_grad=True);y=torch.tensor([115.,135.]);pt=torch.tensor([120.,120.])
        loss=loss_value(m,z,torch.zeros(2),y,pt)
        exact=(torch.exp(m.center+m.scale*z)-y).abs().mean()/.2
        torch.testing.assert_close(loss,exact);loss.backward();self.assertTrue(torch.isfinite(z.grad).all());self.assertTrue((z.grad.abs()>0).all())
    def test_query_inner_label_refit_and_reload(self):
        a=self.fit();b=self.fit(sel=self.y[32:]*np.array([1.,1.3]))
        for ca,cb in zip(a['curves'],b['curves']):
            self.assertEqual({k:v for k,v in ca.items() if k!='selection_time_mae'}, {k:v for k,v in cb.items() if k!='selection_time_mae'})
        f=self.fit(fixed=a['selected_settings']);g=self.fit(fixed=a['selected_settings'],q=self.x[32:]*20)
        for k,v in f['model'].net.state_dict().items():torch.testing.assert_close(v,g['model'].net.state_dict()[k],rtol=0,atol=0)
        self.assertEqual(f['curves'],g['curves'])
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            path=Path(temp)/'model.pt';f['model'].save(path);m=RobustNTPModel.load(path)
            np.testing.assert_array_equal(m.predict(self.x[32:],self.p[32:]),f['prediction'])
        np.testing.assert_array_equal(f['prediction'][:,0],self.p[32:,0])
    def test_residual_zero_and_fail_closed(self):
        c=dict(origin='residual',link='physical',objective='physical_l1')
        s={**DEFAULTS,**c,'max_epochs':8,'epochs':0}
        r=self.fit(c,fixed=s);np.testing.assert_array_equal(r['prediction'],self.p[32:])
        for bad in ({'width':32},{'max_epochs':257},{'origin':'residual'},{'objective':'unknown'},{'base_lr':.01}):
            with self.assertRaises(ValueError):self.fit(bad)
        with self.assertRaises(ValueError):self.fit(fixed={**s,'max_epochs':6})
        def cancel():raise RuntimeError('cancel')
        with self.assertRaises(RuntimeError):fit_predict({'max_epochs':2},self.x,self.y,self.p,self.x[:2],self.p[:2],self.names,1,selection_y=self.y[:2],callback=cancel)

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    if not result.wasSuccessful():raise SystemExit(1)
    from controller import save
    v=json.loads((ROOT/'TEST_REPORT.json').read_text('utf8'))
    old=v.get('robust_ntp_mlp_tests',{}).get('passed',0)
    v['tests_passed']+=result.testsRun-old
    v['robust_ntp_mlp_tests']=dict(passed=result.testsRun,failed=0)
    save(ROOT/'TEST_REPORT.json',v)
