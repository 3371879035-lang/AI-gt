"""Mechanism and scope tests, not competition accuracy evidence."""
import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from sequential_field_attention_v2 import (DEFAULTS,sparsemax,GhostBN,SequentialNet,
    whole_field_mask,fit_predict,objective)
from projection_ridge_response import TIME_FIELDS
from model_common import threads

NAMES=[n for n in TIME_FIELDS if n!='spout_no']+['other_'+str(i) for i in range(12)]+['spout_no']

def data(n=64):
    rng=np.random.default_rng(89);x=rng.normal(size=(n,22));x[:,-1]=np.arange(n)%3
    y=np.c_[500+30*x[:,0]+10*x[:,1]*x[:,2],125+8*x[:,3]+4*x[:,4]*x[:,5]]
    p=y+np.c_[rng.normal(0,3,n),rng.normal(0,1,n)]
    return x,y,p

def run(c=None,epochs=3,inputs=None,targets=None,parent=None,query=None,qp=None,labels=None,seed=57):
    x,y,p=data();x=x if inputs is None else inputs;y=y if targets is None else targets;p=p if parent is None else parent
    q=x[:9] if query is None else query;qparent=p[:len(q)] if qp is None else qp
    cfg={'decision_width':8,'attention_width':8,'steps':3,'max_epochs':epochs,'patience':3,'virtual_batch_size':16}
    cfg.update(c or {})
    return fit_predict(cfg,x,y,p,q,qparent,NAMES,seed,selection_y=labels,
        selected_settings=None if labels is not None else {'epochs':epochs})

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):threads()
    def test_sparsemax_projection_support_shift_and_analytic_gradients(self):
        z=torch.tensor([[3.,1.,0.],[.2,.3,.4]],dtype=torch.double,requires_grad=True)
        got=sparsemax(z);expected=np.array([[1,0,0],[.2333333333333333,.3333333333333333,.4333333333333333]])
        np.testing.assert_allclose(got.detach(),expected,rtol=0,atol=1e-14)
        torch.testing.assert_close(sparsemax(z+7),got)
        self.assertTrue(torch.autograd.gradcheck(sparsemax,(z,),eps=1e-6,atol=1e-5))
        w=torch.tensor([[.5,.8,.9],[.1,.6,.3]],dtype=torch.double)
        grad=torch.autograd.grad((got*w).sum(),z)[0]
        np.testing.assert_allclose(grad[1],[ -.2333333333333333,.2666666666666667,-.0333333333333333],atol=1e-14)
    def test_whole_nominal_mask_no_direct_response_bypass(self):
        x=torch.arange(24,dtype=torch.double)[None];m=torch.ones(1,22,dtype=torch.double);m[:,21]=0
        out=whole_field_mask(x,m,21)
        torch.testing.assert_close(out[:,:21],x[:,:21]);self.assertEqual(float(out[:,21:].abs().sum()),0)
        m[:,0]=0;self.assertEqual(float(whole_field_mask(x,m,21)[0,0]),0)
        with self.assertRaises(ValueError):whole_field_mask(x,m[:,:21],21)
    def test_true_sequential_prior_mask_and_GLU_gradients(self):
        c={**DEFAULTS,'decision_width':8,'attention_width':8,'steps':3,'field_schema':'all'}
        torch.manual_seed(18);a=SequentialNet(24,21,c);initial=copy.deepcopy(a.state_dict())
        torch.manual_seed(18);b=SequentialNet(24,21,{**c,'reuse_prior':False})
        for k in initial:torch.testing.assert_close(initial[k],b.state_dict()[k],rtol=0,atol=0)
        x=torch.randn(64,24);a.eval();b.eval();v,m,prior=a(x);_,mb,pb=b(x)
        torch.testing.assert_close(prior[:,1],c['gamma']-m[:,0])
        torch.testing.assert_close(prior[:,2],(c['gamma']-m[:,0])*(c['gamma']-m[:,1]))
        self.assertGreater(float(m.std(0).mean()),0)
        self.assertGreater(float((m[:,1:]-mb[:,1:]).abs().mean()),0)
        self.assertTrue(bool((m==0).any()));torch.testing.assert_close(m.sum(-1),torch.ones(64,3))
        loss=(v-torch.linspace(-1,1,64)).square().mean();loss.backward()
        for group in [a.shared,a.independent[0],a.independent[-1],a.attentive]:
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in group.parameters() if p.grad is not None),0)
        self.assertGreater(float(a.head.weight.grad.abs().sum()),0)
        opt=torch.optim.Adam(a.parameters(),lr=.01);opt.step()
        self.assertFalse(torch.equal(a.shared[0].weight,initial['shared.0.weight']))
    def test_GhostBN_fit_updates_singleton_and_query_freeze(self):
        n=GhostBN(3,4);x=torch.arange(21,dtype=torch.float32).reshape(7,3)
        n.train();n(x);self.assertEqual(int(n.bn.num_batches_tracked),2)
        self.assertGreater(float(n.bn.running_mean.abs().sum()),0)
        n(torch.ones(1,3));self.assertEqual(int(n.bn.num_batches_tracked),2)
        n.eval();state=copy.deepcopy(n.state_dict());a=n(x);b=torch.cat([n(q[None]) for q in x])
        torch.testing.assert_close(a,b)
        for k,v in state.items():torch.testing.assert_close(v,n.state_dict()[k],rtol=0,atol=0)
    def test_exact_physical_L1_and_mask_entropy_gradient(self):
        x,y,p=data();a=run(epochs=0)['model'];a.net.eval();tx=torch.from_numpy(a.transformed(x[:17]))
        truth=torch.tensor(y[:17,1],dtype=torch.float32);pt=torch.tensor(p[:17,1],dtype=torch.float32)
        loss,note=objective(a,tx,truth,pt);g=torch.autograd.grad(loss,a.net.head.weight,retain_graph=True)[0]
        t,m,_=a.net(tx);manual=(a.physical(t,pt)-truth).abs().mean()/a.physical_scale
        manual+=a.config['entropy_cost']*(-m*m.clamp_min(1e-8).log()).sum(-1).mean()
        self.assertAlmostEqual(float(loss.detach()),float(manual.detach()),places=7)
        torch.testing.assert_close(g,torch.autograd.grad(manual,a.net.head.weight)[0])
    def test_scope_refit_other_labels_direct_parent_nominal_and_reload(self):
        x,y,p=data();a=run();b=run(parent=p+np.array([0.,50.]))
        np.testing.assert_array_equal(a['prediction'][:,1],b['prediction'][:,1])
        yy=y.copy();yy[:,0]+=400;np.testing.assert_array_equal(run(targets=yy)['prediction'][:,1],a['prediction'][:,1])
        np.testing.assert_array_equal(a['prediction'][:,0],p[:9,0]);self.assertTrue((a['prediction']>0).all())
        q=np.r_[x[:9],x[18:25]+7];qp=np.r_[p[:9],p[18:25]]
        other=run(query=q,qp=qp)
        np.testing.assert_allclose(other['prediction'][:9,1],a['prediction'][:,1],rtol=2e-7,atol=2e-5)
        for k,v in a['model'].net.state_dict().items():torch.testing.assert_close(v,other['model'].net.state_dict()[k],rtol=0,atol=0)
        renamed=x.copy();renamed[:,-1]=11+10*x[:,-1]
        np.testing.assert_array_equal(run(inputs=renamed)['prediction'],a['prediction'])
        changed=run(inputs=x+np.array([10.]+[0.]*21));self.assertNotEqual(changed['model'].prep.center[0],a['model'].prep.center[0])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'m.pt';a['model'].save(path);loaded=a['model'].__class__.load(path)
            np.testing.assert_array_equal(loaded.predict(x[:9],p[:9]),a['prediction'])
    def test_inner_checkpoint_target_scope_and_fixed_refit(self):
        x,y,p=data();a=run(labels=y[:9]);epoch=a['selected_settings']['epochs']
        row=next(q for q in a['curves'] if q['epoch']==epoch)
        self.assertAlmostEqual(row['selection_target_MAE'],np.abs(a['prediction'][:,1]-y[:9,1]).mean())
        b=run(labels=y[:9]+np.array([0.,25.]))
        self.assertEqual(a['curves'][0]['sequential_attention'],b['curves'][0]['sequential_attention'])
        cfg={k:a['selected_settings'][k] for k in DEFAULTS}
        refit=fit_predict(cfg,x+np.array([11.]+[0.]*21),y,p,x[:9],p[:9],NAMES,57,selected_settings=a['selected_settings'])
        self.assertNotEqual(refit['model'].prep.center[0],a['model'].prep.center[0])
        c={'target':'iron','field_schema':'all'};iron=run(c,labels=y[:9]);e=iron['selected_settings']['epochs']
        self.assertAlmostEqual(iron['curves'][e]['selection_target_MAE'],np.abs(iron['prediction'][:,0]-y[:9,0]).mean())
        np.testing.assert_array_equal(iron['prediction'][:,1],p[:9,1])
        yy=y.copy();yy[:,1]+=500;np.testing.assert_array_equal(run(c,targets=yy)['prediction'][:,0],run(c)['prediction'][:,0])
    def test_open_dense_controls_identity_and_budget_cancel(self):
        x,y,p=data();base=run(epochs=0)
        for mode in ['dense','open']:
            control=run({'mask':mode},epochs=0)
            for (k,v),(kk,vv) in zip(base['model'].net.named_parameters(),control['model'].net.named_parameters()):
                self.assertEqual(k,kk);torch.testing.assert_close(v,vv,rtol=0,atol=0)
            _,m,_=control['model'].net(torch.from_numpy(control['model'].transformed(x)))
            self.assertTrue(bool((m>0).all()))
        identity=run({'origin':'residual'},labels=p[:9],epochs=0)
        self.assertFalse(identity['selected_settings']['enabled']);np.testing.assert_array_equal(identity['prediction'],p[:9])
        for bad in [{'mask':'invalid'},{'target':'iron'},{'query_teacher':True},{'steps':0},{'gamma':float('nan')}]:
            with self.assertRaises(ValueError):run(bad)
        with self.assertRaises(ValueError):run(epochs=301)
        def stop():raise RuntimeError('cancel')
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            fit_predict({},x,y,p,x[:9],p[:9],NAMES,57,selected_settings={'epochs':1},callback=stop)

    def test_shared_FC_stage_local_BN_and_aggregated_gradients(self):
        c={**DEFAULTS,'decision_width':8,'attention_width':8,'steps':3}
        torch.manual_seed(22);net=SequentialNet(12,9,c)
        norms=[m for m in net.modules() if isinstance(m,GhostBN)]
        self.assertEqual(len(norms),4*4+3)
        self.assertEqual(len({id(m.bn) for m in norms}),len(norms))
        self.assertEqual(len({id(m.bn.running_mean) for m in norms}),len(norms))
        self.assertEqual(len(net.shared),2)
        self.assertEqual(len(list(net.parameters())),len({id(p) for p in net.parameters()}))
        tx=torch.randn(64,12);net.train();net(tx)[0].square().mean().backward()
        self.assertGreater(float(net.shared[0].weight.grad.abs().sum()),0)
        for stage in net.stage_norms:
            self.assertGreater(float(stage[0].bn.weight.grad.abs().sum()),0)
        self.assertTrue(all(int(m.bn.num_batches_tracked)==2 for m in norms))
    def test_precise_population_statistics_exact_and_same_evaluation_function(self):
        norm=GhostBN(3,4);x=torch.arange(33,dtype=torch.float32).reshape(11,3)
        norm.eval();norm.calibrating=True;got=norm(x);norm.calibrating=False
        torch.testing.assert_close(norm.bn.running_mean,x.mean(0),rtol=0,atol=0)
        torch.testing.assert_close(norm.bn.running_var,x.var(0,unbiased=False),rtol=0,atol=0)
        torch.testing.assert_close(got,norm(x),rtol=0,atol=0)
        manual=(x-x.mean(0))/torch.sqrt(x.var(0,unbiased=False)+norm.bn.eps)
        torch.testing.assert_close(got,manual)
        self.assertEqual(int(norm.precise_updates),1)
        c={**DEFAULTS,'decision_width':8,'attention_width':8,'steps':3}
        net=SequentialNet(12,9,c);tx=torch.randn(64,12)
        net.train();net(tx);net.calibrate_fit(tx);state=copy.deepcopy(net.state_dict())
        self.assertTrue(all(int(m.precise_updates)==1 for m in net.modules() if isinstance(m,GhostBN)))
        net(tx);net(tx+100)
        for k,v in state.items():torch.testing.assert_close(v,net.state_dict()[k],rtol=0,atol=0)
    def test_precise_vs_EMA_control_and_fit_label_free_calibration(self):
        x,y,p=data();a=run(epochs=2);b=run({'precise_BN':False},epochs=2)
        self.assertTrue(all(int(m.precise_updates)==3 for m in a['model'].net.modules() if isinstance(m,GhostBN)))
        self.assertTrue(all(int(m.precise_updates)==0 for m in b['model'].net.modules() if isinstance(m,GhostBN)))
        self.assertFalse(np.array_equal(a['prediction'][:,1],b['prediction'][:,1]))
        before=copy.deepcopy(a['model'].net.state_dict())
        a['model'].net.calibrate_fit(torch.from_numpy(a['model'].transformed(x)))
        for k,v in before.items():
            if not k.endswith('precise_updates'):torch.testing.assert_close(v,a['model'].net.state_dict()[k],rtol=0,atol=0)
        self.assertTrue(all(not m.calibrating for m in a['model'].net.modules() if isinstance(m,GhostBN)))
        with self.assertRaises(ValueError):run({'precise_BN':1})

if __name__=='__main__':unittest.main()
