import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from observation_clamped_pc import DEFAULTS,ObservationNet,ObservationModel,fit_predict,fit_objective
from test_conditional_median_experts import data
from test_distribution_forest import NAMES
from model_common import threads

def run(c=None,labels=None,query=None,epochs=3,targets=None,inputs=None):
    x,y,p=data();x=x if inputs is None else inputs;y=y if targets is None else targets
    c={**DEFAULTS,'width':16,'attention_width':8,'max_epochs':3,'patience':9,**(c or {})}
    q=x[:7] if query is None else query
    return fit_predict(c,x,y,p,q,p[:len(q)],NAMES,48,selection_y=labels,
        selected_settings=None if labels is not None else {**c,'epochs':epochs})

class Contracts(unittest.TestCase):
    def test_independent_state_partials_match_finite_difference(self):
        threads();torch.manual_seed(9);net=ObservationNet(9,4,DEFAULTS).double()
        z=torch.randn(2,8,dtype=torch.double,requires_grad=True)
        anchor=z.detach().clone();t=net.head(z);values=torch.randn(2,9,dtype=torch.double);mask=torch.ones_like(values)
        zz=z.clone();tt=t.clone()
        gz,gt=torch.autograd.grad(net.energy(zz,tt,anchor,values,mask).sum(),(zz,tt),create_graph=True)
        eps=1e-6;direction=torch.randn_like(z)
        finite=(net.energy(z.detach()+eps*direction,t.detach(),anchor,values,mask).sum()-
                net.energy(z.detach()-eps*direction,t.detach(),anchor,values,mask).sum())/(2*eps)
        self.assertAlmostEqual(float((gz*direction).sum().detach()),float(finite.detach()),places=7)
        torch.testing.assert_close(gt,torch.zeros_like(gt),rtol=0,atol=0)
        self.assertGreater(float(gz.abs().sum().detach()),.001)

    def test_observation_changes_state_missing_values_do_not_clamp(self):
        threads();torch.manual_seed(9);net=ObservationNet(9,4,DEFAULTS).double()
        anchor=torch.randn(3,8,dtype=torch.double);values=torch.randn(3,9,dtype=torch.double);mask=torch.ones_like(values)
        z,t,trace=net.infer(anchor,values,mask,3,False)
        self.assertTrue(all(bool((b<=a+1e-7).all()) for a,b in zip(trace['energy'],trace['energy'][1:])))
        self.assertGreater(float((z-anchor).abs().max().detach()),1e-5)
        self.assertGreater(float((t-trace['initial']).abs().max().detach()),1e-7)
        altered=values.clone();altered[:,0]+=3
        z2,t2,_=net.infer(anchor,altered,mask,3,False)
        self.assertGreater(float((z2-z).abs().max().detach()),1e-5)
        mask[:,0]=0
        a=net.infer(anchor,values,mask,3,False);b=net.infer(anchor,altered,mask,3,False)
        torch.testing.assert_close(a[0],b[0],rtol=0,atol=0);torch.testing.assert_close(a[1],b[1],rtol=0,atol=0)

    def test_actual_decoders_and_Attention_receive_supervised_gradients(self):
        for backbone in ['mlp','attention']:
            r=run({'backbone':backbone},epochs=0);m=r['model'];x,y,p=data();v,c=m.inputs(x)
            mask=torch.ones_like(v);mask[:,::3]=0
            loss,stat=fit_objective(m,v,c,torch.tensor(y[:,1],dtype=torch.float32),mask);loss.backward()
            self.assertGreater(float(m.net.measurement[0].weight.grad.abs().sum()),1e-5)
            self.assertGreater(float(m.net.head[0].weight.grad.abs().sum()),1e-5)
            self.assertGreater(float(m.net.latent.weight.grad.abs().sum()),1e-5)
            if backbone=='attention':self.assertGreater(float(m.net.blocks[0].qkv.weight.grad.abs().sum()),1e-5)
            self.assertLess(stat['observed_fit_fraction'],1)

    def test_identical_init_no_inference_control_and_fit_learning(self):
        for backbone in ['mlp','attention']:
            a=run({'backbone':backbone},epochs=0);b=run({'backbone':backbone,'use_pc':False},epochs=0)
            for k,v in a['model'].net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
            x,y,p=data();a0,_=a['model'].predict_with_steps(x[:7],p[:7],steps=0)
            np.testing.assert_array_equal(a0,b['prediction'])
            learned=run({'backbone':backbone})
            self.assertGreater(abs(learned['prediction'][:,1]-a['prediction'][:,1]).max(),.001)

    def test_query_and_parent_scope_positive_bitwise_reload(self):
        x,y,p=data();a=run();m=a['model'];q=x[:7].copy();q[3:]+=1e6
        np.testing.assert_array_equal(m.predict(q,p[:7])[:3],a['prediction'][:3])
        b=run(query=q)
        for k,v in m.net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
        alt=p[:7].copy();alt[:,1]+=100
        np.testing.assert_array_equal(m.predict(x[:7],alt)[:,1],a['prediction'][:,1])
        np.testing.assert_array_equal(a['prediction'][:,0],p[:7,0])
        self.assertTrue((a['prediction']>0).all())
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'obs.pt';m.save(path);loaded=ObservationModel.load(path)
            for k in [0,1,3]:
                aa,ae=m.predict_with_steps(x[:7],p[:7],steps=k,diagnostics=True)
                bb,be=loaded.predict_with_steps(x[:7],p[:7],steps=k,diagnostics=True)
                np.testing.assert_array_equal(aa,bb);self.assertEqual(ae,be);self.assertEqual(len(ae),k+1)

    def test_inner_labels_only_choose_epoch_fit_stats_rebuilt(self):
        x,y,p=data();a=run(labels=y[:7]);b=run(labels=y[:7]+15)
        keys=('physical_Time_L1','fit_input_reconstruction_MSE','free_state_energy','observed_fit_fraction')
        self.assertEqual([[q.get(k) for k in keys] for q in a['curves']],[[q.get(k) for k in keys] for q in b['curves']])
        changed=y.copy();changed[:,1]*=1.2;inputs=x.copy();inputs[:,0]+=2
        c=run(targets=changed,inputs=inputs)
        self.assertAlmostEqual(c['model'].center,float(np.median(np.log(changed[:,1]))))
        self.assertNotEqual(c['model'].prep.center[0],a['model'].prep.center[0])

    def test_nominal_category_and_mask_semantics(self):
        x,y,p=data();m=run(epochs=0)['model'];v,c=m.inputs(x)
        self.assertEqual(c.shape[1],4);self.assertEqual(len(m.numeric),9)
        mask=torch.ones_like(v);mask[:,0]=0;changed=v.clone();changed[:,0]+=50
        torch.testing.assert_close(m.net.encode(v,c,mask),m.net.encode(changed,c,mask),rtol=0,atol=0)
        mask[:]=1
        self.assertGreater(float((m.net.encode(v,c,mask)-m.net.encode(changed,c,mask)).abs().max().detach()),1e-5)

    def test_budget_invalid_scope_and_cancel_fail_closed(self):
        for c in [{'pc_steps':9},{'backbone':'unknown'},{'query_teacher':True},{'mask_probability':1}]:
            with self.assertRaises(ValueError):run(c)
        x,y,p=data();bad=y.copy();bad[0,1]=0
        with self.assertRaises(ValueError):run(targets=bad)
        def stop():raise RuntimeError('cancel')
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,48,selected_settings={'epochs':2},callback=stop)

if __name__=='__main__':unittest.main()
