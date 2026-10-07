import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from model_common import Preprocessor,threads
from test_distribution_forest import NAMES,data
from variational_representation import DEFAULTS,CompressionNet,CompressionModel,gaussian_kl,fit_predict

def run(config=None,labels=None,epochs=4,query=None):
    x,y,p=data(36);q=x[:7].copy() if query is None else query
    c={**DEFAULTS,'width':24,'attention_width':12,'latent':4,'max_epochs':4,'patience':8,**(config or {})}
    return fit_predict(c,x,y,p,q,p[:len(q)],NAMES,72,selection_y=labels,
        selected_settings=None if labels is not None else {**c,'epochs':epochs})

class Contracts(unittest.TestCase):
    def test_exact_gaussian_KL_and_reparameterization_learning(self):
        threads();mu=torch.tensor([[1.,2.]],requires_grad=True);lv=torch.tensor([[0.,np.log(2)]],requires_grad=True)
        expected=.25*(1+4+2-1-np.log(2))
        self.assertAlmostEqual(float(gaussian_kl(mu,lv).detach()),expected,places=7)
        gaussian_kl(mu,lv).sum().backward();self.assertGreater(float(mu.grad.abs().sum()),0)
        x,y,p=data(36);prep=Preprocessor(x,NAMES,4);tx=torch.from_numpy(prep.transform(x))
        torch.manual_seed(18);net=CompressionNet(prep.output_dim,{**DEFAULTS,'latent':4,'width':24})
        truth=torch.tensor((y-np.median(y,0))/y.std(0),dtype=torch.float32)
        loss,stats=net.fit_loss(tx,truth,torch.ones(2));loss.backward()
        self.assertGreater(float(net.posterior.weight.grad[4:].abs().sum()),1e-6)
        self.assertGreater(stats['posterior_variance'],0)
        self.assertTrue(all(np.isfinite(v) for v in stats.values()))

    def test_initialized_control_and_stochastic_vs_deterministic_loss(self):
        threads();c={**DEFAULTS,'latent':4,'width':24};torch.manual_seed(7);net=CompressionNet(24,c)
        torch.manual_seed(7);control=CompressionNet(24,{**c,'stochastic':False})
        for k,v in net.state_dict().items():torch.testing.assert_close(v,control.state_dict()[k],rtol=0,atol=0)
        x=torch.randn(9,24);truth=torch.randn(9,2);w=torch.ones(2)
        loss,_=net.fit_loss(x,truth,w);base,_=control.fit_loss(x,truth,w)
        self.assertGreater(float((loss-base).abs().detach()),1e-5)
        net.eval();p,_=net(x);q,_=net(x);torch.testing.assert_close(p,q,rtol=0,atol=0)

    def test_joint_state_energy_descent_and_Attention_gradients(self):
        threads();x,y,p=data(36);prep=Preprocessor(x,NAMES,4);tx=torch.from_numpy(prep.transform(x))
        c={**DEFAULTS,'backbone':'attention','attention_width':12,'latent':4,'use_pc':True}
        torch.manual_seed(7);net=CompressionNet(prep.output_dim,c)
        pred,trace=net(tx,training_graph=True)
        self.assertGreater(float(sum(trace['latent_motion']).sum().detach()),1e-6)
        self.assertGreater(float(sum(trace['target_motion']).sum().detach()),1e-6)
        e=torch.stack(trace['energy']).detach().numpy()
        self.assertTrue(np.all(np.diff(e,axis=0)<=2e-7))
        truth=torch.tensor((y-np.median(y,0))/y.std(0),dtype=torch.float32)
        loss,_=net.fit_loss(tx,truth,torch.ones(2));loss.backward()
        for par in (net.blocks[0].qkv.weight,net.posterior.weight,net.inverse[0].weight):
            self.assertTrue(bool(torch.isfinite(par.grad).all()))
            self.assertGreater(float(par.grad.abs().sum()),1e-7)

    def test_query_population_and_parent_do_not_enter_independent_model(self):
        x,y,p=data(36);r=run();model=r['model'];q=x[:7].copy();alter=q.copy();alter[3:]=1e8
        np.testing.assert_array_equal(model.predict(q)[:3],model.predict(alter)[:3])
        np.testing.assert_array_equal(model.predict(q,p[:7]),model.predict(q,p[:7]+500))
        r2=run(query=alter)
        for k,v in model.net.state_dict().items():torch.testing.assert_close(v,r2['model'].net.state_dict()[k],rtol=0,atol=0)
        self.assertFalse(r['selected_settings']['parent_used'])

    def test_inner_labels_only_checkpoint_and_current_fit_refit_stats(self):
        x,y,p=data(36);a=run(labels=y[:7]);b=run(labels=y[:7]+50)
        self.assertEqual([v['training_objective'] for v in a['curves']],
                         [v['training_objective'] for v in b['curves']])
        cfg={**DEFAULTS,'width':24,'latent':4}
        shifted=x+2;shifted[:,-1]=x[:,-1]
        r=fit_predict(cfg,shifted,y+10,p,x[:7],p[:7],NAMES,72,
            selected_settings={**cfg,'epochs':2})
        np.testing.assert_allclose(r['model'].prep.center,np.median(shifted,0))
        np.testing.assert_array_equal(r['model'].yc,np.median(y+10,0))

    def test_deterministic_reload_and_PC_K0_K1_K3(self):
        r=run({'backbone':'attention','use_pc':True},epochs=2);m=r['model'];x,y,p=data(36)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'v.pt';m.save(path);loaded=CompressionModel.load(path)
            for k in (0,1,3):
                aa,e=m.predict_with_steps(x[:7],steps=k,diagnostics=True)
                bb,be=loaded.predict_with_steps(x[:7],steps=k,diagnostics=True)
                np.testing.assert_array_equal(aa,bb);self.assertEqual(e,be)
            self.assertGreater(float(np.abs(m.predict_with_steps(x[:7],steps=0)[0]-m.predict(x[:7])).mean()),1e-6)

    def test_contracts_and_cancel(self):
        x,y,p=data(36)
        with self.assertRaises(ValueError):run({'target_mode':'parent_residual'})
        with self.assertRaises(ValueError):run({'unknown':True})
        def stop():raise RuntimeError('cancel')
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,72,selected_settings={'epochs':2},callback=stop)
        with self.assertRaises(ValueError):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,72,selection_y=y[:7],selected_settings={'epochs':2})

if __name__=='__main__':unittest.main()
