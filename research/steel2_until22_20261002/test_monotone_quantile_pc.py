import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from model_common import Preprocessor,threads
from monotone_quantile_pc import (ordered_quantiles,pinball,initial_raw,QuantileNet,
    QuantilePCModel,DEFAULTS,TAU,fit_predict)
from test_distribution_forest import NAMES

def data(n=32):
    rng=np.random.default_rng(34);x=rng.normal(size=(n,22));x[:,-1]=np.arange(n)%2
    y=np.c_[510+9*x[:,0],124+8*x[:,0]+2*x[:,1]**2]
    p=np.c_[np.full(n,512.),np.full(n,123.)];return x,y,p

def model_config(**extra):return {**DEFAULTS,'initial_raw':initial_raw(np.linspace(-2,3,100)),**extra}

def run(config=None,labels=None,epochs=3,fx=None,fy=None):
    x,y,p=data();qx=x[:6].copy();qx[:,0]+=.1
    c={**DEFAULTS,'max_epochs':3,'patience':3,'backbone':'mlp',**(config or {})}
    return fit_predict(c,x if fx is None else fx,y if fy is None else fy,p,qx,p[:6],NAMES,906,
        selection_y=labels,selected_settings=None if labels is not None else {**c,'epochs':epochs})

class Contracts(unittest.TestCase):
    def test_ordered_quantile_map_and_label_pinball_supervision(self):
        threads();torch.manual_seed(21);raw=torch.randn(7,9,dtype=torch.double)*4
        q=ordered_quantiles(raw);self.assertTrue(bool((q.diff(dim=1)>0).all()))
        y=np.linspace(-3,5,81);prior=torch.tensor(initial_raw(y),dtype=torch.double)[None,:]
        np.testing.assert_allclose(ordered_quantiles(prior).numpy()[0],np.quantile(y,TAU),atol=1e-10)
        truth=torch.tensor([0.,1.,2.,3.,100.],dtype=torch.double)
        losses=[float(pinball(torch.full((5,9),v,dtype=torch.double),truth,True).mean()) for v in [1.,2.,3.]]
        self.assertEqual(int(np.argmin(losses)),1)
        qp=torch.linspace(-2,2,9,dtype=torch.double)[None,:].requires_grad_(True)
        g=torch.autograd.grad(pinball(qp,torch.tensor([.4],dtype=torch.double)).sum(),qp)[0]
        gm=torch.autograd.grad(pinball(qp,torch.tensor([.4],dtype=torch.double),True).sum(),qp)[0]
        self.assertEqual(int(torch.count_nonzero(g)),9);self.assertEqual(int(torch.count_nonzero(gm)),1)

    def test_decoder_jacobian_and_independent_state_partial_gradients(self):
        threads();torch.manual_seed(5);net=QuantileNet(110,model_config(backbone='mlp')).double()
        with torch.no_grad():net.decoder_head.weight.normal_(0,.2)
        z=torch.randn(2,32,dtype=torch.double,requires_grad=True)
        dec,jac=net.decoder_jacobian(z)
        brute=torch.autograd.functional.jacobian(net.decode,z)
        for b in range(2):torch.testing.assert_close(jac[b],brute[b,:,b,:],rtol=1e-10,atol=1e-10)
        q=dec.detach()+torch.randn_like(dec)*.2;q.requires_grad_(True);anchor=torch.randn_like(z)
        az,aq=torch.autograd.grad(net.energy(z,q,anchor).sum(),(z,q))
        gz,gq=net.partial_gradients(z,q,anchor)
        torch.testing.assert_close(gz,az,rtol=1e-10,atol=1e-10)
        torch.testing.assert_close(gq,aq,rtol=1e-10,atol=1e-10)

    def test_joint_PC_moves_latent_and_response_with_order_and_descent(self):
        threads();torch.manual_seed(24);net=QuantileNet(110,model_config(backbone='mlp',dropout=0.))
        with torch.no_grad():
            net.head.weight.normal_(0,.04);net.decoder_head.weight.normal_(0,.08)
        x=torch.randn(9,110);q,t=net(x)
        self.assertGreater(float(sum(t['latent_motion']).detach()),1e-6)
        self.assertGreater(float(sum(t['quantile_motion']).detach()),1e-4)
        self.assertTrue(bool((q.diff(dim=1)>0).all()))
        energies=torch.stack(t['energy']).detach().numpy()
        self.assertTrue(np.all(np.diff(energies,axis=0)<=1.1e-8))
        self.assertGreater(float((q[:,4]-t['initial'][:,4]).abs().mean().detach()),1e-5)

    def test_real_Attention_decoder_gradients_and_initialized_controls(self):
        threads();x,y,p=data();prep=Preprocessor(x,NAMES,4);tx=torch.from_numpy(prep.transform(x));c=model_config(dropout=0.)
        torch.manual_seed(91);net=QuantileNet(prep.output_dim,c)
        torch.manual_seed(91);control=QuantileNet(prep.output_dim,{**c,'steps':0,'objective':'median'})
        for k,v in net.state_dict().items():torch.testing.assert_close(v,control.state_dict()[k],rtol=0,atol=0)
        ty=torch.tensor((y[:,1]-np.median(y[:,1]))/y[:,1].std(),dtype=torch.float32)
        opt=torch.optim.AdamW(net.parameters(),lr=.005)
        for _ in range(3):
            opt.zero_grad();q,t=net(tx);loss=pinball(q,ty).mean()+.2*pinball(t['initial'],ty).mean()+.01*t['energy'][-1].mean()
            loss.backward();opt.step()
        for p in [net.blocks[0].att.in_proj_weight,net.decoder_hidden.weight,net.decoder_head.weight,net.head.weight]:
            self.assertTrue(bool(torch.isfinite(p.grad).all()));self.assertGreater(float(p.grad.abs().sum()),1e-6)
        _,t=net(tx);self.assertGreater(float(sum(t['latent_motion']).detach()),1e-7)

    def test_fit_query_parent_steps_and_serialized_model(self):
        r=run();m=r['model'];x,y,p=data();q=x[:6].copy();q[:,0]+=.1;alter=q.copy();alter[2:]=1e8
        np.testing.assert_array_equal(m.predict(q,p[:6])[:2],m.predict(alter,p[:6])[:2])
        np.testing.assert_array_equal(r['prediction'][:,0],p[:6,0])
        other=p[:6].copy();other[:,1]+=300
        np.testing.assert_array_equal(m.predict(q,other)[:,1],r['prediction'][:,1])
        k0,_=m.predict_with_steps(q,p[:6],0);k3,tr=m.predict_with_steps(q,p[:6],3,True)
        np.testing.assert_array_equal(k3,r['prediction']);self.assertGreater(float(np.abs(k3[:,1]-k0[:,1]).mean()),1e-5)
        self.assertTrue(all(v['minimum_quantile_gap']>0 for v in tr))
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'q.pt';m.save(f);loaded=QuantilePCModel.load(f)
            for k in [0,1,3]:
                np.testing.assert_array_equal(loaded.predict_with_steps(q,p[:6],k)[0],m.predict_with_steps(q,p[:6],k)[0])

    def test_inner_labels_only_choose_checkpoint_not_training_state_path(self):
        x,y,p=data();a=run(labels=y[:6]);b=run(labels=y[:6]+500)
        self.assertEqual(len(a['curves']),len(b['curves']))
        for v,w in zip(a['curves'],b['curves']):
            self.assertEqual(v['fit_pinball_objective'],w['fit_pinball_objective'])
            self.assertEqual(v['joint_energy_trajectory'],w['joint_energy_trajectory'])
        self.assertEqual(a['model'].config['initial_raw'],b['model'].config['initial_raw'])
        with self.assertRaises(ValueError):
            fit_predict({},x,y,p,x[:6],p[:6],NAMES,1,selection_y=y[:6],selected_settings={'epochs':1})

    def test_current_fit_refit_prior_residual_and_owned_stop(self):
        x,y,p=data();a=run({'origin':'residual'},epochs=0)
        self.assertEqual(a['model'].center,float(np.median(y[:,1]-p[:,1])))
        np.testing.assert_allclose(a['prediction'][:,1],p[:6,1]+a['model'].center,atol=1e-6)
        yp=y.copy();yp[:,1]+=10*x[:,2]**2;xp=x.copy();xp[:,0]+=500
        b=run(epochs=0,fx=xp,fy=yp)
        self.assertAlmostEqual(b['model'].prep.center[0]-a['model'].prep.center[0],500.)
        self.assertNotEqual(b['model'].config['initial_raw'],a['model'].config['initial_raw'])
        self.assertEqual(b['model'].center,float(np.median(yp[:,1])))
        with self.assertRaises(ValueError):run({'steps':1})
        with self.assertRaises(ValueError):run(epochs=4)
        def stop():raise RuntimeError('owned stop')
        with self.assertRaisesRegex(RuntimeError,'owned stop'):
            fit_predict({},x,y,p,x[:6],p[:6],NAMES,1,selected_settings={**DEFAULTS,'epochs':1},callback=stop)

if __name__=='__main__':unittest.main()
