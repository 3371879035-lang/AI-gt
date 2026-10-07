import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from model_common import Preprocessor, threads
from response_score_energy import (energy_terms,score_objective,integrated_median,
    density_grid,mode_trajectory,EnergyNet,ResponseEnergyModel,DEFAULTS,fit_predict)
from test_distribution_forest import NAMES

def data(n=36):
    rng=np.random.default_rng(64);x=rng.normal(size=(n,22));x[:,-1]=np.arange(n)%2
    y=np.c_[500+10*x[:,0],120+8*x[:,0]+3*x[:,1]**2]
    p=np.c_[np.full(n,501.),np.full(n,121.)]
    return x,y,p

def run(cfg=None,labels=None,epochs=3,fit_x=None,fit_y=None):
    x,y,p=data();qx=x[:7].copy();qx[:,0]+=.2;c={**DEFAULTS,'backbone':'mlp','max_epochs':3,'patience':3,**(cfg or {})}
    return fit_predict(c,x if fit_x is None else fit_x,y if fit_y is None else fit_y,p,qx,p[:7],NAMES,902,
        selection_y=labels,selected_settings=None if labels is not None else {**c,'epochs':epochs})

class Contracts(unittest.TestCase):
    def test_energy_derivatives_and_score_formula_against_autograd(self):
        threads();torch.manual_seed(1)
        u=torch.tensor([-.6,.2,1.4],dtype=torch.double,requires_grad=True)
        co=torch.randn(3,16,dtype=torch.double)*.2;e,g,h=energy_terms(u,co)
        ag=torch.autograd.grad(e.sum(),u,create_graph=True)[0]
        ah=torch.autograd.grad(ag.sum(),u)[0]
        torch.testing.assert_close(g,ag,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(h,ah,rtol=1e-12,atol=1e-12)
        mean=torch.tensor([.3,.4,.5],dtype=torch.double);scale=torch.tensor([.4,1.,2.],dtype=torch.double)
        t=u.detach()*scale+mean
        torch.testing.assert_close(score_objective(t,mean,scale,co),.5*(g/scale)**2-h/scale**2)
        zero=torch.zeros_like(co)
        torch.testing.assert_close(score_objective(t,mean,scale,zero),.5*(t-mean)**2/scale**4-1/scale**2)

    def test_continuous_density_median_not_mean_mode_or_grid_rounding(self):
        co=np.zeros((2,16));co[1,8]=.5;co[1,10]=-.35
        med=integrated_median(co);fine=integrated_median(co,4001)
        self.assertAlmostEqual(med[0],0.,12)
        np.testing.assert_allclose(med,fine,atol=2e-4)
        u,p,a=density_grid(co,4001)
        cdf=np.c_[np.zeros(2),np.cumsum(a,1)]
        self.assertAlmostEqual(float(np.interp(med[1],u,cdf[1])),.5,4)
        mode=u[np.argmin(.5*u*u+co[1,:8]@np.cos(np.arange(1,9)[:,None]*.5*u)+co[1,8:]@np.sin(np.arange(1,9)[:,None]*.5*u))]
        mean=float(np.trapezoid(u*p[1],u))
        self.assertGreater(abs(med[1]-mode),.01);self.assertGreater(abs(med[1]-mean),.005)
        grid=np.linspace(med[1]-.1,med[1]+.1,11)
        risk=[float(np.trapezoid(np.abs(u-q)*p[1],u)) for q in grid]
        self.assertEqual(int(np.argmin(risk)),5)

    def test_actual_mode_descent_is_label_free_and_separate_from_median(self):
        co=np.full((4,16),.3);u,trace=mode_trajectory(co)
        self.assertGreater(float(np.abs(u).mean()),.01)
        self.assertTrue(np.all(np.diff(trace['normalized_response_energy'])<=1e-10))
        self.assertTrue(trace['diagnostic_only_not_median_or_step_selection'])

    def test_attention_learns_potential_and_quadratic_control_is_exact(self):
        threads();x,y,p=data();prep=Preprocessor(x,NAMES,4);tx=torch.from_numpy(prep.transform(x))
        c={**DEFAULTS,'dropout':0.};torch.manual_seed(81);net=EnergyNet(prep.output_dim,c)
        torch.manual_seed(81);ctrl=EnergyNet(prep.output_dim,{**c,'shape':'quadratic'})
        for k,v in net.state_dict().items():torch.testing.assert_close(v,ctrl.state_dict()[k],rtol=0,atol=0)
        target=torch.tensor((y[:,1]-np.median(y[:,1]))/y[:,1].std(),dtype=torch.float32)
        opt=torch.optim.AdamW(net.parameters(),lr=.005)
        for _ in range(3):
            opt.zero_grad();m,s,co=net(tx);score_objective(target,m,s,co).mean().backward();opt.step()
        self.assertGreater(float(net.head.weight.grad[2:].abs().sum()),1e-5)
        self.assertGreater(float(net.blocks[0].att.in_proj_weight.grad.abs().sum()),1e-5)
        m,s,co=net(tx);self.assertGreater(float(co.detach().abs().sum()),.01)
        ctrl.load_state_dict(net.state_dict());cm,cs,cco=ctrl(tx)
        torch.testing.assert_close(cm,m);torch.testing.assert_close(cs,s)
        torch.testing.assert_close(cco,torch.zeros_like(cco))

    def test_query_population_parent_and_exact_serialization(self):
        r=run();model=r['model'];x,y,p=data();q=x[:7].copy();q[:,0]+=.2
        q2=q.copy();q2[2:]=1e8
        np.testing.assert_array_equal(model.predict(q,p[:7])[:2],model.predict(q2,p[:7])[:2])
        np.testing.assert_array_equal(r['prediction'][:,0],p[:7,0])
        p2=p[:7].copy();p2[:,1]+=200
        np.testing.assert_array_equal(model.predict(q,p2)[:,1],r['prediction'][:,1])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'energy.pt';model.save(path)
            np.testing.assert_array_equal(ResponseEnergyModel.load(path).predict(q,p[:7]),r['prediction'])
        self.assertLess(model.diagnostics(q)['conservative_tail_mass_bound'],1e-14)

    def test_inner_labels_only_choose_checkpoint_and_outer_worker_boundary(self):
        x,y,p=data();a=run(labels=y[:7]);b=run(labels=y[:7]+1000)
        for v,w in zip(a['curves'],b['curves']):
            self.assertEqual(v['fit_score_derivative_objective'],w['fit_score_derivative_objective'])
            self.assertEqual(v['fit_time_mae'],w['fit_time_mae'])
        self.assertEqual(a['model'].center,b['model'].center)
        with self.assertRaises(ValueError):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,2,selection_y=y[:7],selected_settings={'epochs':1})
        import warm_worker_template
        class Recorder:
            def __init__(self):self.seen=[]
            def fit_predict(self,*args,**kwargs):
                self.seen.append((args,kwargs));return {'selected_settings':{'epochs':2}}
        rec=Recorder();idx=dict(selection_train_idx=np.arange(20),selection_valid_idx=np.arange(20,28),
            train_idx=np.arange(28),valid_idx=np.arange(28,36))
        parents=dict(selection_train_oof=p[:20],selection_valid_pred=p[20:28],train_oof=p[:28],valid_pred=p[28:])
        warm_worker_template.learning_calls(rec,{},x,y,parents,NAMES,idx,2)
        self.assertIn('selection_y',rec.seen[0][1]);self.assertNotIn('selection_y',rec.seen[1][1])
        np.testing.assert_array_equal(rec.seen[1][0][2],y[:28])

    def test_current_fit_transforms_residual_parent_and_budget(self):
        x,y,p=data();a=run({'origin':'residual'},epochs=0)
        self.assertAlmostEqual(a['model'].center,float(np.median(y[:,1]-p[:,1])))
        np.testing.assert_allclose(a['prediction'][:,1],p[:7,1]+a['model'].center,atol=1e-12)
        yp=y.copy();yp[:,1]=2*y[:,1]+20;xp=x.copy();xp[:,0]+=500
        b=run(epochs=0,fit_x=xp,fit_y=yp)
        self.assertEqual(b['model'].center,float(np.median(yp[:,1])))
        self.assertAlmostEqual(b['model'].prep.center[0]-a['model'].prep.center[0],500.)
        with self.assertRaises(ValueError):run({'width':64})
        with self.assertRaises(ValueError):run(epochs=4)
        def stop():raise RuntimeError('owned stop')
        with self.assertRaisesRegex(RuntimeError,'owned stop'):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,1,selected_settings={**DEFAULTS,'epochs':1},callback=stop)

if __name__=='__main__':unittest.main()
