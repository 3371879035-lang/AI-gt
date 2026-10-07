import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from hard_affine_tree import DEFAULTS,HardTreeNet,TreeModel,fit_predict,softsign_probability,hard_with_surrogate,path_probabilities,objective,weighted_median
from test_conditional_median_experts import data
from test_distribution_forest import NAMES
from model_common import threads
ROOT=Path(__file__).resolve().parent
def run(c=None,epochs=4,labels=None,inputs=None,targets=None,parents=None,query=None,query_parent=None):
    x,y,p=data();x=x if inputs is None else inputs;y=y if targets is None else targets;p=p if parents is None else parents
    c={**DEFAULTS,'trees':4,'depth':2,'min_leaf':4,'max_epochs':4,'patience':9,**(c or {})}
    q=x[:7] if query is None else query;qp=p[:len(q)] if query_parent is None else query_parent
    return fit_predict(c,x,y,p,q,qp,NAMES,57,selection_y=labels,selected_settings=None if labels is not None else {**c,'epochs':epochs})

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):threads()
    def test_hard_nonoblivious_routes_exact_manual_leaves(self):
        v=dict(selectors=np.zeros((2,3,3),np.float32),thresholds=np.zeros((2,3),np.float32),centers=np.zeros((2,4,3),np.float32),
            bias=np.tile(np.arange(4,dtype=np.float32),(2,1)),coef=np.zeros((2,4,3),np.float32),field_scale=np.ones(3,np.float32))
        for t,fields in enumerate([[0,1,2],[1,2,0]]):
            for j,f in enumerate(fields):v['selectors'][t,j,f]=1.5
        net=HardTreeNet(v,{**DEFAULTS,'trees':2,'depth':2})
        x=torch.tensor([[-1.,-2.,3.],[1.,4.,-1.],[0.,1.,-5.]])
        pred,route=net(x);np.testing.assert_array_equal(route.argmax(-1).detach(),[[0,1],[2,3],[1,2]])
        torch.testing.assert_close(route.sum(-1),torch.ones(3,2),rtol=0,atol=0)
        self.assertEqual(float(((route!=0)&(route!=1)).sum()),0)
        np.testing.assert_array_equal(pred.detach(),[[0,1],[2,3],[1,2]])

    def test_biased_STE_forward_and_declared_backward_not_true_derivative(self):
        z=torch.tensor([-2.,.5],dtype=torch.double,requires_grad=True)
        soft=softsign_probability(z);hard=(z>0).double();out=hard_with_surrogate(hard,soft)
        torch.testing.assert_close(out,hard,rtol=0,atol=0)
        grad=torch.autograd.grad(out.sum(),z)[0]
        torch.testing.assert_close(grad,.5/(1+z.detach().abs()).square(),rtol=0,atol=1e-14)
        self.assertGreater(float(grad.abs().sum()),0)
        # True hard-forward finite differences here are zero: report bias.
        np.testing.assert_array_equal(((z.detach()+1e-6)>0),((z.detach()-1e-6)>0))
        self.assertTrue(torch.autograd.gradcheck(softsign_probability,(z,),eps=1e-6,atol=1e-6))
        p=torch.full((2,2,3),.4,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a:path_probabilities(a,2).square().sum(),(p,),eps=1e-6,atol=1e-6))

    def test_fit_native_initialization_frozen_control_and_actual_route_leaf_learning(self):
        a=run(epochs=0);b=run({'routing':'frozen'},epochs=0)
        np.testing.assert_array_equal(a['prediction'],b['prediction'])
        for k,v in a['model'].net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
        learned=run();frozen=run({'routing':'frozen'})
        self.assertGreater(float((learned['model'].net.thresholds-a['model'].net.thresholds).abs().sum().detach()),1e-6)
        self.assertGreater(float((learned['model'].net.selectors-a['model'].net.selectors).abs().sum().detach()),1e-6)
        self.assertGreater(float((learned['model'].net.coef-a['model'].net.coef).abs().sum().detach()),1e-6)
        torch.testing.assert_close(frozen['model'].net.thresholds,a['model'].net.thresholds,rtol=0,atol=0)
        self.assertGreater(np.abs(learned['prediction'][:,1]-frozen['prediction'][:,1]).max(),1e-6)
        self.assertTrue(a['curves'][0]['initialization_fits_current_fit_labels'])

    def test_physical_risk_leaf_gradient_matches_chain_rule(self):
        x,y,p=data();m=run(epochs=0)['model'];tx=torch.from_numpy(m.transformed(x));truth=torch.tensor(y[:,1],dtype=torch.float32)
        pt=torch.tensor(p[:,1],dtype=torch.float32);loss,_=objective(m,tx,truth,pt);loss.backward()
        with torch.no_grad():
            member,route=m.net(tx);pred=m.physical(member,pt)
            unit=(tx[:,None,None,:]-m.net.centers[None])*route[:,:,:,None]
            expected=(torch.sign(pred-truth)[:,None,None,None]*unit).sum(0)*m.scale/(len(x)*m.config['trees']*m.physical_scale)
            expected+=2*m.config['slope_penalty']*m.net.coef/m.net.coef.numel()
            torch.testing.assert_close(m.net.coef.grad,expected,rtol=2e-5,atol=1e-7)
        self.assertEqual(weighted_median(np.array([1.,2.,100.]),np.array([1.,5.,1.])),2.)

    def test_query_population_direct_parent_target_isolation_reload(self):
        x,y,p=data();a=run();m=a['model'];q=x[:7].copy();q[3:]+=1e7
        np.testing.assert_array_equal(m.predict(q,p[:7])[:3],a['prediction'][:3])
        b=run(query=q)
        for k,v in m.net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
        pp=p.copy();pp[:,1]+=900;np.testing.assert_array_equal(a['prediction'][:,1],run(parents=pp)['prediction'][:,1])
        yy=y.copy();yy[:,0]*=10;np.testing.assert_array_equal(run(targets=yy)['prediction'],a['prediction'])
        np.testing.assert_array_equal(a['prediction'][:,0],p[:7,0]);self.assertTrue((a['prediction']>0).all())
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            path=Path(td)/'tree.pt';m.save(path)
            np.testing.assert_array_equal(m.predict(x[:7],p[:7]),TreeModel.load(path).predict(x[:7],p[:7]))

    def test_residual_current_fit_parent_dependency_and_explicit_identity(self):
        x,y,p=data();c={'origin':'residual'};a=run(c);pp=p.copy();pp[:,1]+=2
        b=run(c,parents=pp)
        self.assertFalse(torch.equal(a['model'].net.bias,b['model'].net.bias))
        m=a['model'];m.enabled=False;np.testing.assert_array_equal(m.predict(x[:7],p[:7]),p[:7])
        freeze={**a['selected_settings'],'epochs':0,'enabled':False}
        v=fit_predict(c,x,y,p,x[:7],p[:7],NAMES,57,selected_settings=freeze)
        np.testing.assert_array_equal(v['prediction'],p[:7])
        self.assertEqual(v['selected_settings']['chosen_origin'],'parent_identity')
        self.assertTrue(a['selected_settings']['target_parent_used_only_for_residual_origin'])

    def test_inner_labels_only_choose_checkpoint_and_refit_statistics_rebuild(self):
        x,y,p=data();a=run(labels=y[:7]);b=run(labels=y[:7]+100)
        keys=['physical_target_L1','affine_slope_cost','mean_active_leaves_per_example']
        self.assertEqual([[q.get(k) for k in keys] for q in a['curves']],[[q.get(k) for k in keys] for q in b['curves']])
        xx=x.copy();xx[:,0]+=2;yy=y.copy();yy[:,1]*=1.2;v=run(inputs=xx,targets=yy)
        self.assertEqual(v['model'].center,float(np.median(yy[:,1])))
        self.assertNotEqual(v['model'].prep.center[0],a['model'].prep.center[0])

    def test_iron_target_uses_only_iron_labels_and_matching_inner_target(self):
        x,y,p=data();c={'target':'iron'};a=run(c);yy=y.copy();yy[:,1]+=500
        np.testing.assert_array_equal(run(c,targets=yy)['prediction'],a['prediction'])
        np.testing.assert_array_equal(a['prediction'][:,1],p[:7,1])
        inner=run(c,labels=y[:7]);settings=inner['selected_settings'];chosen=settings['epochs']
        self.assertAlmostEqual(inner['curves'][chosen]['selection_target_MAE'],np.abs(inner['prediction'][:,0]-y[:7,0]).mean())
        with self.assertRaises(ValueError):run({'target':'iron','field_schema':'time'})

    def test_soft_routing_nominal_rename_time_schema_and_bounded_cancel(self):
        x,y,p=data();a=run({'routing':'soft'});d=a['model'].diagnostics(x,y,p)
        self.assertGreater(d['mean_active_leaves_per_example'],1)
        self.assertLess(d['routing_mass_max_error'],1e-6)
        renamed=x.copy();renamed[:,-1]=10+10*x[:,-1]
        np.testing.assert_array_equal(run(inputs=renamed)['prediction'],run()['prediction'])
        narrow=run({'field_schema':'time'});self.assertLess(len(narrow['model'].columns),len(run()['model'].columns))
        for c in [{'routing':'unknown'},{'trees':1},{'depth':5},{'leaf_ridge':0},{'query_teacher':True}]:
            with self.assertRaises(ValueError):run(c)
        with self.assertRaises(ValueError):run(epochs=251)
        def stop():raise RuntimeError('cancel')
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,57,selected_settings={'epochs':1},callback=stop)

if __name__=='__main__':unittest.main()
