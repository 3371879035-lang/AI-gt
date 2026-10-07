import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from tangent_specialization import DEFAULTS,TangentModel,attribution_penalties,hidden_jacobians,fit_objective,fit_predict
from test_conditional_median_experts import data
from test_distribution_forest import NAMES
from model_common import threads

def run(c=None,labels=None,query=None,epochs=3,targets=None,inputs=None):
    x,y,p=data();x=x if inputs is None else inputs;y=y if targets is None else targets
    c={**DEFAULTS,'width':16,'attention_width':8,'latent':8,'attribution_units':4,
        'max_epochs':3,'patience':9,**(c or {})};q=x[:7] if query is None else query
    return fit_predict(c,x,y,p,q,p[:len(q)],NAMES,51,selection_y=labels,
        selected_settings=None if labels is not None else {**c,'epochs':epochs})

class Contracts(unittest.TestCase):
    def test_penalty_exact_orthogonal_parallel_and_zero_gradient(self):
        j=torch.tensor([[[1.,0.,0.],[0.,2.,0.]]],dtype=torch.double,requires_grad=True)
        s,o=attribution_penalties(j);self.assertAlmostEqual(float(s.detach()),1.5)
        self.assertEqual(float(o.detach()),0)
        k=torch.tensor([[[1.,0.,0.],[2.,0.,0.]]],dtype=torch.double)
        self.assertAlmostEqual(float(attribution_penalties(k)[1]),1)
        zero=torch.zeros(2,3,4,dtype=torch.double,requires_grad=True)
        a,b=attribution_penalties(zero);(a+b).backward()
        self.assertTrue(torch.isfinite(zero.grad).all());self.assertEqual(float((a+b).detach()),0)

    def test_jacobian_is_per_example_numeric_not_cat(self):
        torch.manual_seed(7);tx=torch.randn(5,25,dtype=torch.double,requires_grad=True)
        a=torch.randn(4,25,dtype=torch.double);h=tx@a.T
        jac=hidden_jacobians(h,tx,[0,2,3],3,True)
        torch.testing.assert_close(jac,a[[0,2,3],:21][None].expand(3,-1,-1),rtol=0,atol=0)
        self.assertEqual(jac.shape,(3,3,21))

    def test_real_second_order_regularizer_gradient(self):
        threads();torch.manual_seed(5)
        w=torch.randn(3,4,dtype=torch.double,requires_grad=True)
        x=torch.randn(2,4,dtype=torch.double)
        def objective(weight):
            jac=(1-torch.tanh(x@weight.T).square())[:,:,None]*weight[None]
            s,o=attribution_penalties(jac);return .01*s+.02*o
        self.assertTrue(torch.autograd.gradcheck(objective,(w,),eps=1e-6,atol=1e-5))
        self.assertGreater(float(torch.autograd.grad(objective(w),w)[0].abs().sum()),1e-5)

    def test_identical_init_task_control_and_actual_Attribution_Attention_learning(self):
        x,y,p=data()
        for backbone in ['mlp','attention']:
            a=run({'backbone':backbone},epochs=0);b=run({'backbone':backbone,'regularize':False},epochs=0)
            np.testing.assert_array_equal(a['prediction'],b['prediction'])
            for k,v in a['model'].net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
            m=a['model'];tx=torch.from_numpy(m.prep.transform(x));truth=torch.tensor(y[:,1],dtype=torch.float32)
            loss,stat=fit_objective(m,tx,truth,list(range(4)));loss.backward()
            self.assertGreater(float(m.net.latent.weight.grad.abs().sum()),1e-6)
            self.assertGreater(float(m.net.head.weight.grad.abs().sum()),1e-6)
            if backbone=='attention':self.assertGreater(float(m.net.blocks[0].qkv.weight.grad.abs().sum()),1e-6)
            learned=run({'backbone':backbone});control=run({'backbone':backbone,'regularize':False})
            self.assertGreater(np.abs(learned['prediction'][:,1]-a['prediction'][:,1]).max(),1e-5)
            self.assertGreater(np.abs(learned['prediction'][:,1]-control['prediction'][:,1]).max(),1e-6)
            self.assertGreater(stat['gradient_penalty_in_objective'],0)

    def test_query_parent_Isolation_positive_bitwise_reload(self):
        x,y,p=data();a=run();m=a['model'];q=x[:7].copy();q[3:]+=1e8
        np.testing.assert_array_equal(m.predict(q,p[:7])[:3],a['prediction'][:3])
        b=run(query=q)
        for k,v in m.net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
        alt=p[:7].copy();alt[:,1]+=400
        np.testing.assert_array_equal(m.predict(x[:7],alt)[:,1],a['prediction'][:,1])
        np.testing.assert_array_equal(a['prediction'][:,0],p[:7,0]);self.assertTrue((a['prediction']>0).all())
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'tangent.pt';m.save(path);loaded=TangentModel.load(path)
            np.testing.assert_array_equal(m.predict(x[:7],p[:7]),loaded.predict(x[:7],p[:7]))

    def test_inner_labels_only_choose_checkpoint_refit_rebuilds(self):
        x,y,p=data();a=run(labels=y[:7]);b=run(labels=y[:7]+12)
        keys=('physical_Time_L1','numeric_latent_gradient_L1','numeric_latent_pair_absolute_cosine','gradient_penalty_in_objective')
        self.assertEqual([[q.get(k) for k in keys] for q in a['curves']],[[q.get(k) for k in keys] for q in b['curves']])
        altered=y.copy();altered[:,1]*=1.2;xx=x.copy();xx[:,0]+=2
        c=run(inputs=xx,targets=altered)
        self.assertAlmostEqual(c['model'].center,float(np.median(np.log(altered[:,1]))))
        self.assertNotEqual(c['model'].prep.center[0],a['model'].prep.center[0])
        iron=y.copy();iron[:,0]*=10
        np.testing.assert_array_equal(run(targets=iron)['prediction'],run()['prediction'])

    def test_zero_trend_and_nominal_label_renaming(self):
        x,y,p=data();a=run(epochs=0);m=a['model']
        self.assertEqual(float(m.net.head.weight.norm().detach()),0)
        self.assertEqual(a['selected_settings']['epochs'],0)
        renamed=x.copy();renamed[:,-1]=10+10*x[:,-1]
        b=run(inputs=renamed,epochs=0)
        np.testing.assert_array_equal(a['prediction'],b['prediction'])
        diag=m.diagnostics(x);self.assertFalse(diag['nominal_category_differentiated']);self.assertEqual(diag['numerical_fields'],21)

    def test_budget_bad_scope_and_cancellation(self):
        for c in [{'backbone':'unknown'},{'attribution_units':1},{'latent':22},{'query_teacher':True}]:
            with self.assertRaises(ValueError):run(c)
        x,y,p=data();bad=y.copy();bad[0,1]=0
        with self.assertRaises(ValueError):run(targets=bad)
        def stop():raise RuntimeError('cancel')
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,51,selected_settings={'epochs':1},callback=stop)

if __name__=='__main__':unittest.main()
