import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from multiplicative_rate_supervision import DEFAULTS,ProductModel,fit_predict,supervised_objective
from test_conditional_median_experts import data
from test_distribution_forest import NAMES

def run(c=None,labels=None,query=None,epochs=4,targets=None):
    x,y,p=data();y=y if targets is None else targets
    c={**DEFAULTS,'max_epochs':4,'patience':9,**(c or {})};q=x[:7] if query is None else query
    return fit_predict(c,x,y,p,q,p[:len(q)],NAMES,42,selection_y=labels,
        selected_settings=None if labels is not None else {**c,'epochs':epochs})

class Contracts(unittest.TestCase):
    def test_product_Time_gradient_exact_and_detach_control(self):
        t=torch.tensor([2.,3.],dtype=torch.double,requires_grad=True)
        r=torch.tensor([4.,5.],dtype=torch.double,requires_grad=True)
        y=torch.tensor([[7.,1.],[16.,4.]],dtype=torch.double)
        gradients={}
        for m in ['joint_product','stop_time_gradient','time_only']:
            obj=supervised_objective(t,r,y,2.,.2,m)
            gradients[m]=torch.autograd.grad(obj,t,retain_graph=True)[0]
        torch.testing.assert_close(gradients['time_only'],gradients['stop_time_gradient'],rtol=0,atol=0)
        expected=torch.sign(t.detach()*r.detach()-y[:,0])*r.detach()*.2/(2.*len(t))
        torch.testing.assert_close(gradients['joint_product']-gradients['time_only'],expected,rtol=0,atol=1e-16)
        self.assertGreater(float(expected.abs().sum()),0)

    def test_actual_Iron_changes_Time_learning_only_with_coupling(self):
        x,y,p=data();changed=y.copy();changed[:,0]*=1.4+.25*x[:,0]
        a=run(targets=y);b=run(targets=changed)
        self.assertGreater(np.abs(a['prediction'][:,1]-b['prediction'][:,1]).max(),1e-5)
        for mechanism in ['time_only','stop_time_gradient']:
            a=run({'mechanism':mechanism},targets=y);b=run({'mechanism':mechanism},targets=changed)
            np.testing.assert_array_equal(a['prediction'][:,1],b['prediction'][:,1])

    def test_stop_Time_control_equal_Time_only_and_rate_active(self):
        x,y,p=data();a=run({'mechanism':'time_only'});b=run({'mechanism':'stop_time_gradient'})
        np.testing.assert_array_equal(a['prediction'],b['prediction'])
        for k,v in a['model'].time.net.state_dict().items():
            torch.testing.assert_close(v,b['model'].time.net.state_dict()[k],atol=0,rtol=0)
        self.assertGreater(b['model'].rate.diagnostics(x)['coefficient_norm'],1e-4)
        self.assertEqual(a['model'].rate.diagnostics(x)['coefficient_norm'],0)

    def test_query_parent_population_isolation_and_bitwise_reload(self):
        x,y,p=data();r=run();m=r['model'];q=x[:7].copy();changed=q.copy();changed[3:]=1e8
        np.testing.assert_array_equal(m.predict(q,p[:7])[:3],m.predict(changed,p[:7])[:3])
        np.testing.assert_array_equal(r['prediction'][:,0],p[:7,0])
        alt=p[:7].copy();alt[:,1]+=400
        np.testing.assert_array_equal(m.predict(q,alt)[:,1],r['prediction'][:,1])
        r2=run(query=changed)
        for component in ['time','rate']:
            a=getattr(m,component).net;b=getattr(r2['model'],component).net
            for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'product.pt';m.save(f);restored=ProductModel.load(f)
            np.testing.assert_array_equal(restored.predict(q,p[:7]),r['prediction'])
            np.testing.assert_array_equal(restored.rate.predict(q,p[:7]),m.rate.predict(q,p[:7]))

    def test_inner_labels_only_choose_epoch_and_fit_rate_rebuilt(self):
        x,y,p=data();a=run(labels=y[:7]);b=run(labels=y[:7]+20)
        self.assertEqual([q.get('fit_training_risk') for q in a['curves']],
                         [q.get('fit_training_risk') for q in b['curves']])
        changed=y.copy();changed[:,0]**=1.2
        c=run(targets=changed)
        self.assertAlmostEqual(c['model'].rate.center,float(np.median(np.log(changed[:,0]/changed[:,1]))))
        self.assertNotEqual(c['model'].rate.center,a['model'].rate.center)
        self.assertAlmostEqual(c['model'].ratio_weight,float(changed[:,1].mean()/changed[:,0].mean()))

    def test_epoch_zero_common_output_and_truth_transformation_scope(self):
        a=run(epochs=0);b=run({'mechanism':'time_only'},epochs=0);c=run({'mechanism':'stop_time_gradient'},epochs=0)
        np.testing.assert_array_equal(a['prediction'],b['prediction']);np.testing.assert_array_equal(a['prediction'],c['prediction'])
        self.assertEqual(a['selected_settings']['epochs'],0)
        self.assertEqual(a['model'].time.diagnostics(data()[0])['coefficient_norm'],0)
        self.assertTrue(np.isfinite(a['prediction']).all());self.assertTrue((a['prediction']>0).all())

    def test_invalid_scope_and_cancellation(self):
        x,y,p=data()
        for c in [{'mechanism':'unknown'},{'rate_teacher':True}]:
            with self.assertRaises(ValueError):run(c)
        bad=y.copy();bad[0,1]=0
        with self.assertRaises(ValueError):run(targets=bad)
        def stop():raise RuntimeError('cancel')
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,42,selected_settings={'epochs':2},callback=stop)

if __name__=='__main__':unittest.main()
