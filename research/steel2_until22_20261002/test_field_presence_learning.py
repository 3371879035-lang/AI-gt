import tempfile,unittest,math
from pathlib import Path
import numpy as np
import torch
from field_presence_learning import DEFAULTS,FieldModel,concrete_gate,presence_probability,deterministic_gate,apply_fields,fit_predict,objective
from test_conditional_median_experts import data
from test_distribution_forest import NAMES
from model_common import threads

def run(c=None,epochs=4,labels=None,inputs=None,targets=None,query=None):
    x,y,p=data();x=x if inputs is None else inputs;y=y if targets is None else targets
    c={**DEFAULTS,'width':16,'latent':8,'attention_width':8,'max_epochs':4,'patience':9,**(c or {})}
    q=x[:7] if query is None else query
    return fit_predict(c,x,y,p,q,p[:len(q)],NAMES,51,selection_y=labels,
        selected_settings=None if labels is not None else {**c,'epochs':epochs})

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):threads()
    def test_gate_formula_probability_frequency_and_gradients(self):
        alpha=torch.tensor([-2.,0.,2.],dtype=torch.double,requires_grad=True)
        u=(torch.arange(20000,dtype=torch.double)+.5)/20000
        g=concrete_gate(alpha[None],u[:,None])
        np.testing.assert_allclose((g>0).double().mean(0).numpy(),presence_probability(alpha).detach().numpy(),atol=1e-4,rtol=0)
        self.assertTrue((g==0).any() and (g==1).any())
        self.assertTrue(torch.autograd.gradcheck(lambda a:concrete_gate(a,torch.tensor([.4,.5,.6],dtype=torch.double)).sum()+presence_probability(a).sum(),(alpha,),eps=1e-6,atol=1e-5))
        expected=(torch.sigmoid(alpha)*1.2-.1).clamp(0,1)
        torch.testing.assert_close(deterministic_gate(alpha),expected,rtol=0,atol=1e-14)

    def test_whole_field_deletion_including_nominal_and_no_bypass(self):
        tx=torch.randn(4,25);g=torch.ones(22);g[3]=0;g[21]=0
        masked=apply_fields(tx,g);self.assertEqual(float(masked[:,3].abs().sum()),0)
        self.assertEqual(float(masked[:,21:].abs().sum()),0)
        learned=run(epochs=0);m=learned['model']
        with torch.no_grad():m.net.alpha[3]=-12
        raw=m.prep.transform(data()[0][:7]);alter=raw.copy();alter[:,3]+=1000
        m.net.eval()
        with torch.no_grad():torch.testing.assert_close(m.net(torch.from_numpy(raw)),m.net(torch.from_numpy(alter)),rtol=0,atol=0)
        self.assertTrue(m.net.diagnostics()['no_ungated_input_bypass'])

    def test_matching_initialization_stochastic_control_actual_gate_attention_learning(self):
        x,y,p=data()
        for backbone in ['mlp','attention']:
            a=run({'backbone':backbone},epochs=0);b=run({'backbone':backbone,'gate_mode':'frozen'},epochs=0)
            np.testing.assert_array_equal(a['prediction'],b['prediction'])
            for k,v in a['model'].net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
            m=a['model'];tx=torch.from_numpy(m.prep.transform(x));truth=torch.tensor(y[:,1],dtype=torch.float32)
            loss,_=objective(m,tx,truth,torch.full((22,),.5));loss.backward()
            self.assertGreater(float(m.net.alpha.grad.abs().sum()),1e-5)
            self.assertGreater(float(m.net.body.head.weight.grad.abs().sum()),1e-5)
            trained=run({'backbone':backbone});frozen=run({'backbone':backbone,'gate_mode':'frozen'})
            self.assertGreater(float((trained['model'].net.alpha-a['model'].net.alpha).abs().max().detach()),1e-5)
            torch.testing.assert_close(frozen['model'].net.alpha,a['model'].net.alpha,rtol=0,atol=0)
            self.assertGreater(np.abs(trained['prediction'][:,1]-a['prediction'][:,1]).max(),1e-5)
            self.assertGreater(np.abs(trained['prediction'][:,1]-frozen['prediction'][:,1]).max(),1e-6)
            if backbone=='attention':
                self.assertGreater(float((trained['model'].net.body.blocks[0].qkv.weight-a['model'].net.body.blocks[0].qkv.weight).abs().sum().detach()),1e-5)

    def test_open_control_and_stochastic_draw_objective_distinction(self):
        x,y,p=data();a=run({'gate_mode':'open'},epochs=0);m=a['model'];tx=torch.from_numpy(m.prep.transform(x))
        torch.testing.assert_close(m.net.gates(torch.zeros(22)),torch.ones(22),rtol=0,atol=0)
        with torch.no_grad():
            m.net.body.head.weight.fill_(.1)
            torch.testing.assert_close(m.net(tx,torch.zeros(22)),m.net(tx,torch.ones(22)),rtol=0,atol=0)
        _,s=objective(m,tx,torch.tensor(y[:,1],dtype=torch.float32),torch.zeros(22))
        self.assertEqual(s['field_presence_cost'],0)
        self.assertEqual(s['expected_active_fields'],22)
        self.assertEqual(m.net.diagnostics()['expected_active_fields'],22)

    def test_query_parent_isolation_positive_bitwise_reload(self):
        x,y,p=data();a=run();m=a['model'];q=x[:7].copy();q[3:]+=1e7
        np.testing.assert_array_equal(m.predict(q,p[:7])[:3],a['prediction'][:3])
        b=run(query=q)
        for k,v in m.net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
        alt=p[:7].copy();alt[:,1]+=800
        np.testing.assert_array_equal(m.predict(x[:7],alt)[:,1],a['prediction'][:,1])
        np.testing.assert_array_equal(a['prediction'][:,0],p[:7,0]);self.assertTrue((a['prediction']>0).all())
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'field.pt';m.save(path)
            np.testing.assert_array_equal(m.predict(x[:7],p[:7]),FieldModel.load(path).predict(x[:7],p[:7]))

    def test_inner_labels_only_choose_checkpoint_refit_rebuilds(self):
        x,y,p=data();a=run(labels=y[:7]);b=run(labels=y[:7]+100)
        keys=['physical_Time_L1','field_presence_cost','expected_active_fields','sampled_zero_fields']
        self.assertEqual([[q.get(k) for k in keys] for q in a['curves']],[[q.get(k) for k in keys] for q in b['curves']])
        altered=y.copy();altered[:,1]*=1.2;xx=x.copy();xx[:,0]+=2
        c=run(inputs=xx,targets=altered)
        self.assertAlmostEqual(c['model'].center,float(np.median(np.log(altered[:,1]))))
        self.assertNotEqual(c['model'].prep.center[0],a['model'].prep.center[0])
        iron=y.copy();iron[:,0]*=10
        np.testing.assert_array_equal(run(targets=iron)['prediction'],run()['prediction'])

    def test_nominal_renaming_zero_origin_and_bad_budgets_cancel(self):
        x,y,p=data();a=run(epochs=0);renamed=x.copy();renamed[:,-1]=10+10*x[:,-1]
        np.testing.assert_array_equal(a['prediction'],run(inputs=renamed,epochs=0)['prediction'])
        self.assertEqual(float(a['model'].net.body.head.weight.norm().detach()),0)
        np.testing.assert_allclose(a['prediction'][:,1],np.exp(np.median(np.log(y[:,1]))),rtol=1e-6)
        for c in [{'gate_mode':'unknown'},{'temperature':0},{'field_cost':-1},{'query_teacher':True}]:
            with self.assertRaises(ValueError):run(c)
        with self.assertRaises(ValueError):run(epochs=301)
        def stop():raise RuntimeError('cancel')
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,51,selected_settings={'epochs':1},callback=stop)

if __name__=='__main__':unittest.main()
