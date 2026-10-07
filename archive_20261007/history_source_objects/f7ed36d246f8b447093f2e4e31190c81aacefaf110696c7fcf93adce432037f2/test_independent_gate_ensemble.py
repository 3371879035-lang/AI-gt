import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from independent_gate_ensemble import DEFAULTS,EnsembleModel,bootstrap_weights,fit_predict,objective
from test_conditional_median_experts import data
from test_distribution_forest import NAMES
from model_common import threads
ROOT=Path(__file__).resolve().parent

def run(c=None,epochs=4,labels=None,inputs=None,targets=None,query=None):
    x,y,p=data();x=x if inputs is None else inputs;y=y if targets is None else targets
    c={**DEFAULTS,'width':16,'latent':8,'attention_width':8,'members':2,'max_epochs':4,'patience':9,**(c or {})}
    q=x[:7] if query is None else query
    return fit_predict(c,x,y,p,q,p[:len(q)],NAMES,53,selection_y=labels,
        selected_settings=None if labels is not None else {**c,'epochs':epochs})

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):threads()
    def test_independent_bodies_gate_shapes_initialization_and_controls(self):
        a=run(epochs=0);b=run({'gate_mode':'open'},epochs=0);m=a['model']
        for k,v in m.net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
        pointers=[next(body.parameters()).data_ptr() for body in m.net.bodies]
        self.assertEqual(len(set(pointers)),2)
        self.assertFalse(torch.equal(m.net.bodies[0].body[0].weight,m.net.bodies[1].body[0].weight))
        self.assertEqual(tuple(m.net.alpha.shape),(2,22))
        np.testing.assert_array_equal(a['prediction'],b['prediction'])
        self.assertTrue(m.net.diagnostics()['independent_encoder_parameters'])
        with self.assertRaises(ValueError):m.net.gates(torch.ones(22))

    def test_bootstrap_fit_rows_and_ensemble_gradient_reaches_excluded_member(self):
        w=bootstrap_weights(40,2,np.random.default_rng(2))
        np.testing.assert_array_equal(w,bootstrap_weights(40,2,np.random.default_rng(2)))
        self.assertTrue(np.any(w==0) and not np.array_equal(w[:,0],w[:,1]) and np.all(w.sum(0)>0))
        x,y,p=data();zero=run({'coupled':False,'field_cost':0},epochs=0)['model']
        coupled=run({'field_cost':0},epochs=0)['model']
        tx=torch.from_numpy(zero.prep.transform(x));truth=torch.tensor(y[:,1],dtype=torch.float32)
        weights=torch.ones(len(x),2);weights[:,1]=0;u=torch.full((2,22),.5)
        for m in [zero,coupled]:
            loss,_=objective(m,tx,truth,weights,u);loss.backward()
        self.assertGreater(float(zero.net.bodies[0].head.weight.grad.abs().sum()),1e-6)
        self.assertEqual(float(zero.net.bodies[1].head.weight.grad.abs().sum()),0)
        self.assertGreater(float(coupled.net.bodies[1].head.weight.grad.abs().sum()),1e-6)
        # The absent member's aggregate gradient is exactly the chain rule of
        # the deterministic physical-mean L1, not its omitted bootstrap loss.
        coupled.net.zero_grad();pred=coupled.physical(coupled.net(tx))
        risk=(pred.mean(1)-truth).abs().mean()/coupled.physical_scale;risk.backward()
        expected=coupled.net.bodies[1].head.weight.grad.clone()
        coupled.net.zero_grad();objective(coupled,tx,truth,weights,u)[0].backward()
        torch.testing.assert_close(coupled.net.bodies[1].head.weight.grad,expected,rtol=0,atol=0)

    def test_actual_gate_body_attention_learning_and_arithmetic_aggregation(self):
        for backbone in ['mlp','attention']:
            a=run({'backbone':backbone},epochs=0);b=run({'backbone':backbone});m=b['model'];x,y,p=data()
            self.assertGreater(float((m.net.alpha-a['model'].net.alpha).abs().max().detach()),1e-5)
            self.assertGreater(float(m.net.alpha.std(0,unbiased=False).mean().detach()),1e-7)
            for k in range(2):
                self.assertGreater(float((m.net.bodies[k].latent.weight-a['model'].net.bodies[k].latent.weight).abs().sum().detach()),1e-5)
            if backbone=='attention':
                self.assertGreater(float((m.net.bodies[0].blocks[0].qkv.weight-a['model'].net.bodies[0].blocks[0].qkv.weight).abs().sum().detach()),1e-5)
            np.testing.assert_array_equal(b['prediction'][:,1],m.member_prediction(x[:7]).mean(1))
            self.assertTrue((b['prediction']>0).all())

    def test_exact_field_removal_in_each_body_and_nominal_group(self):
        x,y,p=data();m=run(epochs=0)['model'];tx=torch.from_numpy(m.prep.transform(x[:7]))
        with torch.no_grad():
            m.net.alpha[:,3]=-12;m.net.alpha[:,21]=-12
            for body in m.net.bodies:body.head.weight.fill_(.1)
            a=m.net(tx);alt=tx.clone();alt[:,3]+=10000;alt[:,21:]+=10000
            torch.testing.assert_close(a,m.net(alt),rtol=0,atol=0)
        self.assertEqual(m.net.diagnostics()['member_active_fields'],[20,20])

    def test_query_population_parent_time_and_iron_label_isolation_reload(self):
        x,y,p=data();a=run();m=a['model'];q=x[:7].copy();q[3:]+=1e7
        np.testing.assert_array_equal(m.predict(q,p[:7])[:3],a['prediction'][:3])
        b=run(query=q)
        for k,v in m.net.state_dict().items():torch.testing.assert_close(v,b['model'].net.state_dict()[k],rtol=0,atol=0)
        alt=p[:7].copy();alt[:,1]+=900
        np.testing.assert_array_equal(m.predict(x[:7],alt)[:,1],a['prediction'][:,1])
        np.testing.assert_array_equal(a['prediction'][:,0],p[:7,0])
        yy=y.copy();yy[:,0]*=10;np.testing.assert_array_equal(run(targets=yy)['prediction'],a['prediction'])
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            path=Path(td)/'ensemble.pt';m.save(path)
            np.testing.assert_array_equal(m.predict(x[:7],p[:7]),EnsembleModel.load(path).predict(x[:7],p[:7]))

    def test_inner_truth_checkpoint_only_and_outer_stats_bootstrap_rebuilt(self):
        x,y,p=data();a=run(labels=y[:7]);b=run(labels=y[:7]+100)
        keys=['deterministic_ensemble_Time_L1','bootstrap_member_Time_L1','field_presence_cost','mean_expected_member_fields','sampled_zero_fields']
        self.assertEqual([[q.get(k) for k in keys] for q in a['curves']],[[q.get(k) for k in keys] for q in b['curves']])
        xx=x.copy();xx[:,0]+=2;yy=y.copy();yy[:,1]*=1.2;c=run(inputs=xx,targets=yy)
        self.assertAlmostEqual(c['model'].center,float(np.median(np.log(yy[:,1]))))
        self.assertNotEqual(c['model'].prep.center[0],a['model'].prep.center[0])
        self.assertEqual(c['model'].bootstrap_digest,a['model'].bootstrap_digest)
        z=fit_predict({'width':16,'latent':8,'members':2},x[:30],y[:30],p[:30],x[:7],p[:7],NAMES,53,selected_settings={'epochs':0})
        self.assertNotEqual(z['model'].bootstrap_digest,a['model'].bootstrap_digest)

    def test_open_gates_ignore_draws_and_member_only_changes_gradient(self):
        x,y,p=data();a=run({'gate_mode':'open'},epochs=0);m=a['model'];tx=torch.from_numpy(m.prep.transform(x))
        with torch.no_grad():
            for body in m.net.bodies:body.head.weight.fill_(.1)
            torch.testing.assert_close(m.net(tx,torch.zeros(2,22)),m.net(tx,torch.ones(2,22)),rtol=0,atol=0)
        _,s=objective(m,tx,torch.tensor(y[:,1],dtype=torch.float32),torch.ones(len(x),2),torch.zeros(2,22))
        self.assertEqual(s['field_presence_cost'],0);self.assertEqual(s['mean_expected_member_fields'],22)
        self.assertGreater(np.abs(run()['prediction'][:,1]-run({'coupled':False})['prediction'][:,1]).max(),1e-6)

    def test_nominal_rename_zero_origin_budgets_cancel(self):
        x,y,p=data();a=run();renamed=x.copy();renamed[:,-1]=10+10*x[:,-1]
        np.testing.assert_array_equal(a['prediction'],run(inputs=renamed)['prediction'])
        z=run(epochs=0);np.testing.assert_allclose(z['prediction'][:,1],np.exp(np.median(np.log(y[:,1]))),rtol=1e-6)
        for c in [{'members':1},{'gate_mode':'unknown'},{'temperature':0},{'field_cost':-1},{'query_teacher':True}]:
            with self.assertRaises(ValueError):run(c)
        with self.assertRaises(ValueError):run(epochs=301)
        def stop():raise RuntimeError('cancel')
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            fit_predict({},x,y,p,x[:7],p[:7],NAMES,53,selected_settings={'epochs':1},callback=stop)

if __name__=='__main__':unittest.main()
