"""Mechanism gradients, learned-artifact replay, and fixed-refit isolation."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
R=module('reliable_energy');Q=module('rational_models')


class NewStructureTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(432)
        self.x=rng.normal(size=(64,8))
        self.p=np.column_stack([800*np.exp(.1*self.x[:,0]),130*np.exp(.09*self.x[:,1])])
        self.y=self.p*np.exp(rng.normal(0,.02,(64,2)))
        self.names=[f'f{i}' for i in range(8)]

    def test_reliability_is_normalized_positive_and_force_trains_new_parameters(self):
        cfg={'dim':8,'attention':True,'origin':'independent','task_weights':[1,1],'learn_reliability':True}
        m=R.ReliableEnergyCoding(cfg,self.names,11);m.initialize(self.x,self.y,self.p)
        with torch.no_grad():
            m.network.reliability[-1].weight.normal_(0,.2)
            for head in m.network.group_target_heads:head.weight.normal_(0,.03)
        x=torch.from_numpy(m.transform(self.x,self.p));z=m.network.encode(x)
        t=torch.from_numpy(m.teacher_coordinates(self.p,len(x)))
        w=m.network.group_reliability(z,t)
        torch.testing.assert_close(w.sum(1),torch.ones(len(x)))
        self.assertTrue((w>=.1/z.shape[1]).all())
        force=m.network.teacher_force_loss(x,t,torch.Generator().manual_seed(3));force.backward()
        for part in ('shared_target','reliability'):
            grads=[p.grad for n,p in m.network.named_parameters() if part in n and p.grad is not None]
            self.assertTrue(any(g.abs().sum()>0 for g in grads),part)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.network.parameters() if p.grad is not None))

    def test_uniform_control_removes_reliability_without_disabling_shared_input(self):
        m=R.ReliableEnergyCoding({'dim':8,'learn_reliability':False},self.names,11)
        m.initialize(self.x,self.y,self.p)
        x=torch.from_numpy(m.transform(self.x));z=m.network.encode(x);t=m.network.initial_target(x,z)
        torch.testing.assert_close(m.network.group_reliability(z,t),torch.full(z.shape[:2],.25))
        self.assertFalse(any('reliability' in n for n,p in m.network.named_parameters()))
        with torch.no_grad():m.network.shared_target.weight[0,0]=.4
        self.assertGreater((m.network.initial_target(x,z)-t).abs().max(),0)

    def test_new_energy_preserves_all_shared_same_seed_initial_parameters(self):
        cfg={'dim':8,'attention':True,'learn_reliability':False}
        parent=R.teacher.TeacherEnergyCoding(cfg,self.names,11)
        child=R.ReliableEnergyCoding(cfg,self.names,11)
        parent.initialize(self.x,self.y,self.p);child.initialize(self.x,self.y,self.p)
        for name,value in parent.network.state_dict().items():
            torch.testing.assert_close(value,child.network.state_dict()[name],atol=0,rtol=0)
        self.assertEqual(child.network.shared_target.weight.abs().sum(),0)

    def test_reliable_save_load_and_same_checkpoint_steps(self):
        cfg={'dim':8,'attention':True,'eval_every':1,'batch_size':64}
        settings={'distill_epochs':2,'energy_epochs':2,'epochs':2}
        fit=R.fit_predict(cfg,self.x[:48],self.y[:48],self.p[:48],self.x[48:],self.p[48:],self.names,11,selected_settings=settings)
        m=fit['model']
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'model.pt';m.save(p);restored=R.ReliableEnergyCoding.load(p)
            np.testing.assert_array_equal(restored.predict(self.x[48:]),fit['prediction'])
        for k in (0,1,3):
            pred,trace=m.predict_with_steps(self.x[48:],steps=k,diagnostics=True)
            self.assertEqual(len(trace),k+1);self.assertTrue(np.isfinite(pred).all() and (pred>0).all())

    def test_rational_pair_numerator_and_denominator_parameter_gradients(self):
        net=Q.RationalNetwork(8,{'rank':3,'rational':True})
        x=torch.from_numpy(self.x.astype('float32'))
        with torch.no_grad():net.head.weight.normal_(0,.1)
        net(x).square().mean().backward()
        self.assertGreater(net.denominator.weight.grad.abs().sum(),0)
        self.assertGreater(net.factors.grad.abs().sum(),0)
        single=Q.RationalNetwork(1,{'rank':3,'rational':True})
        torch.testing.assert_close(single.interaction_basis(x[:,:1]),torch.zeros(len(x),3),atol=1e-8,rtol=1e-5)

    def test_rational_fixed_refit_query_labels_ignored_and_save_load_exact(self):
        cfg={'origin':'independent','task_weights':[1,1],'eval_every':1,'batch_size':64,'rational':True}
        args=(cfg,self.x[:48],self.y[:48],self.p[:48],self.x[48:],self.p[48:],self.names,11)
        fit=Q.fit_predict(*args,selected_settings={'epochs':3})
        altered=Q.fit_predict(*args,selection_y=np.full_like(self.y[48:],np.nan),selected_settings={'epochs':3})
        np.testing.assert_array_equal(fit['prediction'],altered['prediction'])
        np.testing.assert_allclose(fit['model'].mean,self.x[:48].mean(0))
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'model.pt';fit['model'].save(p)
            np.testing.assert_array_equal(Q.RationalModel.load(p).predict(self.x[48:]),fit['prediction'])

    def test_rational_parent_control_inherits_iron_and_frozen_class_is_enforced(self):
        cfg={'origin':'parent','task_weights':[0,1],'rational':False}
        args=(cfg,self.x[:48],self.y[:48],self.p[:48],self.x[48:],self.p[48:],self.names,11)
        fit=Q.fit_predict(*args,selected_settings={'epochs':0})
        np.testing.assert_array_equal(fit['prediction'][:,0],self.p[48:,0])
        np.testing.assert_allclose(fit['prediction'][:,1],self.p[48:,1],rtol=1e-6)
        with self.assertRaises(ValueError):Q.fit_predict(*args,selected_settings={'epochs':0,'rational':True})


if __name__=='__main__':unittest.main()
