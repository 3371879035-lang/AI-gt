"""Synthetic shared representation and exact gradient-boundary contracts."""
from pathlib import Path
import copy
import json
import tempfile
import time
import unittest
import numpy as np
import torch
import hidden_innovation_supervision as child
from synthetic_fixture import fixture,NAMES

HERE=Path(__file__).resolve().parent

class Contracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.temp=tempfile.TemporaryDirectory(dir=HERE)
        self.c,self.x,self.y,self.p,self.q,self.qp=fixture(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def fixed(self,arm='innovation_joint',labels=None,query=None):
        c={**self.c,'arm':arm};settings={k:c[k] for k in child.DEFAULTS}
        settings.update(epochs=2,auxiliary_epochs=2,auxiliary_ready=True)
        return child.fit_predict(c,self.x,self.y if labels is None else labels,self.p,
            self.q if query is None else query,self.qp,NAMES,991,selected_settings=settings)
    def test_Time_only_and_detached_trajectories_bitwise(self):
        control=self.fixed('time_only');detached=self.fixed('innovation_detached')
        np.testing.assert_array_equal(control['prediction'],detached['prediction'])
        for a,b in zip(control['model'].body.net.parameters(),detached['model'].body.net.parameters()):
            self.assertTrue(torch.equal(a,b))
        self.assertGreater(abs(control['model'].auxiliary_prediction(self.q)-detached['model'].auxiliary_prediction(self.q)).mean(),1e-8)
    def test_Iron_target_changes_Time_only_via_joint_boundary(self):
        changed=self.y.copy();changed[:,0]+=15*np.sin(self.x[:,0]*2)
        a=self.fixed('time_only');b=self.fixed('time_only',changed)
        np.testing.assert_array_equal(a['prediction'],b['prediction'])
        a=self.fixed();b=self.fixed(labels=changed)
        self.assertGreater(abs(a['prediction'][:,1]-b['prediction'][:,1]).mean(),1e-8)
    def test_auxiliary_shared_gradients_reach_real_message_and_bodies(self):
        result=self.fixed();model=result['model'];model.body.net.eval()
        for p in model.body.net.parameters():p.grad=None
        _,features=child.shared_forward(model.body.net,model.body.net.inputs(self.x),model.body.raw(self.x))
        residual=torch.tensor(self.y[:,0]-self.p[:,0],dtype=torch.float64)
        loss=(model.auxiliary(features)-residual).abs().mean();loss.backward()
        self.assertGreater(float(model.body.net.message.in_proj_weight.grad.abs().sum()),0.)
        self.assertTrue(all(float(e.backbone[0].weight.grad.abs().sum())>0 for e in model.body.net.experts))
        self.assertTrue(all(float(l.weight.grad.abs().sum())>0 for l in model.body.net.lift))
        # Auxiliary decoder has no path through existing median heads.
        self.assertTrue(all(e.median_head.weight.grad is None for e in model.body.net.experts))
    def test_serve_query_scope_and_complete_serialization(self):
        a=self.fixed();q=self.q.copy();q[1:]*=100;b=self.fixed(query=q)
        np.testing.assert_array_equal(a['prediction'][0],b['prediction'][0])
        path=Path(self.temp.name)/'model.pt';a['model'].save(path)
        model=child.HiddenInnovationModel.load(path)
        np.testing.assert_array_equal(a['prediction'],model.predict(self.q,self.qp))
        p=self.qp.copy();p[:,1]=1e6
        np.testing.assert_array_equal(a['prediction'],model.predict(self.q,p))
        np.testing.assert_array_equal(a['prediction'][:,0],self.qp[:,0])
    def test_internal_epochs_and_explicit_epoch0_refit(self):
        c={**self.c,'arm':'innovation_joint'}
        inner=np.c_[520*np.exp(.1*self.q[:,1]),125*np.exp(.08*self.q[:,0])]
        selected=child.fit_predict(c,self.x,self.y,self.p,self.q,self.qp,NAMES,991,selection_y=inner)
        settings=selected['selected_settings'];self.assertIn(settings['epochs'],[0,1,2]);self.assertIn(settings['auxiliary_epochs'],[0,1,2])
        final=child.fit_predict(c,self.x,self.y,self.p,self.q,self.qp,NAMES,991,selected_settings=settings)
        self.assertEqual(final['selected_settings']['epochs'],settings['epochs'])
        settings={k:c[k] for k in child.DEFAULTS};settings.update(epochs=0,auxiliary_epochs=0,auxiliary_ready=False)
        zero=child.fit_predict(c,self.x,self.y,self.p,self.q,self.qp,NAMES,991,selected_settings=settings)
        self.assertFalse(zero['selected_settings']['auxiliary_enabled']);self.assertIsNone(zero['diagnostics']['first_Time_auxiliary_gradient'])
        expected=zero['model'].body.predict(self.q,self.qp)
        np.testing.assert_array_equal(zero['prediction'],expected)
        with self.assertRaises(ValueError):
            child.fit_predict(c,self.x,self.y,self.p,self.q,self.qp,NAMES,991,selection_y=inner,selected_settings=settings)

if __name__=='__main__':
    tick=time.monotonic();suite=unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(run=result.testsRun,passed=result.testsRun-len(result.errors)-len(result.failures),
        errors=len(result.errors),failures=len(result.failures),seconds=time.monotonic()-tick,
        synthetic_only=True,competition_training_started=False)
    (HERE/'ENGINEERING_TEST_REPORT.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
    raise SystemExit(not result.wasSuccessful())
