"""Check real parameter-freezing boundaries and nested refit determinism."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('frozen_under_test',root/'frozen_energy.py')
frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)


class FrozenEnergyTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(761);self.x=rng.normal(size=(40,8));self.qx=rng.normal(size=(12,8))
        self.parent=np.column_stack([500*np.exp(.09*self.x[:,0]),125*np.exp(.09*self.x[:,1])])
        self.qparent=np.column_stack([500*np.exp(.09*self.qx[:,0]),125*np.exp(.09*self.qx[:,1])])
        self.y=self.parent*np.array([1.07,.94]);self.names=[str(i) for i in range(8)]
        self.config={'origin':'independent','attention':True,'dim':8,'target_steps':3,'task_weights':[1,1],
            'teacher_mode':'force','learn_reliability':True,'batch_size':40,'eval_every':1,
            'physical_parameter_scope':'readout','lr':.002}

    def fit(self,scope,physical_epochs):
        cfg={**self.config,'physical_parameter_scope':scope}
        settings={'distill_epochs':2,'energy_epochs':2,'epochs':physical_epochs,
            'origin':'independent','teacher_mode':'force','target_steps':3,'physical_parameter_scope':scope}
        return frozen.fit_predict(cfg,self.x,self.y,self.parent,self.qx,self.qparent,self.names,761,
            selected_settings=settings)

    def check_scope(self,scope,allowed):
        before=self.fit(scope,0)['model'].network.state_dict()
        trained=self.fit(scope,4)
        after=trained['model'].network.state_dict();changed=[]
        for name in before:
            if not name.startswith(allowed):self.assertTrue(torch.equal(before[name],after[name]),name)
            elif not torch.equal(before[name],after[name]):changed.append(name)
        self.assertTrue(changed,'Readout must actually learn, not silently stay frozen')
        self.assertEqual(trained['selected_iterations'],8)
        self.assertTrue(all(r['parameter_scope']==scope for r in trained['curves'] if r['phase']=='physical'))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.pt';trained['model'].save(path)
            loaded=frozen.FrozenPhysicalCoding.load(path)
            np.testing.assert_array_equal(loaded.predict(self.qx,self.qparent),trained['prediction'])

    def test_readout_preserves_complete_energy_function(self):
        self.check_scope('readout',('initial_head.',))

    def test_target_heads_preserve_encoder_curvature_and_reliability(self):
        self.check_scope('target_heads',('initial_head.','shared_target.','group_target_heads.'))

    def test_refit_scope_mismatch_rejected(self):
        settings={'distill_epochs':1,'energy_epochs':1,'epochs':1,'physical_parameter_scope':'target_heads'}
        with self.assertRaisesRegex(ValueError,'scope mismatch'):
            frozen.fit_predict(self.config,self.x,self.y,self.parent,self.qx,self.qparent,self.names,761,selected_settings=settings)

    def test_independent_prediction_does_not_need_query_teacher_values(self):
        original=self.fit('readout',4)
        settings=original['selected_settings']
        changed=frozen.fit_predict(self.config,self.x,self.y,self.parent,self.qx,self.qparent*3,
            self.names,761,selected_settings=settings)
        np.testing.assert_array_equal(original['prediction'],changed['prediction'])


if __name__=='__main__':unittest.main()
