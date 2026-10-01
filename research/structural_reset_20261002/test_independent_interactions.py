"""Small synthetic mechanism checks; no official training runs."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from independent_interactions import IndependentInteractions, fit_predict


class MechanismTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        self.x = rng.normal(size=(72, 22)); self.x[:, 21] = rng.integers(0, 3, 72)
        self.names = ['field_' + str(j) for j in range(21)] + ['spout_no']
        self.y = np.column_stack([100 + 20*self.x[:, 0]*self.x[:, 1], 50 + 10*self.x[:, 2]])
        self.cfg = {'width': 2, 'hidden': 16, 'max_epochs': 8, 'aux_weight': .01}

    def run_fit(self):
        return fit_predict(self.cfg, self.x[:56], self.y[:56], np.zeros((56, 2)),
                           self.x[56:], np.zeros((16, 2)), self.names, 7, selection_y=self.y[56:])

    def test_parameters_train_and_roundtrip(self):
        original = IndependentInteractions({'width': 2, 'hidden': 16}, self.names, 7)
        original.initialize(self.x[:56], self.y[:56])
        initial = {k: v.clone() for k, v in original.net.named_parameters()}
        result = self.run_fit(); model = result['model']
        for name in ('frequency', 'linear', 'trunk.0.weight', 'shared.weight', 'heads.0.0.weight', 'heads.1.0.weight', 'decoder.weight'):
            self.assertFalse(torch.equal(initial[name], dict(model.net.named_parameters())[name]), name)
        self.assertEqual(torch.get_num_threads(), 1)
        np.testing.assert_array_equal(model.predict(self.x[56:], np.full((16, 2), 1e9)), result['prediction'])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.joblib'; model.save(path)
            np.testing.assert_array_equal(IndependentInteractions.load(path).predict(self.x[56:]), result['prediction'])
        self.assertEqual(result['prediction'].shape, (16, 2))

    def test_fixed_refit_and_fit_only_state(self):
        result = self.run_fit()
        refit = fit_predict(self.cfg, self.x[:56], self.y[:56], None, self.x[56:], None,
                            self.names, 7, selected_settings=result['selected_settings'])
        np.testing.assert_array_equal(refit['prediction'], result['prediction'])
        changed = fit_predict(self.cfg, self.x[:56], self.y[:56], None, self.x[56:] + 1000, None,
                              self.names, 7, selected_settings=result['selected_settings'])
        np.testing.assert_array_equal(changed['model'].location, refit['model'].location)
        np.testing.assert_array_equal(changed['train_prediction'], refit['train_prediction'])
        self.assertTrue(1 <= result['selected_settings']['epochs'] <= 8)

    def test_guards(self):
        with self.assertRaises(ValueError):
            fit_predict(self.cfg, self.x, self.y, None, self.x, None, self.names, 7)
        with self.assertRaises(ValueError):
            fit_predict({**self.cfg, 'max_epochs': 201}, self.x, self.y, None, self.x, None, self.names, 7, selection_y=self.y)
        result = self.run_fit()
        with self.assertRaises(ValueError):
            fit_predict(self.cfg, self.x, self.y, None, self.x, None, self.names, 7,
                        selection_y=self.y, selected_settings=result['selected_settings'])
        with self.assertRaises(ValueError):
            fit_predict({**self.cfg, 'width': 3}, self.x, self.y, None, self.x, None, self.names, 7,
                        selected_settings=result['selected_settings'])


if __name__ == '__main__': unittest.main()
