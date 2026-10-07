"""Engineering-only synthetic tests; these rows are never scored as research."""
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orthogonal_residual import OrthogonalResidual, fit_predict


class OrthogonalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2001)
        self.x = rng.normal(size=(80, 4))
        self.qx = rng.normal(size=(14, 4))
        self.names = ['air_volume', 'oxygen', 'coal_rate', 'spout_no']
        self.p = np.column_stack([500 + 10 * self.x[:, 0], 125 + 3 * self.x[:, 1]])
        self.qp = np.column_stack([500 + 10 * self.qx[:, 0], 125 + 3 * self.qx[:, 1]])
        self.y = self.p.copy()
        self.y[:, 1] += 1.5 * self.x[:, 0] + .3 * self.x[:, 0] * self.x[:, 1]
        self.cfg = {'family': 'orthogonal_residual', 'interactions': True}
        self.fixed = {'epochs': 1, 'regularization': .001, 'mixture': .5}

    def fit(self, query=None):
        return fit_predict(self.cfg, self.x, self.y, self.p,
                           self.qx if query is None else query, self.qp,
                           self.names, 1, selected_settings=self.fixed)

    def test_query_never_changes_training_and_save_load_matches(self):
        original = self.fit()
        perturbed = self.fit(self.qx * 100)
        np.testing.assert_array_equal(original['model'].coefficients, perturbed['model'].coefficients)
        np.testing.assert_array_equal(original['model'].location, perturbed['model'].location)
        np.testing.assert_array_equal(original['prediction'][:, 0], self.qp[:, 0])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'model.joblib'
            original['model'].save(path)
            restored = OrthogonalResidual.load(path)
            np.testing.assert_array_equal(original['prediction'], restored.predict(self.qx, self.qp))

    def test_cross_functions_are_train_orthogonal(self):
        model = OrthogonalResidual(self.cfg, self.names)
        design = model.fit_basis(self.x, self.p)
        main = model.main(self.x, self.p)
        cross = design[:, main.shape[1]:]
        self.assertGreater(cross.shape[1], 0)
        np.testing.assert_allclose(main.T @ cross, 0, atol=1e-8)

    def test_outer_labels_are_rejected_and_zero_epoch_retains_parent(self):
        with self.assertRaisesRegex(ValueError, 'query labels'):
            fit_predict(self.cfg, self.x, self.y, self.p, self.qx, self.qp, self.names,
                        1, selected_settings=self.fixed, selection_y=self.qp)
        result = fit_predict(self.cfg, self.x, self.y, self.p, self.qx, self.qp, self.names,
                             1, selected_settings={'epochs': 0, 'mixture': 0.0})
        np.testing.assert_array_equal(result['prediction'], self.qp)


if __name__ == '__main__':
    unittest.main()
