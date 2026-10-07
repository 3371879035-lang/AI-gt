import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joint_factor_residual import JointFactorResidual, fit_predict


class FactorTests(unittest.TestCase):
    def test_shared_factor_query_isolation_and_save_load(self):
        rng = np.random.default_rng(571)
        x = rng.normal(size=(80, 5)); qx = rng.normal(size=(8, 5))
        p = np.tile([500., 125.], (len(x), 1)); qp = np.tile([500., 125.], (len(qx), 1))
        y = p * (1+.06*np.tanh(x[:, 0])[:, None]*np.array([1., .8]))
        config = {'rank': 1}; names = list('abcde')
        fixed = {'epochs': 1, 'rank': 1, 'regularization': .001, 'mixture': .5}
        original = fit_predict(config, x, y, p, qx, qp, names, 571, selected_settings=fixed)
        changed = fit_predict(config, x, y, p, qx*10, qp, names, 571, selected_settings=fixed)
        model = original['model']
        np.testing.assert_array_equal(model.coefficients, changed['model'].coefficients)
        np.testing.assert_array_equal(model.directions, changed['model'].directions)
        correction = original['prediction']/qp-1
        self.assertGreater(float(np.abs(correction).sum()), .001)
        np.testing.assert_allclose(correction[:, 0]/model.directions[0, 0],
                                   correction[:, 1]/model.directions[1, 0], atol=1e-14)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'model.joblib'; model.save(path)
            np.testing.assert_array_equal(JointFactorResidual.load(path).predict(qx, qp), original['prediction'])
        with self.assertRaisesRegex(ValueError, 'query labels'):
            fit_predict(config, x, y, p, qx, qp, names, 571, selected_settings=fixed, selection_y=qp)


if __name__ == '__main__': unittest.main()
