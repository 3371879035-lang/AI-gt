"""Check dictionary fitting scope and fallback for unseen nominal values."""
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel_residual import KernelResidual, fit_predict


class KernelTests(unittest.TestCase):
    def test_train_only_dictionary_and_model_reproduction(self):
        rng = np.random.default_rng(322)
        x = rng.normal(size=(70, 4)); x[:, 3] = rng.integers(1, 4, len(x))
        qx = rng.normal(size=(9, 4)); qx[:, 3] = 99
        p = np.tile([500., 125.], (len(x), 1)); qp = np.tile([500., 125.], (len(qx), 1))
        y = p.copy(); y[:, 1] += .5 * x[:, 0] * x[:, 1]
        args = ({'nominal_experts': True}, x, y, p, qx, qp, ['a', 'b', 'c', 'spout_no'], 322)
        settings = {'epochs': 1, 'regularization': .001, 'mixture': .5}
        original = fit_predict(*args, selected_settings=settings)
        changed = fit_predict(*args[:4], qx * 10, *args[5:], selected_settings=settings)
        model = original['model']
        np.testing.assert_array_equal(model.landmarks, changed['model'].landmarks)
        np.testing.assert_array_equal(model.coefficients, changed['model'].coefficients)
        basis = model.design(qx, qp)
        self.assertTrue(np.isfinite(basis).all())
        self.assertTrue(np.any(basis[:, 1:1+len(model.landmarks)] > 0))
        np.testing.assert_array_equal(basis[:, 1+len(model.landmarks):], 0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'model.joblib'; model.save(path)
            loaded = KernelResidual.load(path)
            np.testing.assert_array_equal(loaded.predict(qx, qp), original['prediction'])


if __name__ == '__main__': unittest.main()
