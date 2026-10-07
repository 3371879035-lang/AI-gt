"""Small engineering/label-boundary tests, not competition score evidence."""
import pickle
import unittest
import numpy as np
import torch
from legacy_kernel import JointKernel as LegacyJointKernel
from robust_kernel_model import create, student_weights


def data():
    rng = np.random.default_rng(703)
    x = rng.normal(size=(34, 22))
    t = 120 * np.exp(.055 * x[:, 5] + .04 * x[:, 17] + .012 * rng.normal(size=len(x)))
    iron = 400 * np.exp(.06 * x[:, 0] + .02 * x[:, 3]) * (t / 120) ** .35
    return x[:26], np.c_[iron, t][:26], x[26:], np.c_[iron, t][26:]


class RobustKernelTests(unittest.TestCase):
    def test_gaussian_control_is_actual_legacy(self):
        x, y, q, qy = data()
        cfg = dict(method='gaussian_control', coupling='learned', kernel='imq', order=2)
        old = LegacyJointKernel(cfg)
        old.fit(x, y, fixed=2, seed=3)
        current = create(cfg)
        current.fit(x, y, fixed=2, seed=3)
        np.testing.assert_array_equal(old.predict(q), current.predict(q))

    def test_fixed_selection_outcomes_and_features_do_not_affect_models(self):
        x, y, q, qy = data()
        for method in ('gaussian_control', 'student_joint', 'wmape_decode', 'time_student'):
            cfg = dict(method=method, kernel='imq', order=2)
            a, b = create(cfg), create(cfg)
            ra = a.fit(x, y, selection=(q, qy), fixed=2, seed=1)
            rb = b.fit(x, y, selection=(q * 100, qy * 999), fixed=2, seed=1)
            np.testing.assert_array_equal(a.predict(q), b.predict(q))
            self.assertEqual(ra['steps'], rb['steps'])
            self.assertFalse(any('selection' in row for row in ra['curves']))

    def test_all_robust_mechanisms_finite_positive_pickle(self):
        x, y, q, qy = data()
        for method in ('student_joint', 'wmape_decode', 'time_student'):
            model = create(dict(method=method, kernel='imq', order=2, max_steps=10))
            info = model.fit(x, y, selection=(q, qy), seed=17)
            pred = model.predict(q)
            self.assertEqual(pred.shape, (len(q), 2))
            self.assertTrue(np.isfinite(pred).all() and (pred > 0).all())
            self.assertIn(info['steps'], (0, 10))
            self.assertTrue(all('relative_weight_mean' in row for row in info['curves']))
            np.testing.assert_array_equal(pred, pickle.loads(pickle.dumps(model)).predict(q))

    def test_student_outlier_gets_less_precision(self):
        residual = torch.tensor([0., .04, .4], dtype=torch.float64)
        weights = student_weights(residual, torch.tensor(.04, dtype=torch.float64))
        self.assertGreater(float(weights[0]), float(weights[1]))
        self.assertGreater(float(weights[1]), float(weights[2]))

    def test_fit_scale_and_knots_are_fit_only(self):
        x, y, q, qy = data()
        a, b = create(dict(method='student_joint')), create(dict(method='student_joint'))
        a.fit(x, y, fixed=1, seed=0)
        b.fit(x, y, selection=(q * 999, qy / 999), fixed=1, seed=0)
        for na, nb in zip(a.nets, b.nets):
            np.testing.assert_array_equal(na.center, nb.center)
            np.testing.assert_array_equal(na.knots.numpy(), nb.knots.numpy())


if __name__ == '__main__':
    unittest.main()
