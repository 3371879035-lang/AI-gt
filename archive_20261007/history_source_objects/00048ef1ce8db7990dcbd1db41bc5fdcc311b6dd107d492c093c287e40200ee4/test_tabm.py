"""Small engineering checks; they do not establish score generalization."""
import pickle
import unittest
import numpy as np
from tabm_model import create, suggested_configs


class TabMChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(31)
        self.x = rng.normal(size=(32, 22))
        self.y = np.c_[300 * np.exp(.05 * self.x[:, 0]), 120 * np.exp(.07 * self.x[:, 1])]
        self.sx = rng.normal(size=(9, 22))
        self.sy = np.c_[300 * np.exp(.05 * self.sx[:, 0]), 120 * np.exp(.07 * self.sx[:, 1])]
        self.cfg = dict(members=4, width=16, max_steps=3, check_every=1, batch_size=16)

    def state(self, model):
        return {k: v.detach().numpy().copy() for k, v in model.net.state_dict().items()}

    def test_fixed_ignores_selection_features_and_targets(self):
        a, b = create(self.cfg), create(self.cfg)
        a.fit(self.x, self.y, (self.sx, self.sy), fixed=3, seed=8)
        b.fit(self.x, self.y, (self.sx * 100, self.sy * 99), fixed=3, seed=8)
        for key, value in self.state(a).items():
            np.testing.assert_array_equal(value, self.state(b)[key])
        np.testing.assert_array_equal(a.predict(self.sx), b.predict(self.sx))

    def test_selection_does_not_change_training_trajectory(self):
        a, b = create(self.cfg), create(self.cfg)
        ra = a.fit(self.x, self.y, (self.sx, self.sy), seed=8)
        rb = b.fit(self.x, self.y, (self.sx, self.sy * 50), seed=8)
        self.assertEqual([r['training'] for r in ra['curves']], [r['training'] for r in rb['curves']])
        self.assertEqual([r['training_objective'] for r in ra['curves']], [r['training_objective'] for r in rb['curves']])

    def test_preprocessing_fit_only(self):
        cfg = dict(self.cfg, piecewise=True)
        a, b = create(cfg), create(cfg)
        a.fit(self.x, self.y, (self.sx, self.sy), seed=8)
        b.fit(self.x, self.y, (self.sx * 100, self.sy * 50), seed=8)
        for key in ('center', 'scale', 'units', 'log_offset', 'knots', 'widths'):
            np.testing.assert_array_equal(getattr(a.rep, key), getattr(b.rep, key))

    def test_member_diversity_and_shared_weights(self):
        a = create(self.cfg)
        a.fit(self.x, self.y, fixed=0, seed=8)
        p = a.member_predictions(self.sx)
        self.assertEqual(a.net.layer1.weight.ndim, 2)
        self.assertEqual(a.net.layer1.r.shape[0], 4)
        self.assertGreater(float(np.std(p, axis=1).mean()), 1e-5)
        np.testing.assert_allclose(a.predict(self.sx), p.mean(1), rtol=0, atol=0)

    def test_pickle_prediction_exact(self):
        a = create(dict(self.cfg, coords='joint'))
        r = a.fit(self.x, self.y, fixed=3, seed=8)
        self.assertEqual(r['steps'], 3)
        b = pickle.loads(pickle.dumps(a))
        np.testing.assert_array_equal(a.predict(self.sx), b.predict(self.sx))

    def test_all_configurations_finite_and_fixed_epochs(self):
        for cfg in suggested_configs():
            a = create(dict(cfg, width=16))
            r = a.fit(self.x, self.y, fixed=2, seed=9)
            self.assertEqual(r['steps'], 2)
            self.assertFalse(r['selection_used'])
            self.assertEqual(r['curves'][-1]['step'], 2)
            self.assertTrue(np.isfinite(a.predict(self.sx)).all())
            self.assertTrue((a.predict(self.sx) > 0).all())


if __name__ == '__main__':
    unittest.main()
