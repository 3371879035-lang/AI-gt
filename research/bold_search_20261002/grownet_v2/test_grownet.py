"""Tiny engineering tests of isolation and genuine structural growth."""
import pickle
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1]))
from grownet_model import create


class GrowNetChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(32)
        self.x = rng.normal(size=(28, 22))
        self.y = np.c_[300*np.exp(.05*self.x[:, 0]), 120*np.exp(.06*self.x[:, 1])]
        self.sx = rng.normal(size=(7, 22))
        self.sy = np.c_[300*np.exp(.05*self.sx[:, 0]), 120*np.exp(.06*self.sx[:, 1])]
        self.cfg = dict(base='affine', width=8, weak_epochs=2, corrective_epochs=2,
                        max_stages=3, batch_size=14, corrective=True)

    def test_fixed_ignores_all_selection(self):
        a, b = create(self.cfg), create(self.cfg)
        a.fit(self.x, self.y, (self.sx, self.sy), fixed=3, seed=6)
        b.fit(self.x, self.y, (self.sx*1e6, self.sy*99), fixed=3, seed=6)
        np.testing.assert_array_equal(a.predict(self.sx), b.predict(self.sx))
        self.assertFalse(a.history['selection_used'])
        self.assertEqual(len(a.nets), 3)

    def test_selection_trajectory_independent_of_query_targets(self):
        a, b = create(self.cfg), create(self.cfg)
        ra = a.fit(self.x, self.y, (self.sx, self.sy), seed=6)
        rb = b.fit(self.x, self.y, (self.sx*3, self.sy*99), seed=6)
        self.assertEqual([r['training'] for r in ra['curves']], [r['training'] for r in rb['curves']])
        np.testing.assert_array_equal(a.center, b.center)
        np.testing.assert_array_equal(a.scale, b.scale)
        np.testing.assert_array_equal(a.affine, b.affine)

    def test_corrective_changes_old_learners_and_growth_has_previous_representation(self):
        a = create(self.cfg)
        r = a.fit(self.x, self.y, fixed=3, seed=6)
        self.assertEqual([v['step'] for v in r['curves']], [0, 1, 2, 3])
        self.assertGreater(r['curves'][2]['global_corrective_old_weights_l2_change'], 0)
        self.assertEqual(a.nets[0].first.in_features, 22)
        self.assertEqual(a.nets[1].first.in_features, 30)

    def test_pickle_exact_positive(self):
        a = create(dict(self.cfg, corrective_loss='wmape'))
        a.fit(self.x, self.y, fixed=2, seed=6)
        b = pickle.loads(pickle.dumps(a))
        p = a.predict(self.sx)
        self.assertTrue(np.isfinite(p).all() and (p > 0).all())
        np.testing.assert_array_equal(p, b.predict(self.sx))

    def test_zero_stage_exact_base(self):
        a = create(self.cfg)
        r = a.fit(self.x, self.y, fixed=0, seed=6)
        self.assertEqual(r['steps'], 0)
        self.assertEqual(len(a.nets), 0)
        self.assertEqual(len(r['curves']), 1)

    def test_gp_base_does_not_change_when_weak_models_grow(self):
        cfg = dict(self.cfg, base='gp', base_steps=0)
        a, b = create(cfg), create(cfg)
        a.fit(self.x, self.y, fixed=0, seed=6)
        b.fit(self.x, self.y, fixed=2, seed=6)
        np.testing.assert_array_equal(a.predict(self.sx), a.gp.predict(self.sx))
        np.testing.assert_array_equal(a.gp.predict(self.sx), b.gp.predict(self.sx))


if __name__ == '__main__':
    unittest.main()
