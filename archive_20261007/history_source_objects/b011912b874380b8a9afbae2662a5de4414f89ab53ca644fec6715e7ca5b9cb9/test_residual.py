"""Tiny input-contract tests only; supplied synthetic baselines are not OOF evidence."""
import pickle
import unittest
import numpy as np
from residual_model import create


def fixture():
    rng = np.random.default_rng(846)
    raw = rng.normal(size=(26, 22))
    bt = 120 * np.exp(.02 * raw[:, 5])
    bi = 350 * np.exp(.03 * raw[:, 0])
    base = np.column_stack((bi, bt))
    y = base * np.exp(np.column_stack((.01 * raw[:, 3], .015 * raw[:, 17])))
    x = np.column_stack((raw, base))
    return x[:20], y[:20], x[20:], y[20:]


class ResidualPriorChecks(unittest.TestCase):
    def test_actual_T2_control_and_zero_checkpoint_preserve_values_and_dtype(self):
        x, y, q, qy = fixture()
        for method in ('t2_control', 'random_head', 'random_full', 'imq_function'):
            model = create(dict(method=method, width=4))
            info = model.fit(x.astype(np.float32), y, fixed=0, seed=3)
            predicted = model.predict(q.astype(np.float32))
            self.assertEqual(predicted.dtype, np.float32)
            np.testing.assert_array_equal(predicted, q.astype(np.float32)[:, -2:])
            self.assertEqual(info['steps'], 0)

    def test_fixed_does_not_read_any_selection(self):
        x, y, q, qy = fixture()
        for method in ('random_head', 'random_full', 'imq_function'):
            a, b = create(dict(method=method, width=4)), create(dict(method=method, width=4))
            ra = a.fit(x, y, fixed=2, selection=(q, qy), seed=2)
            b.fit(x, y, fixed=2, selection={'malformed_and_must_not_be_read': None}, seed=2)
            np.testing.assert_array_equal(a.predict(q), b.predict(q))
            self.assertTrue(ra['fixed_ignores_selection'])
            self.assertFalse(any('selection' in c for c in ra['curves']))

    def test_selection_only_changes_checkpoint(self):
        x, y, q, qy = fixture()
        cfg = dict(method='random_full', width=4, max_steps=10)
        a, b = create(cfg), create(cfg)
        ra = a.fit(x, y, selection=(q, qy), seed=7)
        changed = q.copy()
        changed[:, :22] *= 100
        changed[:, -2:] *= 3
        rb = b.fit(x, y, selection=(changed, qy * 9), seed=7)
        self.assertEqual([r['training'] for r in ra['curves']], [r['training'] for r in rb['curves']])
        np.testing.assert_array_equal(a.center, b.center)
        np.testing.assert_array_equal(a.scale, b.scale)
        for pa, pb in zip(a.teacher.parameters(), b.teacher.parameters()):
            np.testing.assert_array_equal(pa.detach().numpy(), pb.detach().numpy())

    def test_all_priors_positive_pickle_and_source_honesty(self):
        x, y, q, qy = fixture()
        for method in ('random_head', 'random_full', 'imq_function'):
            model = create(dict(method=method, width=4))
            info = model.fit(x, y, fixed=2, seed=5)
            p = model.predict(q)
            self.assertEqual(p.shape, (len(q), 2))
            self.assertTrue(np.isfinite(p).all() and (p > 0).all())
            np.testing.assert_array_equal(p, pickle.loads(pickle.dumps(model)).predict(q))
            self.assertFalse(info['baseline_provenance_checked_by_model'])
            self.assertTrue(info['supplied_baseline_requires_row_excluded_FIT'])

    def test_input_contract_rejects_missing_or_nonpositive_baseline(self):
        x, y, q, qy = fixture()
        model = create(dict(method='t2_control'))
        for changed in (x[:, :22], np.c_[x[:, :22], np.zeros((len(x), 2))]):
            with self.assertRaises(ValueError):
                model.fit(changed, y)


if __name__ == '__main__':
    unittest.main(verbosity=2)
