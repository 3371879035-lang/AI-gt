import pathlib
import pickle
import sys
import unittest
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from honest_model import create, recommended_configs, grow_tree


def data():
    rng = np.random.default_rng(749)
    raw = rng.normal(size=(48, 22))
    base = np.c_[500 + 15 * raw[:, 0], 125 + 5 * raw[:, 1]]
    x = np.c_[raw, base]
    y = base + np.c_[3 * (raw[:, 2] > 0), 2 * (raw[:, 3] > 0)]
    qraw = rng.normal(size=(9, 22))
    q = np.c_[qraw, 500 + 15 * qraw[:, 0], 125 + 5 * qraw[:, 1]]
    return x, y, q


class EngineeringTests(unittest.TestCase):
    def test_zero_residual_and_exact_parent(self):
        x, y, q = data()
        for cfg in recommended_configs():
            model = create(cfg)
            model.fit(x, x[:, 22:].copy(), fixed=8, seed=3)
            np.testing.assert_array_equal(model.predict(q), q[:, 22:])

    def test_honest_support_is_disjoint(self):
        x, y, q = data()
        model = create(recommended_configs()[2])
        meta = model.fit(x, y, fixed=8, seed=4)
        for forest in model.forests.values():
            for tree in forest:
                self.assertEqual(np.intersect1d(tree.partition_indices, tree.estimation_indices).size, 0)
                for support in tree.samples_by_node.values():
                    self.assertTrue(set(support).issubset(set(tree.estimation_indices)))
                    self.assertTrue(set(support).isdisjoint(set(tree.partition_indices)))
        self.assertTrue(meta['honest_structure_estimation_disjoint'])

    def test_estimation_truth_cannot_change_partitions(self):
        x, y, q = data()
        residual = y[:, 1] - x[:, 23]
        first = grow_tree(x, residual, np.random.default_rng(11), 5)
        changed = residual.copy()
        changed[first.estimation_indices] += 12345
        second = grow_tree(x, changed, np.random.default_rng(11), 5)
        np.testing.assert_array_equal(first.tree.tree_.feature, second.tree.tree_.feature)
        np.testing.assert_array_equal(first.tree.tree_.threshold, second.tree.tree_.threshold)

    def test_fixed_physically_ignores_malformed_selection(self):
        x, y, q = data()
        cfg = recommended_configs()[2]
        first, second = create(cfg), create(cfg)
        first.fit(x, y, selection=object(), fixed=8, seed=5)
        second.fit(x, y, fixed=8, seed=5)
        self.assertEqual(pickle.dumps(first, protocol=5), pickle.dumps(second, protocol=5))

    def test_selection_only_and_pickle_positive_query_reorder(self):
        x, y, q = data()
        for cfg in recommended_configs():
            model = create(cfg)
            meta = model.fit(x, y, selection=(q, q[:, 22:]), seed=6)
            best = max(meta['curves'], key=lambda row: row['selection']['score'])
            self.assertEqual(meta['steps'], best['step'])
            output = model.predict(q)
            self.assertTrue(np.isfinite(output).all() and (output > 0).all())
            restored = pickle.loads(pickle.dumps(model, protocol=5))
            np.testing.assert_array_equal(restored.predict(q), output)
            np.testing.assert_array_equal(model.predict(q[::-1])[::-1], output)

    def test_time_route_keeps_iron_exact_and_fixed_count(self):
        x, y, q = data()
        model = create(recommended_configs()[1])
        meta = model.fit(x, y, fixed=7, seed=7)
        self.assertEqual(meta['steps'], 7)
        self.assertEqual(len(model.forests[1]), 7)
        prediction = model.predict(q)
        np.testing.assert_array_equal(prediction[:, 0], q[:, 22])
        restored = pickle.loads(pickle.dumps(model, protocol=5))
        np.testing.assert_array_equal(restored.predict(q), prediction)
        np.testing.assert_array_equal(model.predict(q[::-1])[::-1], prediction)

    def test_invalid_guard_and_positive_extreme_query(self):
        x, y, q = data()
        model = create(recommended_configs()[2])
        model.fit(x, y, fixed=4)
        tiny = q.copy();tiny[:, 22:] = 1e-20
        output = model.predict(tiny)
        self.assertTrue(np.isfinite(output).all() and (output > 0).all())
        with self.assertRaises(ValueError):
            model.predict(q[:, :22])
        with self.assertRaises(ValueError):
            create(recommended_configs()[1]).fit(x, y, fixed=33)


if __name__ == '__main__':
    unittest.main()
