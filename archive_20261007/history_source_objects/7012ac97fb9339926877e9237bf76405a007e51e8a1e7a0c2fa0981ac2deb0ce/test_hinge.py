"""Small synthetic engineering tests, not evidence of competition performance."""
import copy
import pickle
import unittest
import numpy as np
from threadpoolctl import threadpool_info
from hinge_model import create, recommended_configs, _Graph


def data():
    rng = np.random.default_rng(81)
    grid = np.linspace(-1.5, 1.5, 10)
    a, b = np.meshgrid(grid, grid)
    raw = np.zeros((100, 22)); raw[:, 0] = a.ravel(); raw[:, 1] = b.ravel()
    # A known locally active two-field signal used only to exercise graph growth.
    local = np.maximum(raw[:, 0], 0)*np.maximum(raw[:, 1]-.1, 0)
    other = np.maximum(.3-raw[:, 0], 0)
    y = np.column_stack((800*np.exp(.45*local+.04*other),
                         120*np.exp(.65*local+.07*other)))
    base = np.broadcast_to([800., 120.], y.shape).copy()
    return np.column_stack((raw, base)), y


def cfg(kind='shared_direct', **changes):
    out = dict(kind=kind, max_steps=4, max_order=3, knot_candidates=3,
               parent_cap=5, global_shortlist=3, prune_shortlist=5,
               prune_rounds=3, ridge=1e-6, term_penalty=1e-6)
    out.update(changes)
    return out


class Checks(unittest.TestCase):
    def test_01_knots_and_multifield_are_fit_discovered(self):
        x, y = data(); m = create(cfg()); r = m.fit(x, y, fixed=4)
        events = [e for trace in m.search_trace for e in trace]
        self.assertTrue(any(e['event'] == 'grew' for e in events))
        nodes = m.parameters['nodes'][0]
        self.assertTrue(any(len(n['factors']) >= 2 for n in nodes))
        self.assertTrue(all(n['support_left'] >= 6 and n['support_right'] >= 6 for n in nodes))
        self.assertEqual(r['steps'], 4)

    def test_02_selection_never_changes_whole_fit_trajectory(self):
        x, y = data(); a = create(cfg(max_steps=2)); b = create(cfg(max_steps=2))
        ar = a.fit(x, y, selection=(x[:25], y[:25]))
        br = b.fit(x, y, selection=(x[:25], y[:25]*1.3))
        self.assertEqual(a.search_trace, b.search_trace)
        for ca, cb in zip(ar['curves'], br['curves']):
            self.assertEqual(ca['training'], cb['training'])
            self.assertEqual(ca['active_hinges'], cb['active_hinges'])

    def test_03_fixed_physically_ignores_malformed_selection(self):
        x, y = data(); a = create(cfg()); b = create(cfg())
        a.fit(x, y, fixed=2, selection=object()); b.fit(x, y, fixed=2)
        np.testing.assert_array_equal(a.predict(x), b.predict(x))
        self.assertEqual(a.search_trace, b.search_trace)
        selected = create(cfg(max_steps=3))
        chosen = selected.fit(x, y, selection=(x[:30], y[:30]))['steps']
        replayed = create(cfg(max_steps=3))
        replayed.fit(x, y, fixed=chosen, selection=object())
        np.testing.assert_array_equal(selected.predict(x), replayed.predict(x))

    def test_04_direct_ignores_nan_and_changed_t2_slots(self):
        x, y = data(); changed = x.copy(); changed[:, 22:] = np.nan
        for kind in ('linear_direct', 'shared_direct', 'task_direct', 'rate_time'):
            a = create(cfg(kind, max_steps=1)); b = create(cfg(kind, max_steps=1))
            a.fit(x, y, fixed=1 if kind != 'linear_direct' else 0)
            b.fit(changed, y, fixed=1 if kind != 'linear_direct' else 0)
            np.testing.assert_array_equal(a.predict(x), b.predict(changed))

    def test_05_real_deletion_improves_fit_penalized_objective(self):
        x, _ = data(); z = x[:, :22]; target = (.1*z[:, [0]])
        g = _Graph(z, target, cfg(term_penalty=.01))
        parent = {'uid': 0, 'parent': -1, 'factors': ((0, 0., 1),), 'scale': 1.}
        child = {'uid': 1, 'parent': 0, 'factors': ((0, 0., 1),(1, 0., 1)), 'scale': 1.}
        g.nodes = [parent, child]; g.coef, g.objective = g.refit(g.nodes)
        before = g.objective; g.prune()
        self.assertLess(g.objective, before)
        self.assertTrue(any(e['event'] == 'deletion_compared' for e in g.events))
        self.assertTrue(any(e['event'] == 'deleted' for e in g.events))
        ids = {n['uid'] for n in g.nodes}
        self.assertTrue(all(n['parent'] == -1 or n['parent'] in ids for n in g.nodes))

    def test_06_parent_deletion_closes_descendants(self):
        x, _ = data(); g = _Graph(x[:, :22], x[:, [0]], cfg())
        g.nodes = [{'uid': 0, 'parent': -1}, {'uid': 1, 'parent': 0},
                   {'uid': 2, 'parent': 1}, {'uid': 3, 'parent': -1}]
        self.assertEqual(g.deletion_group(0), {0, 1, 2})

    def test_07_pickle_predictions_exact_and_no_fit_rows_retained(self):
        x, y = data(); m = create(cfg()); m.fit(x, y, fixed=2)
        saved = pickle.loads(pickle.dumps(m))
        np.testing.assert_array_equal(m.predict(x), saved.predict(x))
        self.assertTrue(all(g.z is None and g.target is None for g in saved.graphs))

    def test_08_positive_finite_extreme_query(self):
        x, y = data(); m = create(cfg('rate_time')); m.fit(x, y, fixed=1)
        q = x[:5].copy(); q[:, 0] = 1e200; q[:, 1] = -1e200; q[:, 3] = np.nan
        p = m.predict(q)
        self.assertEqual(p.shape, (5, 2)); self.assertTrue(np.isfinite(p).all())
        self.assertTrue((p > 0).all())

    def test_09_fit_only_preprocessing_query_perturbation(self):
        x, y = data(); a = create(cfg(max_steps=1)); b = create(cfg(max_steps=1))
        q = x[:10].copy(); q[:, :22] += 50
        a.fit(x, y, selection=(x[:10], y[:10])); b.fit(x, y, selection=(q, y[:10]*2))
        for field in ('center', 'scale', 'impute', 'units'):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        self.assertEqual(a.search_trace, b.search_trace)

    def test_10_one_thread_and_hard_budgets(self):
        x, y = data(); observed = []; original = _Graph.refit
        def checked_refit(graph, nodes):
            observed.extend(info['num_threads'] for info in threadpool_info())
            return original(graph, nodes)
        _Graph.refit = checked_refit
        try:
            m = create(cfg(max_steps=0)); r = m.fit(x, y, fixed=0)
        finally:
            _Graph.refit = original
        self.assertEqual(r['parameters']['thread_limit'], 1)
        self.assertTrue(observed and all(number == 1 for number in observed))
        with self.assertRaises(ValueError): create(cfg(max_steps=25))
        with self.assertRaises(ValueError): create(cfg(max_order=4))
        with self.assertRaises(ValueError): create(cfg()).fit(x, y, fixed=5)
        # The limiter applies during fit/predict; library global state is not promised.

    def test_11_zero_residual_exact_t2_checkpoint(self):
        x, y = data(); x[:, 22:] = y
        m = create(cfg('residual')); r = m.fit(x, y, selection=(x, y))
        self.assertEqual(r['steps'], 0)
        np.testing.assert_array_equal(m.predict(x), x[:, 22:24])
        n = create(cfg('residual')); n.fit(x, y, fixed=0, selection=object())
        np.testing.assert_array_equal(n.predict(x), x[:, 22:24])

    def test_12_independent_heads_and_recommended_api(self):
        x, y = data(); m = create(cfg('task_direct')); r = m.fit(x, y, fixed=1)
        self.assertEqual(len(m.graphs), 2)
        self.assertTrue(all(len(g.coef.shape) == 2 and g.coef.shape[1] == 1 for g in m.graphs))
        self.assertEqual(len(recommended_configs()), 5)
        self.assertEqual([c['id'] for c in recommended_configs()],
                         ['A_linear_direct','A_shared_direct','A_task_direct','A_rate_time','A_residual'])
        self.assertTrue(all('training' in c and 'selection' in c for c in r['curves']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
