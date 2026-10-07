"""Synthetic module engineering checks; no official rows or competition claims."""
import copy
import pickle
import unittest
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_info
from oblique_model import create, recommended_configs, _natural, _Pursuit


def data(n=96):
    rng = np.random.default_rng(722)
    raw = rng.normal(size=(n, 22))
    raw[:, 21] = 0
    u = raw[:, 0]+.7*raw[:, 1]
    t = .08*np.sin(1.3*u)+.025*(u*u-1.5)+.015*raw[:, 2]
    y = np.column_stack((800*(1+.8*t), 120*(1+t)))
    base = np.broadcast_to([800., 120.], y.shape).copy()
    return np.column_stack((raw, base)), y


def cfg(mode='corrective', **kwargs):
    c = dict(kind='direct', mode=mode, max_steps=3, irls_passes=4,
             corrective_sweeps=2, initial_direction_cap=4,
             smooth_absolute_tau=.02, ridge=1e-5, roughness=1e-6, term_penalty=1e-6)
    c.update(kwargs)
    return c


class Checks(unittest.TestCase):
    def test_01_actual_learned_direction_and_global_refit(self):
        x, y = data(); m = create(cfg()); r = m.fit(x, y, fixed=3)
        updates = [e for e in m.search_trace if e['event'] == 'direction_updated']
        self.assertTrue(updates)
        self.assertTrue(any(e['angle_radians'] > 1e-5 for e in updates))
        self.assertTrue(all(e['objective_after'] < e['objective_before'] for e in updates))
        self.assertTrue(all(e['objective_after'] < e['objective_before']
                            for e in m.search_trace if 'objective_after' in e))
        self.assertTrue(any(np.count_nonzero(np.abs(t) > 1e-5) > 1 for t in m.parameters['directions']))
        self.assertGreater(r['parameters']['full_fit_refits'], r['steps'])
        for theta in m.parameters['directions']:
            self.assertAlmostEqual(np.linalg.norm(theta), 1., places=10)

    def test_02_fixed_controls_no_direction_updates(self):
        x, y = data()
        for mode in ('axis', 'fixed_pca'):
            m = create(cfg(mode)); m.fit(x, y, fixed=3)
            self.assertFalse(any(e['event'] == 'direction_updated' for e in m.search_trace))
            if mode == 'axis':
                self.assertTrue(all(np.count_nonzero(np.abs(t) > 1e-6) == 1 for t in m.parameters['directions']))

    def test_03_stagewise_never_revisits_older_direction(self):
        x, y = data(); m = create(cfg('stagewise')); m.fit(x, y, fixed=3)
        latest = -1
        for e in m.search_trace:
            if e['event'] == 'ridge_born':
                latest = e['node']
            if e['event'] == 'direction_updated':
                self.assertEqual(e['node'], latest)

    def test_04_corrective_revisits_earlier_direction(self):
        x, y = data(); m = create(cfg()); m.fit(x, y, fixed=3)
        latest = -1; revisited = False
        for e in m.search_trace:
            if e['event'] == 'ridge_born':
                latest = e['node']
            if e['event'] == 'direction_updated' and e['node'] < latest:
                revisited = True
        self.assertTrue(revisited)

    def test_05_selection_never_changes_full_fit_trajectory(self):
        x, y = data(); a = create(cfg()); b = create(cfg())
        ra = a.fit(x, y, selection=(x[:20], y[:20]))
        changed = x[:20].copy(); changed[:, :22] *= 2
        rb = b.fit(x, y, selection=(changed, y[:20]*1.4))
        self.assertEqual(a.search_trace, b.search_trace)
        for ca, cb in zip(ra['curves'], rb['curves']):
            for key in ('training', 'fit_objective', 'active_ridges', 'global_refits', 'direction_trials'):
                self.assertEqual(ca[key], cb[key])

    def test_06_fixed_discards_hostile_selection_and_replays_selected(self):
        x, y = data(); a = create(cfg()); chosen = a.fit(x, y, selection=(x[:20], y[:20]))['steps']
        b = create(cfg()); b.fit(x, y, fixed=chosen, selection=object())
        np.testing.assert_array_equal(a.predict(x), b.predict(x))
        c = create(cfg()); c.fit(x, y, fixed=chosen)
        self.assertEqual(b.search_trace, c.search_trace)

    def test_07_direct_physically_ignores_t2_slots(self):
        x, y = data(); other = x.copy(); other[:, 22:] = np.nan
        a = create(cfg(max_steps=1)); b = create(cfg(max_steps=1))
        a.fit(x, y, fixed=1); b.fit(other, y, fixed=1)
        np.testing.assert_array_equal(a.predict(x), b.predict(other))
        self.assertFalse(a.direct_origin_reads_baseline_slots)
        self.assertTrue(a.fixed_ignores_selection)
        self.assertFalse(a.selection_labels_in_optimizer)

    def test_08_zero_residual_and_step0_exact_T2(self):
        x, y = data(); a = create(cfg(kind='residual')); a.fit(x, y, fixed=0)
        self.assertTrue(a.direct_origin_reads_baseline_slots)
        np.testing.assert_array_equal(a.predict(x), x[:, 22:24])
        b = create(cfg(kind='residual')); b.fit(x, x[:, 22:24], fixed=3)
        self.assertEqual(b.parameters['active_ridges'], 0)
        np.testing.assert_array_equal(b.predict(x), x[:, 22:24])

    def test_09_finite_positive_pickle_and_no_saved_rows(self):
        x, y = data(); m = create(cfg()); m.fit(x, y, fixed=2)
        out = m.predict(x); loaded = pickle.loads(pickle.dumps(m))
        np.testing.assert_array_equal(out, loaded.predict(x))
        self.assertIsNone(m.graph.z); self.assertIsNone(m.graph.target)
        extreme = x.copy(); extreme[:, :22] *= 1e100
        p = loaded.predict(extreme)
        self.assertTrue(np.isfinite(p).all() and (p > 0).all())
        np.testing.assert_allclose(out[::-1], loaded.predict(x[::-1]), rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(out[:1], loaded.predict(x[:1]), rtol=1e-12, atol=1e-9)

    def test_10_natural_spline_linear_extrapolation(self):
        knots = np.array([-1., -.5, 0., .5, 1.])
        grid = np.array([-4., -3., -2., 2., 3., 4.])
        b = _natural(grid, knots)
        np.testing.assert_allclose(b[0]-2*b[1]+b[2], 0, atol=1e-12)
        np.testing.assert_allclose(b[3]-2*b[4]+b[5], 0, atol=1e-12)
        np.testing.assert_allclose(_natural(grid, knots, 2), 0, atol=1e-12)

    def test_11_preprocess_is_fit_only_and_one_thread(self):
        x, y = data(); m = create(cfg(max_steps=1))
        original = np.linalg.solve
        observed = []
        def checked_solve(*args, **kwargs):
            observed.extend(p['num_threads'] for p in threadpool_info())
            return original(*args, **kwargs)
        with patch('oblique_model.np.linalg.solve', side_effect=checked_solve):
            m.fit(x, y, fixed=1)
        np.testing.assert_array_equal(m.mean, x[:, :22].mean(0))
        np.testing.assert_array_equal(m.target_scale, y.mean(0))
        self.assertTrue(observed and all(n == 1 for n in observed))

    def test_12_configs_are_structural_and_reject_noninteger_fixed(self):
        recipes = recommended_configs()
        self.assertEqual(len(recipes), 5)
        self.assertEqual(len({(c['kind'], c['mode']) for c in recipes}), 5)
        x, y = data()
        with self.assertRaises(ValueError):
            create(cfg()).fit(x, y, fixed=1.5)
        with self.assertRaises(ValueError):
            create(cfg(kind='residual')).fit(x[:, :22], y, fixed=1)

    def test_13_objective_regularizer_matches_IRLS_stationarity(self):
        # This converged tiny fit checks the objective's factor of two, not a
        # claim that the actual four-pass budget reaches stationarity.
        x, y = data(48)
        z = (x[:, :22]-x[:, :22].mean(0))/np.maximum(x[:, :22].std(0), 1e-8)
        t = y/y.mean(0)
        c = cfg(irls_passes=80, smooth_absolute_tau=.2, ridge=.01)
        graph = _Pursuit(z, t, c)
        a = graph.design(z); reg = graph.regularizer([]); coef = graph.coef
        error = a@coef-t
        gradient = a.T@(error/np.sqrt(error*error+.2**2))/(len(z)*2)+reg@coef/2
        self.assertLess(np.max(np.abs(gradient)), 1e-8)
        for row, head in [(0, 0), (1, 1), (2, 0)]:
            delta = np.zeros_like(coef); delta[row, head] = 1e-5
            high = graph.loss(t-a@(coef+delta), coef+delta, reg, 0)
            low = graph.loss(t-a@(coef-delta), coef-delta, reg, 0)
            self.assertAlmostEqual((high-low)/2e-5, gradient[row, head], delta=1e-8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
