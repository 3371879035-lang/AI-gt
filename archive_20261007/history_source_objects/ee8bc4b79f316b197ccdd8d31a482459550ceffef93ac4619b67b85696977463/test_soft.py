import copy
import pickle
import unittest
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import ndtr
from scipy.stats import multivariate_normal
from soft_model import (path_design, joint_posterior, bandwidth_log_ratio, SoftGeometry,
                   SoftChain, create, recommended_configs, digest)
from posterior_model import Geometry, leaf_log_marginal, tree_predict

SMALL = dict(trees=4, burn=4, retain=4, thin=1, max_depth=2, min_leaf=2, cut_count=3)


def data():
    rng = np.random.default_rng(51)
    x = rng.normal(size=(32, 24))
    x[:, 22] = 400+15*x[:, 0]; x[:, 23] = 120+3*x[:, 1]
    y = np.column_stack((x[:, 22]+3*x[:, 2], x[:, 23]+2*x[:, 0]-1.5*x[:, 3]+rng.normal(size=32)))
    return x, y


def config(name='S_time_adaptive'):
    c = next(c for c in recommended_configs() if c['id'] == name)
    c['sampler'] = SMALL.copy()
    return c


class Checks(unittest.TestCase):
    def test_01_path_mass_partition(self):
        x = np.linspace(-2, 2, 15)[:, None]
        W, paths = path_design(x, (0, (1, None, None), None), [(0, 0.), (0, -.5)], np.array([4.]), .1)
        self.assertEqual(paths, [(0, 0), (0, 1), (1,)])
        np.testing.assert_allclose(W.sum(1), 1., rtol=0., atol=1e-15)
        self.assertTrue(((W > 0) & (W < 1)).all())

    def test_02_hard_limit_predictions(self):
        x = np.array([[-2.], [-.8], [.1], [2.]])
        tree = (0, (1, None, None), None); cuts = [(0, 0.), (0, -1.)]
        values = {(0, 0): 2., (0, 1): 3., (1,): 6.}
        W, paths = path_design(x, tree, cuts, np.array([4.]), 1e-7)
        np.testing.assert_array_equal(W @ np.array([values[p] for p in paths]), tree_predict(x, tree, values, cuts))

    def test_03_large_bandwidth_constant(self):
        W, _ = path_design(np.array([[-2.], [2.]]), (0, None, None), [(0, 0.)], np.array([4.]), 1e14)
        np.testing.assert_allclose(W, .5, rtol=0., atol=2e-15)

    def test_04_joint_integral_dense_observation(self):
        W = np.array([[.8, .2], [.3, .7], [.1, .9]])
        r = np.array([.1, -.2, .4]); s = .3; t = .05
        m, L, log = joint_posterior(W, r, s, t)
        C = s*np.eye(len(r))+t*W@W.T
        self.assertAlmostEqual(log, multivariate_normal.logpdf(r, cov=C), places=12)
        np.testing.assert_allclose(m, t*W.T@np.linalg.solve(C, r), rtol=1e-12, atol=1e-14)
        V = t*np.eye(2)-t*t*W.T@np.linalg.solve(C, W)
        np.testing.assert_allclose(cho_solve((L, True), np.eye(2)), V, rtol=1e-12, atol=1e-14)

    def test_05_hard_joint_equals_scalar_integrals(self):
        W = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        r = np.array([1., .2, -.1, .4])
        self.assertAlmostEqual(joint_posterior(W, r, .4, .03)[2],
            leaf_log_marginal(r[:2], .4, .03)+leaf_log_marginal(r[2:], .4, .03), places=12)

    def test_06_joint_covariance_is_not_diagonal(self):
        W = np.array([[.8, .2], [.3, .7], [.1, .9]])
        _, L, _ = joint_posterior(W, np.ones(3), .3, .05)
        self.assertGreater(abs(cho_solve((L, True), np.eye(2))[0, 1]), 1e-5)

    def test_07_cholesky_noise_covariance(self):
        W = np.array([[.8, .2], [.3, .7], [.1, .9]])
        _, L, _ = joint_posterior(W, np.ones(3), .3, .05)
        transform = solve_triangular(L.T, np.eye(2), lower=False)
        np.testing.assert_allclose(transform@transform.T, cho_solve((L, True), np.eye(2)), atol=1e-14)

    def test_08_empty_design_prior(self):
        m, L, log = joint_posterior(np.empty((0, 2)), np.empty(0), 1., 2.)
        np.testing.assert_array_equal(m, np.zeros(2))
        np.testing.assert_allclose(cho_solve((L, True), np.eye(2)), np.eye(2)*2, atol=1e-14)
        self.assertAlmostEqual(log, 0., places=13)

    def test_09_invalid_parameters(self):
        for s, t in [(0., 1.), (1., -1.), (np.nan, 1.)]:
            with self.assertRaises(ValueError): joint_posterior(np.ones((2, 1)), np.ones(2), s, t)
        with self.assertRaises(ValueError): path_design(np.ones((2, 1)), None, [], np.ones(1), 0.)

    def test_10_bandwidth_proposal_jacobian(self):
        old = .08; new = .12; a = -3.; b = -2.7
        ratio = bandwidth_log_ratio(old, new, a, b)
        forward = 1/(2*new); reverse = 1/(2*old)
        target_old = np.exp(a-old/.1); target_new = np.exp(b-new/.1)
        self.assertAlmostEqual(target_old*forward*min(1., np.exp(ratio)),
                              target_new*reverse*min(1., np.exp(-ratio)), places=13)

    def test_11_soft_topology_detailed_balance(self):
        g = SoftGeometry(np.arange(6.)[:, None], max_depth=2, min_leaf=2, cut_count=2)
        states = {None}; pending = [None]
        while pending:
            t = pending.pop()
            for u, _ in g.proposals(t):
                if u not in states: states.add(u); pending.append(u)
        r = np.array([-.5, -.2, .1, .3, .4, .7])
        log = {t: g.log_prior(t)+g.log_likelihood(t, r, .2, .03) for t in states}
        for t in states:
            for u, q in g.proposals(t):
                back = g.proposal_probability(u, t)
                a = min(1., np.exp(log[u]-log[t])*back/q)
                b = min(1., np.exp(log[t]-log[u])*q/back)
                self.assertAlmostEqual(np.exp(log[t])*q*a, np.exp(log[u])*back*b, places=12)

    def test_12_topology_prior_matches_actual_hard(self):
        x, _ = data(); s = SoftGeometry(x[:, :22], 2, 2, 3); h = Geometry(x[:, :22], 2, 2, 3)
        self.assertEqual(s.cuts, h.cuts)
        for t, q in s.proposals(None):
            self.assertEqual(s.log_prior(t), h.log_prior(t))
            self.assertEqual(q, h.proposal_probability(None, t))

    def test_13_partial_sum_and_actual_motion(self):
        x, y = data(); c = SoftChain(x[:, :22], y[:, 1]-x[:, 23], SMALL, 52, True)
        self.assertEqual(len(c.draws), 4)
        self.assertLess(max(r['partial_sum_max_error'] for r in c.trajectory), 1e-10)
        self.assertGreater(sum(r['actual_grows'] for r in c.trajectory), 0)
        self.assertGreater(sum(r['bandwidth_accepted'] for r in c.trajectory), 0)
        self.assertGreater(c.trajectory[-1]['mean_joint_precision_offdiag_ratio'], 0)

    def test_14_shared_actual_burn_state(self):
        x, y = data(); target = y[:, 1]-x[:, 23]
        a = SoftChain(x[:, :22], target, SMALL, 52, False)
        b = SoftChain(x[:, :22], target, SMALL, 52, True)
        self.assertEqual(a.burn_state_sha256, b.burn_state_sha256)
        self.assertEqual(a.trajectory[:4], b.trajectory[:4])
        self.assertEqual(sum(r['bandwidth_accepted'] for r in a.trajectory), 0)
        self.assertTrue(all(r['bandwidth_mean'] == .1 for r in a.trajectory))

    def test_15_same_actual_decoder_bank(self):
        x, y = data(); models = []
        for name in ('S_time_adaptive', 'S_time_last', 'S_time_median'):
            m = create(config(name)); m.fit(x, y, fixed=1); models.append(m)
        self.assertEqual(len({m.chains[0].bank_sha256 for m in models}), 1)

    def test_16_predictive_median_CDF(self):
        x, y = data(); m = create(config('S_time_median')); m.fit(x, y, fixed=1)
        c = m.chains[0]; f = c.functions(x[:, :22]); q = c.decode(x[:, :22], 'predictive_median')
        np.testing.assert_allclose(ndtr((q[None]-f)/(np.array(c.sigmas)[:, None]*c.width)).mean(0), .5, atol=1e-10)

    def test_17_model_save_load_and_old_Iron(self):
        x, y = data(); m = create(config()); m.fit(x, y, fixed=1)
        p = m.predict(x)
        np.testing.assert_array_equal(p, pickle.loads(pickle.dumps(m)).predict(x))
        np.testing.assert_array_equal(p[:, 0], x[:, 22])

    def test_18_fixed_ignores_selection(self):
        x, y = data(); a = create(config()); b = create(config())
        ra = a.fit(x, y, fixed=1); rb = b.fit(x, y, selection=('invalid', object()), fixed=1)
        self.assertEqual(ra['stage_events'], rb['stage_events'])
        np.testing.assert_array_equal(a.predict(x), b.predict(x))

    def test_19_selection_labels_not_in_sampler(self):
        x, y = data(); a = create(config()); b = create(config())
        ra = a.fit(x, y, selection=(x, y)); rb = b.fit(x, y, selection=(x, y*1.02))
        self.assertEqual(ra['stage_events'], rb['stage_events'])
        self.assertEqual(ra['curves'][-1]['diagnostics'], rb['curves'][-1]['diagnostics'])

    def test_20_query_feature_perturbation_not_in_sampler(self):
        x, y = data(); query = x.copy(); query[:, :22] *= 100
        a = create(config()); b = create(config())
        ra = a.fit(x, y, selection=(x, y)); rb = b.fit(x, y, selection=(query, y))
        self.assertEqual(ra['stage_events'], rb['stage_events'])

    def test_21_direct_ignores_NaN_parent(self):
        x, y = data(); q = x.copy(); q[:, 22:] = np.nan
        a = create(config('S_direct_adaptive')); b = create(config('S_direct_adaptive'))
        ra = a.fit(x, y, fixed=1); rb = b.fit(q, y, fixed=1)
        self.assertEqual(ra['stage_events'], rb['stage_events'])
        np.testing.assert_array_equal(a.predict(x), b.predict(q))

    def test_22_zero_step_and_invalid_steps(self):
        x, y = data(); m = create(config()); r = m.fit(x, y, fixed=0)
        np.testing.assert_array_equal(m.predict(x), x[:, 22:])
        self.assertEqual(r['stage_events'], [])
        with self.assertRaises(ValueError): m.fit(x, y, fixed=2)

    def test_23_scale_is_FIT_only_and_constant_safe(self):
        x, _ = data(); x[:, 3] = 4.; g = SoftGeometry(x[:, :22], 2, 2, 3)
        np.testing.assert_array_equal(g.scales, np.maximum(np.ptp(x[:, :22], axis=0), 1e-12))
        self.assertFalse(any(f == 3 for f, _ in g.cuts))

    def test_24_bank_hash_and_FIT_geometry_removed(self):
        x, y = data(); m = create(config()); m.fit(x, y, fixed=1); c = m.chains[0]
        self.assertFalse(hasattr(c, 'geometry'))
        self.assertEqual(c.bank_sha256, digest((c.cuts, c.scales, c.draws, c.sigmas, c.center, c.width)))


if __name__ == '__main__': unittest.main()
