"""Synthetic engineering checks only; no real-data training or efficacy claim."""
import importlib.util
from pathlib import Path
import pickle
import unittest
import numpy as np
import torch
from orthogonal_model import create, irls_profile, recommended_configs


def fixture():
    rng = np.random.default_rng(808)
    raw = rng.normal(size=(160, 22))
    base = np.column_stack((350*np.exp(.025*raw[:, 0]), 120*np.exp(.025*raw[:, 5])))
    y = base*np.exp(np.column_stack((.012*raw[:, 2]*raw[:, 3], .016*raw[:, 5]*raw[:, 8]*raw[:, 10])))
    x = np.column_stack((raw, base))
    return x[:128], y[:128], x[128:], y[128:]


class OrthogonalProfileChecks(unittest.TestCase):
    def test_old_TT_control_exact_against_actual_frozen_V7(self):
        path = Path(__file__).resolve().parents[1]/'tensor_origin_v7/snapshot/tensor_model.py'
        spec = importlib.util.spec_from_file_location('actual_frozen_v7_reference', path)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        x, y, q, qy = fixture()
        cfg = dict(rank=3, max_steps=180)
        a = create(dict(cfg, method='tt_direct_control'))
        b = reference.create(dict(cfg, method='tt_direct'))
        ra = a.fit(x, y, fixed=3, seed=20261002)
        rb = b.fit(x, y, fixed=3, seed=20261002)
        np.testing.assert_array_equal(a.predict(q), b.predict(q))
        self.assertEqual(ra['curves'], rb['curves'])

    def test_FIT_projection_is_orthogonal_to_declared_additive_span(self):
        x, y, q, qy = fixture()
        model = create(dict(method='orth_tt_direct', rank=3))
        model.fit(x, y, fixed=1, seed=2)
        with torch.no_grad():
            z = model._standard(x)
            additive = model._additive(z)
            residual = model._tensor_state(z)-additive @ model.projection
            leakage = (additive.T @ residual/len(x)).abs().max()
        self.assertLess(float(leakage), 2e-8)
        self.assertTrue(torch.isfinite(residual).all())

    def test_profile_solver_matches_declared_IRLS_and_has_gradient(self):
        torch.manual_seed(80)
        f = torch.randn((32, 7), dtype=torch.float64, requires_grad=True)
        target = torch.randn((32, 2), dtype=torch.float64)*.08
        theta, info = irls_profile(f, target)
        weights = torch.ones_like(target)
        manual = None
        for _ in range(4):
            result = []
            for output in range(2):
                normal = f.T @ (f*weights[:, output, None])/len(f) + .001*torch.eye(7, dtype=torch.float64)
                rhs = f.T @ (target[:, output]*weights[:, output])/len(f)
                result.append(torch.linalg.solve(normal, rhs))
            manual = torch.stack(result, dim=1)
            weights = torch.rsqrt((f @ manual-target).square()+1e-6)
        torch.testing.assert_close(theta, manual, rtol=1e-10, atol=1e-11)
        self.assertLess(float(info['last_solve_residual'].detach()), 1e-10)
        theta.square().sum().backward()
        self.assertTrue(torch.isfinite(f.grad).all())
        self.assertGreater(float(f.grad.abs().sum()), 0)

    def test_selected_model_head_is_its_own_FIT_profile_solution(self):
        x, y, q, qy = fixture()
        model = create(dict(method='orth_tt_residual', rank=3))
        model.fit(x, y, fixed=2, seed=3)
        with torch.no_grad():
            features = model._query_features(x)
            target = (torch.tensor(y, dtype=torch.float64)-model._baseline_tensor(x))/model.unit_tensor
            theta, _ = irls_profile(features, target)
        torch.testing.assert_close(theta, model.head, rtol=1e-11, atol=1e-12)
        for p in model.net.cores:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum()), 0)

    def test_direct_never_reads_last_two_slots(self):
        x, y, q, qy = fixture()
        changed_x, changed_q = x.copy(), q.copy()
        changed_x[:, -2:] = np.nan
        changed_q[:, -2:] = -np.inf
        for method in ('tt_direct_control', 'orth_tt_direct'):
            a, b = create(dict(method=method, rank=3)), create(dict(method=method, rank=3))
            a.fit(x, y, fixed=1, seed=4)
            b.fit(changed_x, y, fixed=1, seed=4)
            np.testing.assert_array_equal(a.predict(q), b.predict(changed_q))

    def test_zero_residual_is_exact_T2_and_fixed_ignores_malformed_selection(self):
        x, y, q, qy = fixture()
        model = create(dict(method='orth_tt_residual', rank=3))
        info = model.fit(x.astype(np.float32), y, fixed=0, selection=object(), seed=2)
        np.testing.assert_array_equal(model.predict(q.astype(np.float32)), q.astype(np.float32)[:, -2:])
        self.assertEqual(model.predict(q.astype(np.float32)).dtype, np.float32)
        self.assertTrue(info['fixed_ignores_selection'])
        for method in ('orth_tt_direct', 'orth_tt_residual'):
            a, b = create(dict(method=method, rank=3)), create(dict(method=method, rank=3))
            a.fit(x, y, fixed=1, selection=(q, qy), seed=5)
            info = b.fit(x, y, fixed=1, selection={'not_a_tuple': None}, seed=5)
            np.testing.assert_array_equal(a.predict(q), b.predict(q))
            self.assertFalse(any('selection' in r for r in info['curves']))

    def test_selection_can_only_choose_checkpoint_and_not_change_FIT_trajectory(self):
        x, y, q, qy = fixture()
        for method in ('orth_tt_direct', 'orth_tt_residual'):
            cfg = dict(method=method, rank=3, max_steps=10)
            a, b = create(cfg), create(cfg)
            ra = a.fit(x, y, selection=(q, qy), seed=7)
            changed = q.copy()
            changed[:, :22] *= 20
            changed[:, -2:] *= 3
            rb = b.fit(x, y, selection=(changed, qy*4), seed=7)
            for ca, cb in zip(ra['curves'], rb['curves']):
                self.assertEqual(ca['training'], cb['training'])
                for key in ('fit_objective', 'projection_additive_leakage', 'tensor_head_RMS'):
                    self.assertEqual(ca.get(key), cb.get(key))
            np.testing.assert_array_equal(a.center, b.center)
            np.testing.assert_array_equal(a.scale, b.scale)
            torch.testing.assert_close(a.additive_center, b.additive_center, rtol=0, atol=0)

    def test_query_batches_do_not_refit_statistics_and_pickle_is_exact(self):
        x, y, q, qy = fixture()
        for method in ('orth_tt_direct', 'orth_tt_residual'):
            model = create(dict(method=method, rank=3))
            model.fit(x, y, fixed=2, seed=6)
            before = [t.clone() for t in (model.projection, model.interaction_scale, model.head, model.additive_center, model.additive_scale)]
            original = model.predict(q)
            huge = q.copy()
            huge[:, :22] *= 1e12
            combined = model.predict(np.concatenate((q, huge)))[:len(q)]
            np.testing.assert_allclose(original, combined, rtol=1e-12, atol=1e-10)
            for a, b in zip(before, (model.projection, model.interaction_scale, model.head, model.additive_center, model.additive_scale)):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            p = model.predict(huge)
            self.assertTrue(np.isfinite(p).all() and np.all(p > 0))
            np.testing.assert_array_equal(p, pickle.loads(pickle.dumps(model)).predict(huge))

    def test_budgets_recipes_and_caller_audit_flags(self):
        x, y, q, qy = fixture()
        self.assertEqual([c['method'] for c in recommended_configs()],
                         ['tt_direct_control', 'orth_tt_direct', 'orth_tt_residual',
                          'orth_additive_direct', 'orth_additive_residual'])
        for fixed, rank in ((201, 3), (1, 5)):
            with self.assertRaises(ValueError):
                create(dict(method='orth_tt_direct', rank=rank)).fit(x, y, fixed=fixed)
        model = create(dict(method='orth_tt_residual', rank=3))
        info = model.fit(x, y, fixed=0)
        self.assertTrue(info['caller_baseline_audit_required'])
        self.assertFalse(info['baseline_provenance_checked_by_model'])
        self.assertFalse(info['profile_is_exact_L1_minimum'])

    def test_additive_only_never_reads_or_learns_TT_and_matches_own_IRLS(self):
        x, y, q, qy = fixture()
        for method in ('orth_additive_direct', 'orth_additive_residual'):
            model = create(dict(method=method, max_steps=1))
            def forbidden_state(_):
                raise AssertionError('No TT state may be used by additive-only control')
            model._tensor_state = forbidden_state
            info = model.fit(x, y, fixed=1, seed=8)
            self.assertIsNone(model.net)
            self.assertEqual(info['trainable_core_parameters'], 0)
            self.assertTrue(info['no_TT_state_or_core_used'])
            self.assertEqual(info['rank'], 0)
            with torch.no_grad():
                features = model._additive(model._standard(x))
                target = (torch.tensor(y, dtype=torch.float64)-model._baseline_tensor(x))/model.unit_tensor
                theta, _ = irls_profile(features, target)
            torch.testing.assert_close(model.head, theta, rtol=0, atol=0)
            self.assertEqual(info['curves'][-1]['tensor_head_RMS'], 0)
            self.assertEqual(info['curves'][-1]['orthogonal_interaction_RMS'], 0)
            self.assertEqual(info['direct_origin_reads_baseline_slots'], model.requires_baseline)
            self.assertTrue(np.isfinite(model.predict(q)).all())
            del model._tensor_state
            np.testing.assert_array_equal(model.predict(q), pickle.loads(pickle.dumps(model)).predict(q))

    def test_additive_direct_slots_fixed_isolation_and_query_statistics(self):
        x, y, q, qy = fixture()
        changed_x, changed_q = x.copy(), q.copy()
        changed_x[:, -2:] = np.nan
        changed_q[:, -2:] = np.inf
        a, b = create(dict(method='orth_additive_direct')), create(dict(method='orth_additive_direct'))
        a.fit(x, y, fixed=1, selection=(q, qy), seed=1)
        info = b.fit(changed_x, y, fixed=1, selection=object(), seed=9)
        np.testing.assert_array_equal(a.predict(q), b.predict(changed_q))
        self.assertFalse(any('selection' in c for c in info['curves']))
        before = a.head.clone()
        combined = np.concatenate((q, q*2))
        np.testing.assert_allclose(a.predict(q), a.predict(combined)[:len(q)], rtol=1e-12, atol=1e-10)
        torch.testing.assert_close(a.head, before, rtol=0, atol=0)

    def test_additive_residual_zero_fallback_and_selection_trajectory(self):
        x, y, q, qy = fixture()
        z = create(dict(method='orth_additive_residual'))
        z.fit(x.astype(np.float32), y, fixed=0, selection=object())
        np.testing.assert_array_equal(z.predict(q.astype(np.float32)), q.astype(np.float32)[:, -2:])
        self.assertEqual(z.predict(q.astype(np.float32)).dtype, np.float32)
        a, b = create(dict(method='orth_additive_residual')), create(dict(method='orth_additive_residual'))
        ra = a.fit(x, y, selection=(q, qy))
        rb = b.fit(x, y, selection=(q*2, qy*3))
        self.assertEqual([r['training'] for r in ra['curves']], [r['training'] for r in rb['curves']])
        self.assertEqual([r['step'] for r in ra['curves']], [0, 1])
        with self.assertRaises(ValueError):
            create(dict(method='orth_additive_direct')).fit(x, y, fixed=2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
