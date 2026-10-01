"""Small synthetic engineering checks; not lawful real OOF evidence or scores."""
import pickle
import unittest
import numpy as np
import torch
from tensor_model import create, TensorFunction, recommended_configs


def fixture():
    rng = np.random.default_rng(707)
    raw = rng.normal(size=(30, 22))
    base = np.column_stack((350*np.exp(.03*raw[:, 0]), 120*np.exp(.02*raw[:, 5])))
    target = base*np.exp(np.column_stack((.02*raw[:, 2]*raw[:, 3], .025*raw[:, 5]*raw[:, 8]*raw[:, 10])))
    x = np.column_stack((raw, base))
    return x[:24], target[:24], x[24:], target[24:]


class FunctionalTensorChecks(unittest.TestCase):
    def test_actual_control_and_residual_zero_step_are_exact_and_keep_dtype(self):
        x, y, q, qy = fixture()
        for method in ('t2_control', 'cp_residual', 'tt_residual'):
            model = create(dict(method=method, rank=2))
            info = model.fit(x.astype(np.float32), y, fixed=0, selection=object(), seed=5)
            p = model.predict(q.astype(np.float32))
            self.assertEqual(p.dtype, np.float32)
            np.testing.assert_array_equal(p, q.astype(np.float32)[:, -2:])
            self.assertEqual(info['steps'], 0)
            self.assertTrue(info['fixed_ignores_selection'])

    def test_direct_origins_never_read_baseline_slots(self):
        x, y, q, qy = fixture()
        altered_x, altered_q = x.copy(), q.copy()
        altered_x[:, -2:] = np.nan
        altered_q[:, -2:] = -np.inf
        for method in ('cp_direct', 'tt_direct'):
            a, b = create(dict(method=method, rank=2)), create(dict(method=method, rank=2))
            a.fit(x, y, fixed=2, seed=2)
            b.fit(altered_x, y, fixed=2, seed=2)
            np.testing.assert_array_equal(a.predict(q), b.predict(altered_q))

    def test_fixed_discards_selection_before_unpacking(self):
        x, y, q, qy = fixture()
        for method in ('cp_direct', 'tt_direct', 'cp_residual', 'tt_residual'):
            a, b = create(dict(method=method, rank=2)), create(dict(method=method, rank=2))
            ra = a.fit(x, y, selection=(q, qy), fixed=2, seed=9)
            b.fit(x, y, selection={'not_even_a_tuple': None}, fixed=2, seed=9)
            np.testing.assert_array_equal(a.predict(q), b.predict(q))
            self.assertFalse(any('selection' in row for row in ra['curves']))

    def test_selection_changes_only_checkpoint_not_fit_trajectory(self):
        x, y, q, qy = fixture()
        for method in ('cp_direct', 'tt_direct', 'cp_residual', 'tt_residual'):
            a, b = create(dict(method=method, rank=2, max_steps=20)), create(dict(method=method, rank=2, max_steps=20))
            ra = a.fit(x, y, selection=(q, qy), seed=3)
            changed_q = q.copy()
            changed_q[:, :22] *= 20
            changed_q[:, -2:] *= 4
            rb = b.fit(x, y, selection=(changed_q, qy*2), seed=3)
            for ca, cb in zip(ra['curves'], rb['curves']):
                for key in ('training', 'fit_objective', 'tensor_interaction_rms', 'readout_group_norms'):
                    self.assertEqual(ca[key], cb[key])
            np.testing.assert_array_equal(a.center, b.center)
            np.testing.assert_array_equal(a.scale, b.scale)
            np.testing.assert_array_equal(a.net.basis.initial_centers.numpy(), b.net.basis.initial_centers.numpy())

    def test_positive_finite_extreme_queries_and_exact_pickle(self):
        x, y, q, qy = fixture()
        extreme = q.copy()
        extreme[:, :22] *= 1e12
        for method in ('cp_direct', 'tt_direct', 'cp_residual', 'tt_residual'):
            model = create(dict(method=method, rank=2))
            info = model.fit(x, y, fixed=3, seed=8)
            p = model.predict(extreme)
            self.assertEqual(p.shape, (len(q), 2))
            self.assertTrue(np.isfinite(p).all() and np.all(p > 0))
            np.testing.assert_array_equal(p, pickle.loads(pickle.dumps(model)).predict(extreme))
            self.assertEqual(info['threads'], 1)
            self.assertFalse(info['baseline_provenance_checked_by_model'])

    def test_tensor_paths_have_nonzero_three_field_interaction(self):
        fit_z = torch.linspace(-2., 2., 24, dtype=torch.float64)[:, None].repeat(1, 22)
        # Alternating finite difference across three fields annihilates every
        # additive and pair-only function. It is nonzero for these tensor paths.
        for kind in ('cp', 'tt'):
            torch.manual_seed(703)
            net = TensorFunction(fit_z, kind, rank=2)
            mixed = torch.zeros(2, dtype=torch.float64)
            for a in (0, 1):
                for b in (0, 1):
                    for c in (0, 1):
                        z = torch.zeros((1, 22), dtype=torch.float64)
                        z[0, [0, 5, 10]] = torch.tensor([a, b, c], dtype=torch.float64)
                        mixed += (-1.)**(3-a-b-c)*net.components(z)[1][0].detach()
            self.assertGreater(float(mixed.abs().max()), 1e-12, kind)

    def test_all_TT_cores_and_learned_bases_receive_gradients(self):
        torch.manual_seed(71)
        z = torch.randn((20, 22), dtype=torch.float64)
        for kind in ('cp', 'tt'):
            net = TensorFunction(z, kind, rank=2)
            net(z).square().mean().backward()
            parameters = list(net.cores) if kind == 'tt' else [net.cp_coefficients]
            for p in parameters:
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(float(p.grad.abs().sum()), 0)
            for p in (net.basis.center_shift, net.basis.log_width):
                self.assertGreater(float(p.grad.abs().sum()), 0)

    def test_batchwise_prediction_does_not_use_query_statistics(self):
        x, y, q, qy = fixture()
        for method in ('cp_direct', 'tt_direct', 'cp_residual', 'tt_residual'):
            model = create(dict(method=method, rank=2))
            model.fit(x, y, fixed=2, seed=1)
            whole = model.predict(q)
            separate = np.concatenate([model.predict(q[i:i+1]) for i in range(len(q))])
            np.testing.assert_allclose(whole, separate, rtol=1e-14, atol=1e-12)

    def test_budgets_rank_and_recommended_structures(self):
        x, y, q, qy = fixture()
        self.assertEqual([c['id'] for c in recommended_configs()],
                         ['T_actual_T2', 'T_CP_direct', 'T_TT_direct', 'T_CP_residual', 'T_TT_residual'])
        self.assertEqual(len({c['method'] for c in recommended_configs()}), 5)
        for cfg, fixed in ((dict(method='tt_direct', rank=5), 1),
                           (dict(method='tt_direct', rank=2), 201)):
            with self.assertRaises(ValueError):
                create(cfg).fit(x, y, fixed=fixed)


if __name__ == '__main__':
    unittest.main(verbosity=2)
