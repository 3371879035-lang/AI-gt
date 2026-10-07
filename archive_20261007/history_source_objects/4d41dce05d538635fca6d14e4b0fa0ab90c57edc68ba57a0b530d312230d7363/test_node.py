import itertools
import pickle
import unittest
import numpy as np
import torch
from node_model import (entmax15, binary_entmax, choice_mass, FitQuantiles,
                   DecisionLayer, TableNetwork, ObliviousRegressor, DTYPE)


def data(seed=15):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(38, 24))
    y = np.column_stack((700+20*x[:, 0], 125+7*x[:, 1]+3*x[:, 2]*x[:, 3]))
    x[:, 22:] = [700., 125.]
    return x, y


def config(origin='direct', routing='learned', **kwargs):
    return dict(method='oblivious_tables', origin=origin, routing=routing, max_steps=4, **kwargs)


class Engineering(unittest.TestCase):
    def test_simplex_sparse(self):
        x = torch.tensor([[9., 0, -9], [.2, .5, -.7]], dtype=DTYPE)
        p = entmax15(x)
        torch.testing.assert_close(p.sum(-1), torch.ones(2, dtype=DTYPE))
        self.assertTrue((p >= 0).all())
        self.assertEqual(p[0].tolist(), [1., 0., 0.])

    def test_translation_invariance(self):
        x = torch.tensor([[.21, -.36, .17, .84]], dtype=DTYPE)
        torch.testing.assert_close(entmax15(x), entmax15(x+37))

    def test_gradient(self):
        x = torch.tensor([[.1, -.3, .7], [.21, -.72, .91]], dtype=DTYPE, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(entmax15, (x,), eps=1e-6, atol=1e-5))

    def test_sparse_gradient(self):
        x = torch.tensor([[7., 0., -8.]], dtype=DTYPE, requires_grad=True)
        entmax15(x)[0, 0].backward()
        torch.testing.assert_close(x.grad, torch.zeros_like(x))

    def test_complement(self):
        x = torch.tensor([-.71, 0, .31, 5.], dtype=DTYPE)
        torch.testing.assert_close(binary_entmax(x)+binary_entmax(-x), torch.ones_like(x))

    def test_binary_gradient(self):
        x = torch.tensor([-.39, .12, .64], dtype=DTYPE, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(binary_entmax, (x,)))

    def test_choice_enumeration(self):
        c = torch.tensor([[[.2, .4, .7]]], dtype=DTYPE)
        weights = choice_mass(c)[0, 0]
        expected = [np.prod([float(c[0, 0, j]) if bit == 0 else 1-float(c[0, 0, j])
                             for j, bit in enumerate(bits)])
                    for bits in itertools.product((0, 1), repeat=3)]
        torch.testing.assert_close(weights, torch.tensor(expected, dtype=DTYPE))
        self.assertAlmostEqual(float(weights.sum()), 1.)

    def test_hard_routes(self):
        c = torch.tensor([[[1., 0, 1]]], dtype=DTYPE)
        p = choice_mass(c)
        self.assertEqual(torch.nonzero(p[0, 0]).flatten().tolist(), [2])

    def test_leaf_weighted_equation(self):
        x, _ = data()
        z = FitQuantiles(x[:, :22]).transform(x[:, :22])
        layer = DecisionLayer(z, tables=3, outputs=2)
        p = choice_mass(layer.comparisons(z))
        a = layer(z)
        b = torch.stack([torch.stack([sum(p[n, m, leaf]*layer.response[m, leaf]
                             for leaf in range(8)) for m in range(3)]) for n in range(len(z))])
        torch.testing.assert_close(a, b)

    def test_fit_initialization_only(self):
        x, _ = data()
        q = FitQuantiles(x[:20, :22])
        original = q.knots.copy()
        q.transform(x[20:, :22]*1000)
        np.testing.assert_array_equal(q.knots, original)

    def test_constant_field(self):
        x, _ = data()
        x[:, 0] = 3
        z = FitQuantiles(x[:, :22]).transform(x[:, :22])
        self.assertTrue((z[:, 0] == 0).all())

    def test_identical_fixed_learned_initial(self):
        x, y = data()
        a = ObliviousRegressor(config(routing='fixed')); a.fit(x, y, fixed=0)
        b = ObliviousRegressor(config()); b.fit(x, y, fixed=0)
        np.testing.assert_array_equal(a.predict(x), b.predict(x))
        for pa, pb in zip(a.net.parameters(), b.net.parameters()):
            self.assertTrue(torch.equal(pa, pb))

    def test_fixed_routing_no_trainable_state(self):
        x, y = data()
        a = ObliviousRegressor(config(routing='fixed')); h = a.fit(x, y, fixed=4)
        for name, p in a.net.named_parameters():
            self.assertEqual(p.requires_grad, name.endswith('response'))
        self.assertTrue(all(d['routing_exactly_initial'] for row in h['curves'] for d in row['diagnostics']))

    def test_zero_residual_exact(self):
        x, y = data()
        a = ObliviousRegressor(config(origin='residual')); a.fit(x, y, fixed=0)
        np.testing.assert_array_equal(a.predict(x), x[:, 22:])

    def test_old_iron_exact(self):
        x, y = data()
        a = ObliviousRegressor(config(origin='residual')); a.fit(x, y, fixed=4)
        np.testing.assert_array_equal(a.predict(x)[:, 0], x[:, 22])

    def test_direct_nan_parent(self):
        x, y = data()
        a = ObliviousRegressor(config()); a.fit(x, y, fixed=4)
        p = a.predict(x)
        altered = x.copy(); altered[:, 22:] = np.nan
        np.testing.assert_array_equal(a.predict(altered), p)
        b = ObliviousRegressor(config()); b.fit(altered, y, fixed=4)
        np.testing.assert_array_equal(b.predict(altered), p)

    def test_fixed_ignores_selection(self):
        class Poison:
            def __iter__(self): raise AssertionError('Selection accessed in fixed training')
        x, y = data()
        a = ObliviousRegressor(config()); a.fit(x, y, selection=Poison(), fixed=4)

    def test_query_does_not_change_optimizer(self):
        x, y = data()
        a = ObliviousRegressor(config()); a.fit(x, y, selection=(x, y), fixed=4)
        b = ObliviousRegressor(config()); b.fit(x, y, selection=(x*100, -y), fixed=4)
        np.testing.assert_array_equal(a.predict(x), b.predict(x))

    def test_route_gradient_after_leaves(self):
        x, _ = data()
        z = FitQuantiles(x[:, :22]).transform(x[:, :22])
        layer = DecisionLayer(z, outputs=1, zero=True)
        layer(z).sum().backward()
        self.assertEqual(float(layer.selector.grad.norm()), 0)
        with torch.no_grad():
            layer.response.copy_(torch.randn_like(layer.response)*.1)
        layer.zero_grad(set_to_none=True)
        layer(z).square().sum().backward()
        self.assertGreater(float(layer.selector.grad.norm()), 0)
        self.assertGreater(float(layer.threshold.grad.norm()), 0)

    def test_learning_motion_and_gradient(self):
        x, y = data()
        a = ObliviousRegressor(config(origin='residual')); h = a.fit(x, y, fixed=4)
        row = h['curves'][-1]
        self.assertGreater(row['last_epoch_gradient_norm_sums']['routing'], 0)
        self.assertGreater(row['diagnostics'][0]['routing_parameter_motion']['threshold'], 0)

    def test_hierarchy_actual_state(self):
        x, y = data()
        a = ObliviousRegressor(config(hierarchical=True)); h = a.fit(x, y, fixed=4)
        self.assertEqual(len(a.net.layers), 2)
        self.assertEqual(a.net.layers[1].selector.shape[-1], 22+16*2)
        self.assertEqual(len(h['curves'][-1]['diagnostics']), 2)

    def test_save_load_exact(self):
        x, y = data()
        a = ObliviousRegressor(config(hierarchical=True)); a.fit(x, y, fixed=4)
        np.testing.assert_array_equal(a.predict(x), pickle.loads(pickle.dumps(a)).predict(x))

    def test_selection_only_checkpoint(self):
        x, y = data()
        a = ObliviousRegressor(config()); h = a.fit(x, y, selection=(x[:9], y[:9]))
        self.assertIn(h['steps'], [c['step'] for c in h['curves']])
        chosen = next(c for c in h['curves'] if c['step'] == h['steps'])
        self.assertEqual(chosen['selection']['score'], max(c['selection']['score'] for c in h['curves']))

    def test_input_validations(self):
        x, y = data()
        x[0, 0] = np.nan
        with self.assertRaises(ValueError): ObliviousRegressor(config()).fit(x, y, fixed=0)
        x, y = data(); x[:, 22:] = np.nan
        with self.assertRaises(ValueError): ObliviousRegressor(config(origin='residual')).fit(x, y, fixed=0)


if __name__ == '__main__':
    unittest.main()
