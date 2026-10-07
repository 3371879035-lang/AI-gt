import copy
import pickle
import unittest
import numpy as np
import torch
from pair_model import mix_rows, compatible_partners, PairWarm, PairDirect, recommended_configs, tensor_hash
from warm_model import WarmT2, FieldExpert
import sequential_model as cold


def tiny_checkpoint(seed=17):
    g = torch.Generator().manual_seed(seed)
    c, w = 4, 3
    random = lambda *shape: torch.randn(*shape, generator=g)*.08
    return dict(recipe=dict(backbone='additive', interaction_kind='product_augmented', mode='median_mae', width=w, depth=2,
                           input_features=['air_volume', 'cold_air_press', 'hot_air_press'], pair_names=[['air_volume', 'cold_air_press']]),
                cols=[1], center=[0., 0., 0.], scale=[1., 1., 1.], state_dict={
                    'log_center': torch.tensor([np.log(120)], dtype=torch.float32),
                    'backbone.input_weight': random(c, w), 'backbone.input_bias': random(c, w),
                    'backbone.coordinate_weight': random(1, 2, w),
                    'backbone.pair_weight': random(1, 2, w), 'backbone.pair_bias': random(1, w),
                    'backbone.weights.0': random(c, w, w), 'backbone.biases.0': random(c, w),
                    'median_head.weight': random(c, w, 1), 'median_head.bias': random(1)})


class PairChecks(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(31)
        self.x = g.normal(size=(40, 25))
        self.x[:, 21] = np.arange(40) % 2
        self.x[:, 22:24] = [500, 120]
        self.x[:, 24] = 120
        self.y = self.x[:, 22:24].copy()
        self.y[:, 1] += 1+.2*self.x[:, 0]
        self.y[:, 0] += .5*self.x[:, 1]
        self.q = self.x[:5].copy()
        self.q[:, 0] += .12
        self.cap = dict(experts=[tiny_checkpoint(s) for s in range(7)], parent_identity='tiny-no-official-data',
                        audit_binding=dict(query_truth_present=False))

    def warm(self, risk='mixup', kind='continue'):
        m = PairWarm(dict(method='pair_warm', kind=kind, max_steps=2, risk=risk))
        m.bind_capsule(self.cap)
        return m

    def direct(self, risk='mixup'):
        c = next(c for c in recommended_configs() if c['method'] == 'pair_direct')
        return PairDirect(dict(c, risk=risk, max_steps=2))

    def test_analytic_convex_feature_target_offset(self):
        raw = self.x[:4, :22]
        partners = np.array([2, 3, 0, 1])
        lam = np.array([.25, .5, .75, .125])
        x, y, b, d = mix_rows(raw, self.y[:4], np.random.default_rng(2), baseline=self.x[:4, 23], partners=partners, lambdas=lam)
        np.testing.assert_allclose(x, lam[:, None]*raw+(1-lam[:, None])*raw[partners], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(y, lam[:, None]*self.y[:4]+(1-lam[:, None])*self.y[partners])
        np.testing.assert_array_equal(b, lam*self.x[:4, 23]+(1-lam)*self.x[partners, 23])
        self.assertTrue(d['category_preserved_exact'])

    def test_category_and_singleton_preserved(self):
        raw = self.x[:7, :22].copy()
        raw[-1, 21] = 9
        ix = compatible_partners(raw, np.random.default_rng(9))
        self.assertEqual(ix[-1], 6)
        np.testing.assert_array_equal(raw[ix, 21], raw[:, 21])

    def test_cross_category_partner_rejected(self):
        with self.assertRaises(ValueError):
            mix_rows(self.x[:2, :22], self.y[:2], np.random.default_rng(2), partners=np.array([1, 0]))

    def test_nonconvex_coefficients_and_outside_rows_rejected(self):
        for args in [dict(lambdas=-.1), dict(lambdas=np.nan), dict(partners=np.arange(40)+40)]:
            with self.assertRaises(ValueError):
                mix_rows(self.x[:, :22], self.y, np.random.default_rng(2), **args)

    def test_endpoints_and_identity_are_bit_exact(self):
        raw, y = self.x[:, :22], self.y
        for args in [dict(lambdas=1.), dict(lambdas=.234, partners=np.arange(40))]:
            a, b, c, _ = mix_rows(raw, y, np.random.default_rng(9), baseline=self.x[:, 23], **args)
            np.testing.assert_array_equal(a, raw)
            np.testing.assert_array_equal(b, y)
            np.testing.assert_array_equal(c, self.x[:, 23])
        ix = compatible_partners(raw, np.random.default_rng(3))
        a, b, _, _ = mix_rows(raw, y, np.random.default_rng(9), partners=ix, lambdas=0.)
        np.testing.assert_array_equal(a, raw[ix])
        np.testing.assert_array_equal(b, y[ix])

    def test_mixed_products_differ_from_interpolated_products(self):
        raw = self.x[:2, :22].copy()
        raw[:, 21] = 0
        raw[:, :2] = [[2, 8], [8, 2]]
        mixed, _, _, _ = mix_rows(raw, self.y[:2], np.random.default_rng(1), partners=np.array([1, 0]), lambdas=.5)
        expert = FieldExpert(tiny_checkpoint())
        z = expert.encode(mixed)
        product = z[:, 0]*z[:, 1]
        self.assertTrue(torch.equal(product, torch.full_like(product, 25)))
        # An actual expert's nonlinear function must be evaluated on rawmix;
        # averaging the old predictions is a different function.
        with torch.no_grad():
            correct = expert(z)
            wrong = .5*expert(expert.encode(raw))+.5*expert(expert.encode(raw[::-1].copy()))
        self.assertGreater(float((correct-wrong).abs().max()), 1e-5)

    def test_warm_endpoint_matches_actual_gradients(self):
        m = self.warm('endpoint')
        m.fit(self.x, self.y, fixed=0, seed=11)
        for p in m.models.parameters():
            p.data.add_(.001)
        old_x = [e.encode(self.x[:, :22]) for e in m.models]
        d = m._delta(old_x)
        target = torch.tensor(self.y[:, 1], dtype=torch.float64)
        base = torch.tensor(self.x[:, 23], dtype=torch.float64)
        old_loss = (base+.25*d[:, 6]-.25*d[:, 0]+.5*d[:, :6].mean(1)-target).abs().mean()/self.y[:, 1].mean()
        old_loss.backward()
        grads = [None if p.grad is None else p.grad.clone() for p in m.models.parameters()]
        m.models.zero_grad()
        raw, t, b, _ = mix_rows(self.x[:, :22], self.y[:, 1], np.random.default_rng(6), baseline=self.x[:, 23], lambdas=1.)
        d = m._delta([e.encode(raw) for e in m.models])
        loss = (torch.tensor(b)+.25*d[:, 6]-.25*d[:, 0]+.5*d[:, :6].mean(1)-torch.tensor(t)).abs().mean()/self.y[:, 1].mean()
        self.assertTrue(torch.equal(old_loss, loss))
        loss.backward()
        self.assertTrue(all(p.grad is None if a is None else p.grad is not None and torch.equal(a, p.grad)
                            for a, p in zip(grads, m.models.parameters())))

    def test_warm_endpoint_training_exact_actual_continuation(self):
        for kind in ('continue', 'expand'):
            m = self.warm('endpoint', kind)
            old = WarmT2(dict(method='warm_t2', kind=kind, max_steps=2))
            old.bind_capsule(self.cap)
            a = m.fit(self.x, self.y, fixed=2, seed=11)
            b = old.fit(self.x, self.y, fixed=2, seed=11)
            self.assertEqual(tensor_hash(m.models), tensor_hash(old.models))
            np.testing.assert_array_equal(m.predict(self.q), old.predict(self.q))
            for ac, bc in zip(a['curves'], b['curves']):
                self.assertEqual({k: ac[k] for k in bc}, bc)

    def test_cold_endpoint_training_exact_actual_uniform(self):
        m = self.direct('endpoint')
        old = cold.create(next(c for c in cold.recommended_configs() if c['id'] == 'S_direct_uniform'))
        a = m.fit(self.x[:, :24], self.y, fixed=2)
        b = old.fit(self.x[:, :24], self.y, fixed=2)
        self.assertEqual(tensor_hash(m.net), tensor_hash(old.net))
        for ac, bc in zip(a['curves'], b['curves']):
            self.assertEqual({k: ac[k] for k in bc}, bc)

    def test_actual_zero_delta_and_old_iron(self):
        m = self.warm(kind='expand')
        m.fit(self.x, self.y, fixed=0, seed=11)
        np.testing.assert_array_equal(m.predict(self.q), self.q[:, 22:24])
        m.fit(self.x, self.y, fixed=2, seed=11)
        np.testing.assert_array_equal(m.predict(self.q)[:, 0], self.q[:, 22])

    def test_warm_frozen_reference_and_real_function_motion(self):
        m = self.warm(kind='expand')
        h = m.fit(self.x, self.y, fixed=2, seed=11)
        self.assertTrue(h['curves'][-1]['reference_unchanged'])
        self.assertTrue(all(not p.requires_grad for p in m.references.parameters()))
        self.assertGreater(h['curves'][-1]['mean_expert_delta_RMS'], 0)
        self.assertGreater(h['curves'][-1]['new_state_norm'], 0)
        self.assertTrue(all(e['category_preserved_exact'] and e['FIT_only'] for e in h['stage_events']))
        self.assertEqual(sum(e['FIT_rows'] for e in h['stage_events']), 80)

    def test_warm_full_formula_not_six_expert_average(self):
        m = self.warm()
        m.fit(self.x, self.y, fixed=2, seed=11)
        d = m._inference_delta(self.q)
        p = m.predict(self.q)
        for i in range(len(p)):
            shift = float(f'{self.q[i,24]+.25*d[i,6]+.25*d[i,1]:.10f}')-float(f'{self.q[i,24]:.10f}')
            expected = self.q[i, 23]+shift-.25*(d[i, 0]+d[i, 1])+.5*d[i, :6].mean()
            self.assertAlmostEqual(p[i, 1], expected, 12)

    def test_fixed_selection_poison_and_save_load(self):
        class Poison:
            def __iter__(self):
                raise AssertionError('Query/selection consumed')
        for factory, x, q in [(self.warm, self.x, self.q), (self.direct, self.x[:, :24], self.q[:, :24])]:
            a, b = factory(), factory()
            ha = a.fit(x, self.y, fixed=2, selection=Poison(), seed=11)
            hb = b.fit(x, self.y, fixed=2, seed=11)
            self.assertEqual(ha, hb)
            np.testing.assert_array_equal(a.predict(q), b.predict(q))
            np.testing.assert_array_equal(a.predict(q), pickle.loads(pickle.dumps(a)).predict(q))

    def test_direct_parent_slots_ignored(self):
        x = self.x[:, :24].copy()
        x[:, 22:] = np.nan
        m = self.direct()
        m.fit(x, self.y, fixed=2, seed=11)
        q = self.q[:, :24].copy()
        expected = m.predict(q)
        q[:, 22:] = np.nan
        np.testing.assert_array_equal(expected, m.predict(q))

    def test_query_grouping_does_not_change_state_or_prediction(self):
        for factory, x, q, module in [(self.warm, self.x, self.q, 'models'), (self.direct, self.x[:, :24], self.q[:, :24], 'net')]:
            m = factory()
            m.fit(x, self.y, fixed=2, seed=11)
            before = tensor_hash(getattr(m, module))
            np.testing.assert_allclose(m.predict(q), np.concatenate([m.predict(q[:2]), m.predict(q[2:])]), rtol=0, atol=1e-10)
            self.assertEqual(before, tensor_hash(getattr(m, module)))

    def test_selection_changes_only_selection_not_training_events(self):
        for factory, x, q in [(self.warm, self.x, self.q), (self.direct, self.x[:, :24], self.q[:, :24])]:
            a, b = factory(), factory()
            ha = a.fit(x, self.y, selection=(q, self.y[:5]), seed=11)
            hb = b.fit(x, self.y, selection=(q, self.y[:5]*1.2), seed=11)
            self.assertEqual(ha['stage_events'], hb['stage_events'])
            for ac, bc in zip(ha['curves'], hb['curves']):
                self.assertEqual(ac['training'], bc['training'])
                self.assertEqual(ac['actual_parameter_sha256'], bc['actual_parameter_sha256'])

    def test_capsule_with_truth_rejected(self):
        bad = copy.deepcopy(self.cap)
        bad['query_y'] = [1]
        with self.assertRaises(ValueError):
            self.warm().bind_capsule(bad)
        bad = copy.deepcopy(self.cap)
        bad['audit_binding']['query_truth_present'] = True
        with self.assertRaises(ValueError):
            self.warm().bind_capsule(bad)


if __name__ == '__main__':
    unittest.main()
