"""Boundary tests: no imputed rewards, exact parents, real updates, AST evidence."""
import importlib.util
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('v8_policy_under_test', HERE / 'policy.py')
p = importlib.util.module_from_spec(SPEC) if SPEC and (HERE / 'policy.py').exists() else None
if p is not None:
    SPEC.loader.exec_module(p)

CTX = dict(baseline='b', split='dev0', seed=1, metric='joint_wmape_score_v1', evidence_group='g')

def row(ident, delta=None, parent=None, round_number=1, seed=1, **kw):
    result = dict(id=ident, family='f', component='model', context={**CTX, 'seed': seed},
        split_role='development', official_score=None, uses_confirmation=False,
        status='completed' if delta is not None else 'unexecuted', delta=delta,
        seconds=1., parent_id=parent, round_number=round_number,
        created_at=f'2026-09-27T00:{round_number * 2:02d}:00+00:00',
        completed_at=f'2026-09-27T00:{round_number * 2 + 1:02d}:00+00:00')
    result.update(kw)
    return result

class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(p, 'v8 policy adapter must exist')

    def test_exact_context_parent_and_official_boundaries(self):
        parent = row('parent', .2)
        with self.assertRaisesRegex(ValueError, 'context'):
            p.audit([parent, row('child', .3, 'parent', 2, seed=2)])
        with self.assertRaisesRegex(ValueError, 'Official'):
            p.audit([row('bad', .1, official_score=96.5)])

    def test_unknown_failure_does_not_become_zero_reward(self):
        report = p.audit([row('unknown'), row('failed', status='failed')])
        self.assertEqual(report['completed_count'], 0)
        self.assertEqual(len(report['unknown_outcomes']), 2)
        self.assertIsNone(report['seed_variability']['f']['standard_deviation'])

    def test_feedback_updates_stall_then_changes_selection(self):
        parent = row('root', .2)
        first = row('one', .1, 'root', 2)
        second = row('two', .05, 'one', 3)
        state = p.update(None, [parent], [first])
        state = p.update(state, [parent, first], [second])
        proposals = [row('continue', parent='two', round_number=4),
                     row('explore', round_number=4, family='other')]
        selected = p.propose([parent, first, second], proposals, {}, state, capacity=1)
        self.assertEqual(selected['selected'], ['explore'])
        self.assertEqual(state['protected_slots'], 2)
        self.assertEqual(selected['receipts']['continue']['reason'], 'pivot_after_uninformative_rounds')
        self.assertEqual(state['version'], 2)
        self.assertEqual(p.update(state, [parent, first, second], [second]), state)

    def test_seed_variability_unknown_until_three_matched_repeats(self):
        records = []
        for seed, gain in [(1, .1), (2, .2), (3, .3)]:
            records += [row(f'p{seed}', 0., seed=seed), row(f'c{seed}', gain, f'p{seed}', 2,
                seed=seed, repeat_group='same_implementation', family='repeat')]
        short = p.audit(records[:4])['seed_variability']['repeat']
        self.assertIsNone(short['standard_deviation'])
        full = p.audit(records)['seed_variability']['repeat']
        self.assertAlmostEqual(full['standard_deviation'], .1)
        self.assertEqual(full['matched_seed_count'], 3)

    def test_ast_critic_ignores_prose_tuning_and_dead_helper(self):
        before = 'def fit(x):\n    return x * 2\n'
        after = 'def fit(x):\n    "new mechanism"\n    return x * 99\ndef dead(x):\n    return sum(x)\n'
        self.assertFalse(p.source_novelty(before, after, ['fit'])['structural_change'])
        changed = 'def fit(x):\n    return sum(x) / len(x)\n'
        self.assertTrue(p.source_novelty(before, changed, ['fit'])['structural_change'])

    def test_protected_capacity_changes_actions_not_only_receipt(self):
        records = [row('root', .5)]
        proposals = [row('exploit', parent='root', round_number=2),
                     row('new_a', family='a', round_number=2), row('new_b', family='b', round_number=2)]
        one = p.propose(records, proposals, {}, {'protected_slots': 1}, capacity=2)
        two = p.propose(records, proposals, {}, {'protected_slots': 2}, capacity=2)
        self.assertIn('exploit', one['selected'])
        self.assertEqual(set(two['selected']), {'new_a', 'new_b'})
        self.assertNotEqual(one['selected'], two['selected'])
        self.assertEqual(two['receipts']['new_a']['novelty']['status'], 'unknown')

    def test_replay_budget_slices_release_only_completed_feedback(self):
        proposals = [row('a', family='a'), row('b', family='b')]
        outcomes = [row('a', .1, family='a'), row('b', .2, family='b')]
        result = p.replay(proposals, outcomes, budgets=(.5, 1., 2.), capacities=(1, 2))
        self.assertEqual([x['completed'] for x in result[:3]], [0, 1, 2])
        self.assertEqual(result[0]['released_ids'], [])
        self.assertEqual(result[0]['spent_seconds'], 0.)
        self.assertEqual(result[0]['blocked_bundle_cost'], 1.)
        self.assertIsNone(result[0]['signed_best'])
        self.assertEqual(result[2]['released_ids'], ['a', 'b'])

    def test_replay_does_not_hide_failed_or_future_outcomes(self):
        proposals = [row('a'), row('b', family='b')]
        results = p.replay(proposals, [row('a', .1), row('b', status='failed')], budgets=(2.,), capacities=(1,))
        self.assertEqual(results[0]['unknown_proposals'], ['b'])
        self.assertEqual(results[0]['released_ids'], ['a'])

    def test_missing_parent_and_future_feedback_rejected(self):
        with self.assertRaisesRegex(ValueError, 'parent'):
            p.audit([row('orphan', .1, 'absent', 2)])
        with self.assertRaisesRegex(ValueError, 'Future'):
            p.propose([row('root', .1, round_number=5)], [row('p', round_number=2)], {}, None)

    def test_replay_budget_uses_only_menu_dependency_closure(self):
        jobs = {'old': {'seconds': 1000.}, 'ref': {'seconds': 2.},
                'a': {'seconds': 3., 'required_job_ids': ['ref']},
                'b': {'seconds': 5., 'required_job_ids': ['ref']}}
        self.assertEqual(p.menu_cost([row('a'), row('b')], jobs), 10.)

    def test_no_mutation_of_inputs(self):
        original = row('r', .1)
        p.audit([original])
        self.assertNotIn('comparison', original)

if __name__ == '__main__':
    unittest.main(verbosity=2)
