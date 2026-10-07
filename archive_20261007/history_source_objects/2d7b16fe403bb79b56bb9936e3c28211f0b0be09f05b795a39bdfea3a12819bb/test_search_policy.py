"""Scalar metadata and structural counterexamples only; zero training/data loads."""
import copy
import contextlib
from dataclasses import asdict
import hashlib
import io
import json
import pathlib
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
KERNEL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERNEL))
from search_policy import (Budget, Evidence, Measurement, Objective, PolicyInputError,
                           RecipeDisable, acquisition, canonical_genotype,
                           continuation_decision, genotype_identity, is_recipe_disabled,
                           main, rank_candidates)


def recipe(edges=None, operation='product', semantics='undirected', **changes):
    edges = [['a', 'b'], ['c', 'd']] if edges is None else copy.deepcopy(edges)
    config = dict(family='same_family', width=16, epochs=32, seed=2026100401,
                  input_features=['a', 'b', 'c', 'd'], quantiles=[.1, .5, .9],
                  interaction_kind=operation, pair_names=copy.deepcopy(edges),
                  preprocessing=dict(scale='fit_only', missing='fit_median'),
                  target_scope=['Time'])
    config.update(changes)
    return dict(operation=operation, edge_semantics=semantics, pair_edges=edges,
                full_config=config)


def objective(direction='minimize', name='TimeMAE', unit='minutes', targets=('Time',)):
    return Objective(name, direction, unit, targets)


def measure(value, name='TimeMAE', unit='minutes', scope='fixed_dev0_protocol_sha', ident='observed'):
    return Measurement(name, value, unit, scope, ident)


def references(best=8., parent=8.):
    return dict(prior_best=measure(best, ident='prior_best_receipt'),
                strong_parent=measure(parent, ident='strong_parent_receipt'))


def completed(value):
    return Evidence('completed', ('Time',), True, True, measure(value))


class DirectionContracts(unittest.TestCase):
    def test_legacy_argmax_LCB_prefers_worse_MAE_counterexample(self):
        forecasts = [dict(recipe=recipe(width=16), mean=-1., std=.1),
                     dict(recipe=recipe(width=32), mean=.3, std=.1)]
        old_utilities = [item['mean'] - .8 * item['std'] for item in forecasts]
        self.assertEqual(max(range(2), key=old_utilities.__getitem__), 1)
        ranked = rank_candidates(forecasts, objective(), .8)
        self.assertEqual(ranked[0]['recipe_id'], genotype_identity(forecasts[0]['recipe']))
        self.assertLess(ranked[0]['acquisition'], ranked[1]['acquisition'])

    def test_maximize_score_uses_UCB_not_LCB(self):
        score = objective('maximize', 'Score', 'points')
        forecasts = [dict(recipe=recipe(width=16), mean=2., std=.1),
                     dict(recipe=recipe(width=32), mean=1., std=3.)]
        old_LCB = [item['mean'] - .5 * item['std'] for item in forecasts]
        self.assertEqual(max(range(2), key=old_LCB.__getitem__), 0)
        ranked = rank_candidates(forecasts, score, .5)
        self.assertEqual(ranked[0]['recipe_id'], genotype_identity(forecasts[1]['recipe']))
        self.assertEqual(ranked[0]['acquisition'], 2.5)

    def test_beta_zero_order_tracks_declared_objective(self):
        items = [dict(recipe=recipe(width=w), mean=mu, std=9.)
                 for w, mu in [(16, 3.), (32, -2.), (64, .5)]]
        self.assertEqual([x['forecast_mean'] for x in rank_candidates(items, objective(), 0)], [-2., .5, 3.])
        self.assertEqual([x['forecast_mean'] for x in rank_candidates(items, objective('maximize'), 0)], [3., .5, -2.])

    def test_negative_std_and_beta_rejected(self):
        for mu, sigma, beta in [(0., -1., .5), (0., .1, -1.)]:
            with self.subTest(sigma=sigma, beta=beta), self.assertRaises(PolicyInputError):
                acquisition(mu, sigma, objective(), beta)

    def test_all_nonfinite_forecast_positions_rejected(self):
        for bad in [float('nan'), float('inf'), -float('inf'), True]:
            for position in range(3):
                args = [1., .1, .5]
                args[position] = bad
                with self.subTest(bad=str(bad), position=position), self.assertRaises(PolicyInputError):
                    acquisition(args[0], args[1], objective(), args[2])

    def test_finite_inputs_that_overflow_acquisition_rejected(self):
        with self.assertRaises(PolicyInputError):
            acquisition(1e308, 1e308, objective('maximize'), 1e308)

    def test_tied_forecasts_deterministic_under_candidate_order(self):
        items = [dict(recipe=recipe(width=w), mean=1., std=.2) for w in (16, 32)]
        forward = rank_candidates(items, objective(), .5)
        reverse = rank_candidates(list(reversed(items)), objective(), .5)
        self.assertEqual([x['recipe_id'] for x in forward], [x['recipe_id'] for x in reverse])
        self.assertTrue(all(x['forecast_only'] for x in forward))

    def test_duplicate_exact_forecasts_not_silently_merged(self):
        item = dict(recipe=recipe(), mean=1., std=.2)
        with self.assertRaises(PolicyInputError):
            rank_candidates([item, copy.deepcopy(item)], objective(), .5)


class IdentityContracts(unittest.TestCase):
    def test_old_feature_incidence_collision_now_distinct(self):
        first = recipe([['a', 'b'], ['c', 'd']])
        second = recipe([['a', 'c'], ['b', 'd']])
        def old_signature(r):
            edges = r['pair_edges']
            return (len(edges), tuple(any(name in edge for edge in edges) for name in ['a', 'b', 'c', 'd']))
        self.assertEqual(old_signature(first), old_signature(second))
        self.assertNotEqual(genotype_identity(first), genotype_identity(second))

    def test_undirected_product_edge_permutations_same_function_and_identity(self):
        a = recipe([['a', 'b'], ['c', 'd']])
        b = recipe([['d', 'c'], ['b', 'a']])
        self.assertEqual(genotype_identity(a), genotype_identity(b))
        values = dict(a=2., b=3., c=5., d=7.)
        output = lambda r: sum(values[x] * values[y] for x, y in r['pair_edges'])
        self.assertEqual(output(a), output(b))

    def test_dictionary_order_irrelevant_input_not_mutated(self):
        a = recipe()
        before = copy.deepcopy(a)
        b = dict(reversed(list(a.items())))
        b['full_config'] = dict(reversed(list(a['full_config'].items())))
        b['full_config']['preprocessing'] = dict(reversed(list(a['full_config']['preprocessing'].items())))
        self.assertEqual(genotype_identity(a), genotype_identity(b))
        self.assertEqual(a, before)

    def test_operation_distinguishes_old_nonproduct_bit_collision(self):
        a = recipe(operation='bivariate', semantics='directed')
        b = recipe(operation='pair_attention', semantics='directed')
        self.assertEqual(a['operation'] != 'product', b['operation'] != 'product')
        self.assertNotEqual(genotype_identity(a), genotype_identity(b))

    def test_directed_endpoint_order_preserved_for_asymmetric_function(self):
        a = recipe([['a', 'b']], operation='bivariate', semantics='directed')
        b = recipe([['b', 'a']], operation='bivariate', semantics='directed')
        self.assertNotEqual(genotype_identity(a), genotype_identity(b))
        values = dict(a=2., b=3.)
        output = lambda r: sum(10 * values[x] + values[y] for x, y in r['pair_edges'])
        self.assertNotEqual(output(a), output(b))

    def test_unproven_commutativity_rejected(self):
        with self.assertRaises(PolicyInputError):
            genotype_identity(recipe(operation='bivariate', semantics='undirected'))

    def test_semantic_feature_sequence_order_not_sorted(self):
        a = recipe()
        b = recipe(input_features=['d', 'c', 'b', 'a'])
        self.assertNotEqual(genotype_identity(a), genotype_identity(b))
        self.assertEqual(canonical_genotype(b)['full_config']['input_features'], ['d', 'c', 'b', 'a'])

    def test_semantic_quantile_head_sequence_not_sorted(self):
        self.assertNotEqual(genotype_identity(recipe()), genotype_identity(recipe(quantiles=[.9, .5, .1])))

    def test_duplicate_pair_multiplicity_retained(self):
        self.assertNotEqual(genotype_identity(recipe([['a', 'b']])),
                            genotype_identity(recipe([['a', 'b'], ['a', 'b']])))

    def test_all_config_fields_participate(self):
        self.assertNotEqual(genotype_identity(recipe()), genotype_identity(recipe(width=17)))
        self.assertNotEqual(genotype_identity(recipe()), genotype_identity(recipe(new_effective_setting=3)))
        self.assertNotEqual(genotype_identity(recipe()), genotype_identity(recipe(seed=2026100402)))

    def test_conflicting_actual_topology_or_operation_rejected(self):
        a = recipe()
        a['full_config']['pair_names'] = [['a', 'c'], ['b', 'd']]
        with self.assertRaises(PolicyInputError):
            genotype_identity(a)
        a = recipe()
        a['full_config']['interaction_kind'] = 'bivariate'
        with self.assertRaises(PolicyInputError):
            genotype_identity(a)

    def test_nonfinite_configuration_or_lossy_fallback_rejected(self):
        for bad in [float('nan'), float('inf'), object(), {1: 'bad_key'}]:
            with self.subTest(bad=type(bad).__name__), self.assertRaises(PolicyInputError):
                genotype_identity(recipe(new_effective_setting=bad))


class ContinuationContracts(unittest.TestCase):
    def decide(self, value=7., budget=None, refs=None, evidence=None, obj=None, **kwargs):
        return continuation_decision(recipe(), obj or objective(), evidence or completed(value),
                                     refs or references(), budget or Budget(1, 4, 'independent_fixed_recipe_budget'), **kwargs)

    def test_beating_weak_control_but_not_strong_parent_stops_exact_recipe(self):
        refs = dict(prior_best=measure(12., ident='old_weak_best'),
                    strong_parent=measure(8., ident='strong_parent'), control=measure(12., ident='weak_control'))
        decision = self.decide(value=9., refs=refs)
        self.assertEqual(decision['reference']['value'], 8.)
        self.assertEqual(decision['observed_gain'], -1.)
        self.assertEqual(decision['action'], 'STOP_RECIPE_NO_PRIOR_BEST_GAIN')
        self.assertTrue(decision['scientific_negative'])
        self.assertFalse(decision['continuation_allowed'])

    def test_beating_parent_but_not_historical_prior_best_stops(self):
        decision = self.decide(value=7.6, refs=references(best=7.5, parent=8.))
        self.assertEqual(decision['reference']['value'], 7.5)
        self.assertTrue(decision['scientific_negative'])

    def test_gain_and_remaining_budget_both_required(self):
        decision = self.decide(value=7.)
        self.assertTrue(decision['continuation_allowed'])
        self.assertEqual(decision['observed_gain'], 1.)
        self.assertFalse(decision['disable_exact_recipe'])
        self.assertFalse(decision['actual_fit_dispatched'])

    def test_success_does_not_extend_exhausted_budget(self):
        decision = self.decide(value=7., budget=Budget(4, 4, 'independent_budget'))
        self.assertEqual(decision['action'], 'STOP_BUDGET')
        self.assertEqual(decision['scientific_outcome'], 'QUALIFIED_GAIN')
        self.assertFalse(decision['scientific_negative'])
        self.assertTrue(decision['disable_exact_recipe'])
        self.assertFalse(decision['continuation_allowed'])

    def test_implementation_failure_not_scientific_negative(self):
        failed = Evidence('implementation_failure', ('Time',), True, False, measure(100.))
        decision = self.decide(evidence=failed)
        self.assertEqual(decision['action'], 'HOLD_ENGINEERING_REPAIR')
        self.assertFalse(decision['scientific_negative'])
        self.assertFalse(decision['scientific_assessed'])
        self.assertIsNone(decision['observed_gain'])
        self.assertFalse(decision['disable_exact_recipe'])

    def test_fault_can_consume_budget_without_becoming_scientific_failure(self):
        failed = Evidence('implementation_failure', (), False, False, None)
        decision = self.decide(evidence=failed, budget=Budget(4, 4, 'consumed_engineering_budget'))
        self.assertEqual(decision['action'], 'STOP_BUDGET')
        self.assertFalse(decision['scientific_negative'])
        self.assertEqual(decision['scientific_outcome'], 'IMPLEMENTATION_FAILURE_NOT_SCIENCE')

    def test_time_only_training_does_not_judge_Iron_failure(self):
        iron = objective(name='IronMAE', unit='tons', targets=('Iron',))
        obs = measure(100., name='IronMAE', unit='tons')
        refs = dict(prior_best=measure(10., name='IronMAE', unit='tons'),
                    strong_parent=measure(10., name='IronMAE', unit='tons'))
        evidence = Evidence('completed', ('Time',), True, True, obs)
        decision = self.decide(evidence=evidence, refs=refs, obj=iron)
        self.assertEqual(decision['action'], 'HOLD_UNTRAINED_TARGET')
        self.assertFalse(decision['scientific_negative'])
        self.assertFalse(decision['scientific_assessed'])
        self.assertFalse(decision['disable_exact_recipe'])

    def test_zero_training_parent_fixture_not_failed_target_model(self):
        evidence = Evidence('completed', ('Time',), False, True, measure(100.))
        decision = self.decide(evidence=evidence)
        self.assertEqual(decision['scientific_outcome'], 'TARGET_NOT_TRAINED_NOT_ASSESSED')
        self.assertFalse(decision['scientific_negative'])

    def test_explicit_not_trained_status_cannot_become_scientific_failure(self):
        evidence = Evidence('not_trained', ('Time',), True, True, measure(100.))
        decision = self.decide(evidence=evidence)
        self.assertEqual(decision['action'], 'HOLD_UNTRAINED_TARGET')
        self.assertFalse(decision['scientific_negative'])

    def test_unknown_target_can_hit_budget_without_target_failure_claim(self):
        evidence = Evidence('not_trained', (), False, False, None)
        decision = self.decide(evidence=evidence, budget=Budget(0, 0, 'no_training_authorized'))
        self.assertEqual(decision['action'], 'STOP_BUDGET')
        self.assertFalse(decision['scientific_assessed'])
        self.assertFalse(decision['scientific_negative'])

    def test_partial_or_unqualified_measurement_not_scientific_negative(self):
        for status in ('completed', 'running', 'queued', 'resource_deferred'):
            evidence = Evidence(status, ('Time',), True, False, measure(100.))
            decision = self.decide(evidence=evidence)
            self.assertFalse(decision['scientific_negative'])
            self.assertFalse(decision['disable_exact_recipe'])

    def test_exact_disable_does_not_ban_entire_family(self):
        decision = self.decide(value=9.)
        disabled = RecipeDisable(**decision['disabled_recipe'])
        self.assertTrue(is_recipe_disabled(recipe(), [disabled]))
        self.assertFalse(is_recipe_disabled(recipe(width=32), [disabled]))
        self.assertFalse(is_recipe_disabled(recipe([['a', 'c'], ['b', 'd']]), [disabled]))
        self.assertFalse(decision['disable_family'])
        with self.assertRaises(PolicyInputError):
            is_recipe_disabled(recipe(), [{'family': 'same_family'}])

    def test_strict_margin_and_equal_reference_do_not_continue(self):
        for value, margin in [(8., 0.), (7.5, .5)]:
            with self.subTest(value=value, margin=margin):
                decision = self.decide(value=value, minimum_gain=margin)
                self.assertFalse(decision['continuation_allowed'])
                self.assertTrue(decision['scientific_negative'])

    def test_maximization_observed_gain_uses_best_high_score(self):
        score = objective('maximize', 'Score', 'points')
        refs = dict(prior_best=measure(90., name='Score', unit='points'),
                    strong_parent=measure(95., name='Score', unit='points'))
        evidence = Evidence('completed', ('Time',), True, True, measure(96., name='Score', unit='points'))
        decision = self.decide(evidence=evidence, refs=refs, obj=score)
        self.assertEqual(decision['observed_gain'], 1.)
        self.assertTrue(decision['continuation_allowed'])

    def test_unit_or_scope_mismatch_rejected_not_counted_as_negative(self):
        for changed in (measure(7., unit='seconds'), measure(7., scope='dev1')):
            with self.subTest(unit=changed.unit, scope=changed.evaluation_scope), self.assertRaises(PolicyInputError):
                self.decide(evidence=Evidence('completed', ('Time',), True, True, changed))

    def test_missing_strong_parent_or_prior_best_rejected(self):
        for refs in (dict(prior_best=measure(8.)), dict(strong_parent=measure(8.))):
            with self.assertRaises(PolicyInputError):
                self.decide(refs=refs)

    def test_invalid_or_nonfinite_measurements_rejected(self):
        for bad in [float('nan'), float('inf'), True]:
            with self.assertRaises(PolicyInputError):
                measure(bad)
        missing = Evidence('completed', ('Time',), True, True, None)
        with self.assertRaises(PolicyInputError):
            self.decide(evidence=missing)

    def test_budget_bool_or_negative_counters_rejected(self):
        for spent, maximum in [(True, 4), (1, True), (-1, 4), (1, -1)]:
            with self.assertRaises(PolicyInputError):
                Budget(spent, maximum, 'budget')


class ExecutableContracts(unittest.TestCase):
    def invoke(self, mode, payload):
        stream = io.StringIO()
        with patch('sys.stdin', io.StringIO(json.dumps(payload))), contextlib.redirect_stdout(stream):
            main([mode])
        return json.loads(stream.getvalue())

    def test_stdin_identity_preserves_canonical_semantics(self):
        output = self.invoke('identity', recipe())
        self.assertEqual(output['recipe_id'], genotype_identity(recipe()))
        self.assertEqual(output['canonical_genotype'], canonical_genotype(recipe()))

    def test_stdin_rank_and_decide_are_metadata_only(self):
        ranked = self.invoke('rank', dict(objective=asdict(objective()), beta=0.,
                           candidates=[dict(recipe=recipe(width=16), mean=9., std=.1),
                                       dict(recipe=recipe(width=32), mean=7., std=.1)]))
        self.assertEqual(ranked[0]['recipe_id'], genotype_identity(recipe(width=32)))
        payload = dict(recipe=recipe(), objective=asdict(objective()), evidence=asdict(completed(9.)),
                       references={k: asdict(v) for k, v in references().items()},
                       budget=asdict(Budget(1, 4, 'cli_metadata_budget')), minimum_gain=0.)
        decision = self.invoke('decide', payload)
        self.assertFalse(decision['continuation_allowed'])
        self.assertTrue(decision['scientific_negative'])
        self.assertFalse(decision['actual_fit_dispatched'])

    def test_no_numerical_library_imported(self):
        self.assertFalse({'numpy', 'torch', 'scipy'} & set(sys.modules))


class RecordedResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed = []

    def addSuccess(self, test):
        self.passed.append(test.id())
        super().addSuccess(test)


def run_report():
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1, resultclass=RecordedResult).run(suite)
    old = pathlib.Path(r'D:\AI+钢铁1\driver\dream_v7.py')
    old_bytes = old.read_bytes()
    old_lines = old_bytes.decode('utf-8-sig').splitlines()
    sha = lambda path: hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    report = dict(status='STDLIB_POLICY_CONTRACTS_PASS' if result.wasSuccessful() else 'CONTRACTS_FAILED',
                  tests_run=result.testsRun, passed=result.passed,
                  failures=[test.id() for test, _ in result.failures],
                  errors=[test.id() for test, _ in result.errors],
                  search_policy_sha256=sha(KERNEL/'search_policy.py'),
                  tests_sha256=sha(__file__), old_source_path=str(old),
                  old_source_sha256=hashlib.sha256(old_bytes).hexdigest(),
                  old_source_key_lines={str(n): old_lines[n-1] for n in
                                        list(range(74,82))+list(range(132,138))+[157,173,181,184]},
                  old_direction_counterexample=dict(objective='minimize MAE-PREF', beta=.8,
                      mean=[-1.,.3], std=[.1,.1], old_LCB=[-1.08,.22],
                      old_argmax_selected=1, new_minLCB_selected=0),
                  old_topology_counterexample=dict(first_edges=[['a','b'],['c','d']],
                      second_edges=[['a','c'],['b','d']], old_edge_count=2,
                      old_incidence_bits=[True,True,True,True],
                      first_new_identity=genotype_identity(recipe([['a','b'],['c','d']])),
                      second_new_identity=genotype_identity(recipe([['a','c'],['b','d']]))),
                  actual_fit_calls=0, labels_loaded=0, official_target_decodes=0,
                  numerical_library_imports=0, old_source_modified=False,
                  queue_or_monitor_integrated=False, observed_score_improvement=None,
                  meta_policy_superiority_over_static_policy=None,
                  limits=['Caller must instantiate explicit named topology semantics and supply complete effective config; ordered execution lists remain ordered.',
                          'Required trained-target declarations and qualified scope/source/budget receipts must come from real actual caller; metadata tests cannot establish their truth.',
                          'Recipe SHA256 is full structural identity; no mathematical guarantee against all cryptographic hash collisions or equivalence detection between different functions.',
                          'Forecast ranking and scalar gates are corrected engineering behavior, not evidence of scientific gain or superior search performance.'])
    (KERNEL/'SEARCH_POLICY_REPORT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf-8')
    print(json.dumps(dict(status=report['status'], tests_run=result.testsRun,
                         search_policy_sha256=report['search_policy_sha256'],
                         tests_sha256=report['tests_sha256'], actual_fit_calls=0, labels_loaded=0)))
    return result.wasSuccessful()


if __name__ == '__main__':
    raise SystemExit(0 if run_report() else 1)
