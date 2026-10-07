"""Synthetic metadata contracts only: no fits, labels, models or array decoding.

Fixtures live below R3, have explicitly marked roots/reports, and opaque byte
sentinels rather than numerical arrays. A valid fixture means the metadata/hash
validator accepts its declared contract, never that a training result occurred.
"""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

KERNEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERNEL))
import graph_feedback as g
import search_policy as p

R3 = KERNEL.parent
REAL_HOME = R3 / 'model_dream/graph_diffusion'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding='utf-8')


def opaque(path, content=b'NOT_AN_ARRAY_OR_MODEL_FIXTURE'):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(content)
    return g.sha(path)


class Fixture:
    def __init__(self):
        self.temp = tempfile.TemporaryDirectory(prefix='graph_feedback_fixture_', dir=R3 / 'research_kernel/tests')
        self.root = Path(self.temp.name); self.home = self.root / 'model_dream/graph_diffusion'
        h = self.home; h.mkdir(parents=True)
        # Read source TEXT only, preserve real frozen scientific SHA, never import.
        (h / 'science.py').write_bytes((REAL_HOME / 'science.py').read_bytes())
        for name in ('fit_worker.py', 'cold_worker.py', 'run.py'):
            opaque(h / name, ('# synthetic stdlib metadata helper ' + name).encode())
        peer = h / 'PROVENANCE/GRAPH_DIFFUSION_INDEPENDENT_SOURCE_REVIEW.json'
        dump(peer, {'fixture': True})
        hashes = {name: g.sha(h / name) for name in ('science.py', 'fit_worker.py', 'cold_worker.py', 'run.py')}
        hashes[str(peer.relative_to(h)).replace('\\', '/')] = g.sha(peer)
        input_base = self.root / 'assets/frozen_inputs/data'
        data, parent_meta, parent_pred = (input_base / 'dataset.npz', input_base / 'parents_w07/dev0/metadata.json',
                                         input_base / 'parents_w07/dev0/predictions.npz')
        dh, pmh, pph = [opaque(path, path.name.encode()) for path in (data, parent_meta, parent_pred)]
        protocol = input_base / 'protocol.json'; opaque(protocol, b'fixture protocol metadata')
        external = self.root / 'inputs/external.py'; opaque(external, b'# fixture dependency')
        self.ready = dict(source_hashes=hashes, external_source_hashes={str(external): g.sha(external)},
            input_hashes={str(data): dh, str(parent_meta): pmh, str(parent_pred): pph, str(protocol): g.sha(protocol)},
            science_sha256=g.SCI, parent_recipe_hash='a'*64, parent_stage_hash=pmh,
            resource_profile=dict(native_threads=1, busy_cap=22, runtime_free_gib=5,
                                  preflight_free_gib=5.9, worker_budget_gib=1.4),
            expected_stage_rows=dict(selected=dict(fit=2, query=1), refit=dict(fit=3, query=1)))
        dump(h / 'READY.json', self.ready)
        self.controller = dict(pid=99, create_time=100., executable='fixture_python',
            cmdline=['fixture_python', '-X', 'utf8', '-B', str(h / 'run.py'), '--pair'],
            helper_sha256=hashes['run.py'], source_sha256=g.SCI)
        dump(h / 'PAIR_START.json', self.controller)
        self.gate = dict(status='ROOT_APPROVED_FIXED_DEV0_GRAPH_PAIR', ready_sha256=g.sha(h / 'READY.json'),
            fit_calls=4, sparse_solves=2, fresh_states=4, source_accepted=True,
            query_truth_absent_from_fit_worker=True, parent_recipe_hash='a'*64, science_peer_review=g.sha(peer))
        dump(h / 'ROOT_GATE.json', self.gate)
        self.capsules = {}; caps_hash = {}
        for stage, fit, query in (('selected', [0, 1], [2]), ('refit', [0, 1, 2], [3])):
            boundary = dict(stage=stage, fold='dev0', fit_ids=fit, query_ids=query,
                normalizer_fit_ids=fit, worker_target_ids=fit, fields=g.FIELDS,
                trained_targets=['Time'], units=g.UNITS, teacher_nodes={}, teacher_uses=[],
                fit_hash=g.b.row_hash(fit), query_hash=g.b.row_hash(query))
            capsule = dict(stage_boundary=boundary, science_sha256=g.SCI, parent_recipe_hash='a'*64,
                parent_stage_hash=pmh, parent_predictions_sha256=pph, data_hash=dh,
                actual_fit_calls=0, query_truth_in_capsule=False, all_fit_targets_decoded_only=fit,
                capsule_sha256=opaque(h / 'CAPSULES' / (stage + '.npz'), stage.encode()))
            dump(h / 'CAPSULES' / (stage + '.json'), capsule)
            self.capsules[stage] = capsule; caps_hash[stage] = g.sha(h / 'CAPSULES' / (stage + '.json'))
        prepared = dict(status='FIT_ONLY_CAPSULES_READY', capsules=caps_hash, actual_fit_calls=0,
            va_targets_decoded=0, selection_b_truth_in_fit_capsule=False, **self.resources())
        dump(h / 'PREPARED.json', prepared)
        self.pair = dict(status='FIXED_PAIR_SAVED_AND_FOUR_FRESH_STATES_VERIFIED', fit_calls=4,
            sparse_solves=2, fresh_states=4, epochs=0, optimizer_updates=0, vjp_calls=0,
            inner_truth_decoded_in_fit_or_cold=0, outer_scored=False, requires_independent_scorer=True,
            persisted={}, cold={})
        self.pers = {}; self.cold = {}
        for i, (arm, stage) in enumerate((a, s) for a in g.ARMS for s in g.STAGES):
            key = arm + '/' + stage; d = h / 'PRIVATE' / key; d.mkdir(parents=True)
            capsule = self.capsules[stage]; boundary = capsule['stage_boundary']; solves = int(arm == g.ARMS[1])
            opaque(d / 'MODEL.json', b'INVALID_JSON_MODEL_SENTINEL_' + key.encode())
            opaque(d / 'INPUT.npz', b'INVALID_NPZ_SENTINEL_' + key.encode())
            opaque(d / 'EXPECTED.npy', b'INVALID_NPY_SENTINEL_' + key.encode())
            settings = dict(arm=arm, stage=stage, science_sha256=g.SCI, stage_boundary=boundary,
                capsule_record_sha256=caps_hash[stage], parent_recipe_hash='a'*64, parent_stage_hash=pmh, data_hash=dh)
            dump(d / 'SETTINGS.json', settings)
            certificate = dict(rows=len(boundary['fit_ids']), arm=arm, solve_calls=solves,
                epochs=0, optimizer_updates=0, graph_fit_rows_only=True, query_rows_or_labels_in_graph=False,
                parent_used_in_fit=False, all_targets_from_currentfit=True, system_relative_residual=1e-15)
            dump(d / 'CURVES.json', dict(kind='ONE_TERMINAL_FIT_NO_EPOCH_SELECTION',
                query_metrics_absent=True, certificate=certificate))
            identity = self.identity('fit_worker.py', arm, stage, 110+i, 110.+i)
            dump(d / 'START.json', identity); self.launch(d, 'FIT', identity)
            persisted = dict(status='MODEL_INPUT_EXPECTED_CURVES_SAVED_BEFORE_COLD',
                files={n: g.sha(d / n) for n in g.FILES}, actual_fit_calls=1, sparse_solves=solves,
                epochs=0, optimizer_updates=0, vjp_calls=0, science_sha256=g.SCI,
                query_truth_decoded=0, stage_boundary=boundary, identity=identity, **self.resources())
            dump(d / 'PERSISTED.json', persisted); pd = g.sha(d / 'PERSISTED.json')
            self.pair['persisted'][key] = pd; self.pers[key] = persisted
            attempt = d / (stage + '_COLD_ATTEMPTS') / ('attempt_fixture_' + str(i)); attempt.mkdir(parents=True)
            fresh = opaque(attempt / 'FRESH.npy', (d / 'EXPECTED.npy').read_bytes())
            cold_identity = self.identity('cold_worker.py', arm, stage, 210+i, 210.+i, attempt.name)
            dump(attempt / 'START.json', cold_identity); self.launch(attempt, 'COLD', cold_identity)
            cold = dict(status='ONE_FRESH_REAL_STATE_EXACT', identity=cold_identity, science_sha256=g.SCI,
                persisted_sha256=pd, model_sha256=persisted['files']['MODEL.json'],
                input_sha256=persisted['files']['INPUT.npz'], expected_sha256=persisted['files']['EXPECTED.npy'],
                fresh_sha256=fresh, actual_fit_calls=0, model_restores=1, query_truth_decoded=0,
                order_exact=True, batch_exact=True, fresh_exact=True, **self.resources())
            cp = attempt / 'RECEIPT.json'; dump(cp, cold)
            self.pair['cold'][key] = dict(receipt=str(cp), sha256=g.sha(cp)); self.cold[key] = cold
            dump(d / 'COLD_COMPLETE.json', dict(receipt=str(cp), sha256=g.sha(cp), fresh_path=str(attempt / 'FRESH.npy')))
        dump(h / 'PAIR_COMPLETE.json', self.pair)
        selected = self.capsules['selected']; matched = g.matched(selected, selected['stage_boundary'])
        metrics = {k: dict(Iron_mae_ton=20., Iron_wmape=.04, Time_mae_min=t, Time_wmape=t/100)
                   for k, t in zip(('parent', *g.ARMS), (5., 13., 15.))}
        self.report = dict(status='COMPLETE_LOCAL_FIXED_DEV0_GRAPH_PAIR', scope=g.SCOPE, fold='dev0',
            matched=matched, fit_query_contract=selected['stage_boundary'], boundary_pass=True,
            matched_comparison_pass=True, comparison_proof={a: g.b.matched_comparison(matched, matched) for a in g.ARMS},
            target='Time', trained_targets=['Time'], complete=True, actual_fit_calls=4, sparse_solves=2,
            fresh_states=4, epochs=0, optimizer_updates=0, vjp_calls=0, metrics=metrics,
            delta_vs_parent=10., treatment_minus_control_min=2., proposed_dev1_eligible=False,
            requires_root_result_review_before_dev1=True, automatic_dev1_or_fullfit=False,
            scored_target_ids=selected['stage_boundary']['query_ids'], va_truth_decoded=0, official_gain=False,
            pair_complete_sha256=g.sha(h / 'PAIR_COMPLETE.json'), science_sha256=g.SCI,
            result_class='VALID_LOCAL_NEGATIVE', metadata_fixture=True, **self.resources())
        self.bind_report()

    def resources(self):
        return dict(native=[dict(num_threads=1)], resources=dict(cap=22, minimum_free_gib=8.,
            samples=[dict(kind='admission', busy_cores=1., free_gib=8., additional_cores=1),
                     dict(kind='runtime', busy_cores=2., free_gib=8.)]))

    def identity(self, helper, arm, stage, pid, created, attempt=None):
        cmd = ['fixture_python', '-X', 'utf8', '-B', str(self.home / helper), arm, stage]
        if attempt: cmd.append(attempt)
        cmd.extend(['--reservation-token', 'fixture_token_' + str(pid)])
        return dict(pid=pid, create_time=created, executable=cmd[0], cmdline=cmd,
                    helper_sha256=self.ready['source_hashes'][helper], source_sha256=g.SCI)

    def launch(self, directory, prefix, identity):
        launch = {k: identity[k] for k in ('pid', 'create_time', 'executable', 'cmdline')}
        dump(directory / 'LAUNCH.json', launch)
        reservation = dict(state='LAUNCHED', start_path=str(directory / 'START.json'), budget_gib=1.4,
            native_threads=1, helper_sha256=identity['helper_sha256'], source_sha256=g.SCI,
            cmdline=identity['cmdline'], identity=launch, token=identity['cmdline'][-1], owner=self.controller,
            admission=dict(free_gib=8., outstanding_gib=0., busy_cores=1., pending_native=0))
        dump(directory / (prefix + '.RESERVATION.json'), reservation)

    def bind_report(self):
        dump(self.home / 'REPORT.json', self.report)
        self.signal = dict(status='NEW_COMPLETE_LOCAL_RESULT_REQUIRES_ROOT_REFLECTION',
            report_sha256=g.sha(self.home / 'REPORT.json'), ready_sha256=g.sha(self.home / 'READY.json'),
            science_sha256=g.SCI, actual_fit_calls=4, fold='dev0', official_gain=False)
        dump(self.home / 'RESULT_SIGNAL.json', self.signal)

    def verify(self):
        return g.verify_complete(self.root, self.home, g.read(self.home / 'REPORT.json'), g.read(self.home / 'RESULT_SIGNAL.json'))

    def rebind_state(self, key):
        """Resign fixture hashes so semantic fault tests reach the intended guard."""
        d = self.home / 'PRIVATE' / key; pers = g.read(d / 'PERSISTED.json')
        pers['files'] = {n: g.sha(d / n) for n in g.FILES}; dump(d / 'PERSISTED.json', pers)
        pd = g.sha(d / 'PERSISTED.json'); self.pair['persisted'][key] = pd
        cp = Path(self.pair['cold'][key]['receipt']); cold = g.read(cp)
        cold['persisted_sha256'] = pd; dump(cp, cold)
        self.pair['cold'][key]['sha256'] = g.sha(cp)
        dump(d / 'COLD_COMPLETE.json', dict(receipt=str(cp), sha256=g.sha(cp), fresh_path=str(cp.parent / 'FRESH.npy')))
        dump(self.home / 'PAIR_COMPLETE.json', self.pair)
        self.report['pair_complete_sha256'] = g.sha(self.home / 'PAIR_COMPLETE.json'); self.bind_report()

    def cleanup(self): self.temp.cleanup()


class DecisionContracts(unittest.TestCase):
    def setUp(self):
        self.recipe = g.scientific_recipe(g.SCI, {'neighbors':16}, 'a'*64)

    def decide(self, parent=5., control=13., treatment=4., fold='dev0', prior=None):
        return g.decide_graph(self.recipe, dict(parent=parent, control=control, treatment=treatment), 'matched_scope', fold, prior=prior)

    def test_dev0_gain_has_four_remaining_calls(self):
        d = self.decide(); self.assertTrue(d['dev1_eligible']); self.assertFalse(d['fullfit_eligible'])
        self.assertEqual(d['budget']['spent_units'], 4); self.assertEqual(d['budget']['maximum_units'], 8)
        self.assertEqual(d['action'], 'CONTINUE_WITHIN_FIXED_BUDGET'); self.assertFalse(d['automatic_dispatch'])

    def test_weak_control_win_below_parent_is_mechanism_only(self):
        d = self.decide(treatment=10.)
        self.assertTrue(d['mechanism_evidence_vs_control']); self.assertFalse(d['candidate_gain_over_parent'])
        self.assertTrue(d['scientific_negative']); self.assertFalse(d['dev1_eligible'])

    def test_parent_win_but_control_loss_stops(self):
        d = self.decide(control=3.); self.assertTrue(d['candidate_gain_over_parent'])
        self.assertFalse(d['dev1_eligible']); self.assertTrue(d['scientific_negative'])

    def test_strict_gain_rejects_parent_tie(self): self.assertFalse(self.decide(treatment=5.)['dev1_eligible'])
    def test_strict_gain_rejects_control_tie(self): self.assertFalse(self.decide(control=4.)['dev1_eligible'])

    def test_real_negative_exact_recipe_only(self):
        d = self.decide(treatment=15.); self.assertEqual(d['action'], 'STOP_RECIPE_NO_PRIOR_BEST_GAIN')
        self.assertTrue(d['disable_exact_recipe']); self.assertFalse(d['disable_family'])
        changed = copy.deepcopy(self.recipe); changed['full_config']['fixed']['neighbors'] = 17
        self.assertFalse(p.is_recipe_disabled(changed, [p.RecipeDisable(**d['disabled_recipe'])]))

    def test_dev1_needs_previous_gain(self):
        for prior in (None, dict(fold='dev0', recipe_id=p.genotype_identity(self.recipe), dev1_eligible=False, scientific_negative=True)):
            with self.assertRaises(g.FeedbackError): self.decide(fold='dev1', prior=prior)

    def test_dev1_same_recipe_required(self):
        prior = self.decide(); prior['recipe_id'] = 'b'*64
        with self.assertRaises(g.FeedbackError): self.decide(fold='dev1', prior=prior)

    def test_dev1_gain_can_qualify_fullfit_but_exploration_budget_stops(self):
        d = self.decide(fold='dev1', prior=self.decide())
        self.assertTrue(d['fullfit_eligible']); self.assertEqual(d['action'], 'STOP_BUDGET')
        self.assertFalse(d['scientific_negative']); self.assertEqual(d['scientific_outcome'], 'QUALIFIED_GAIN')
        self.assertIn('SEPARATE_FULLFIT_BUDGET', d['fullfit_status']); self.assertFalse(d['automatic_dispatch'])

    def test_dev1_negative_not_fullfit(self):
        self.assertFalse(self.decide(treatment=15., fold='dev1', prior=self.decide())['fullfit_eligible'])

    def test_science_parent_and_config_affect_identity(self):
        for recipe in (g.scientific_recipe('b'*64, {'neighbors':16}, 'a'*64),
                       g.scientific_recipe(g.SCI, {'neighbors':17}, 'a'*64),
                       g.scientific_recipe(g.SCI, {'neighbors':16}, 'b'*64)):
            self.assertNotEqual(p.genotype_identity(recipe), p.genotype_identity(self.recipe))

    def test_identity_excludes_operational_caller_cap_fold(self):
        encoded = json.dumps(self.recipe); self.assertNotIn('busy_cap', encoded); self.assertNotIn('dev0', encoded)
        self.assertNotIn('run.py', encoded); self.assertEqual(self.recipe['pair_edges'], [])
        self.assertEqual(self.recipe['edge_semantics'], 'directed')

    def test_nonfinite_metrics_rejected(self):
        for value in (float('nan'), float('inf'), True):
            with self.assertRaises(p.PolicyInputError): self.decide(treatment=value)

    def test_engineering_resource_partial_and_untrained_not_negative(self):
        base = dict(target='Time', trained_targets=['Time'], actual_fit_calls=4, complete=True,
                    boundary_pass=True, matched_comparison_pass=True, delta_vs_parent=1.)
        cases = [dict(base, implementation_error='failed'), dict(base, actual_fit_calls=0),
                 dict(base, complete=False), dict(base, trained_targets=['Iron']), dict(base, matched_comparison_pass=False)]
        for record in cases:
            result = g.non_result(record); self.assertFalse(result['scientific_negative'])
            self.assertFalse(result['scientific_assessed']); self.assertIsNone(result['policy_reward'])


class ProofContracts(unittest.TestCase):
    def setUp(self): self.f = Fixture()
    def tearDown(self): self.f.cleanup()

    def test_complete_fixture_validates_hashes_without_model_or_array_decode(self):
        proof = self.f.verify(); self.assertEqual(len(proof['states']), 4)
        self.assertEqual(len(proof['solve_residuals']), 2)
        # MODEL is intentionally invalid JSON; success proves it was hash-only.
        with self.assertRaises(json.JSONDecodeError): g.read(self.f.home / 'PRIVATE/onehop_raw_labels/selected/MODEL.json')

    def test_persisted_model_tamper_rejected(self):
        opaque(self.f.home / 'PRIVATE/onehop_raw_labels/selected/MODEL.json', b'changed')
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_fresh_tamper_rejected(self):
        cp = Path(self.f.pair['cold']['onehop_raw_labels/selected']['receipt'])
        opaque(cp.parent / 'FRESH.npy', b'changed')
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_input_tamper_rejected(self):
        opaque(Path(next(iter(self.f.ready['input_hashes']))), b'changed')
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_input_hash_role_swap_rejected_even_inside_ready_set(self):
        capsule = self.f.capsules['selected']
        capsule['data_hash'] = capsule['parent_stage_hash']
        dump(self.f.home / 'CAPSULES/selected.json', capsule)
        prepared = g.read(self.f.home / 'PREPARED.json')
        prepared['capsules']['selected'] = g.sha(self.f.home / 'CAPSULES/selected.json')
        dump(self.f.home / 'PREPARED.json', prepared)
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_source_tamper_rejected(self):
        opaque(self.f.home / 'fit_worker.py', b'changed')
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_missing_fourth_state_rejected(self):
        del self.f.pair['cold']['onehop_raw_labels/refit']; dump(self.f.home / 'PAIR_COMPLETE.json', self.f.pair)
        self.f.report['pair_complete_sha256'] = g.sha(self.f.home / 'PAIR_COMPLETE.json'); self.f.bind_report()
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_excessive_solve_residual_rejected_with_valid_file_hashes(self):
        key = 'screened_multihop_labels/selected'; path = self.f.home / 'PRIVATE' / key / 'CURVES.json'
        curves = g.read(path); curves['certificate']['system_relative_residual'] = 1e-5
        dump(path, curves); self.f.rebind_state(key)
        with self.assertRaisesRegex(g.FeedbackError, 'solve residual'): self.f.verify()

    def test_cold_cannot_fit_even_with_rebound_pair_hash(self):
        key = 'onehop_raw_labels/selected'; cp = Path(self.f.pair['cold'][key]['receipt'])
        cold = g.read(cp); cold['actual_fit_calls'] = 1; dump(cp, cold); self.f.rebind_state(key)
        with self.assertRaisesRegex(g.FeedbackError, 'actual_fit_calls'): self.f.verify()

    def test_reused_cold_process_rejected_with_rebound_identity_hashes(self):
        key = 'onehop_raw_labels/refit'; cp = Path(self.f.pair['cold'][key]['receipt'])
        first = self.f.cold['onehop_raw_labels/selected']['identity']; cold = g.read(cp)
        cold['identity']['pid'] = first['pid']; cold['identity']['create_time'] = first['create_time']
        dump(cp, cold); dump(cp.parent / 'START.json', cold['identity'])
        self.f.launch(cp.parent, 'COLD', cold['identity']); self.f.rebind_state(key)
        with self.assertRaisesRegex(g.FeedbackError, 'reused a worker'): self.f.verify()

    def test_wrong_fit_count_in_persisted_rejected_with_valid_hashes(self):
        key = 'onehop_raw_labels/selected'; path = self.f.home / 'PRIVATE' / key / 'PERSISTED.json'
        pers = g.read(path); pers['actual_fit_calls'] = 0; dump(path, pers); self.f.rebind_state(key)
        with self.assertRaisesRegex(g.FeedbackError, 'actual_fit_calls'): self.f.verify()

    def test_resource_zero_fit_report_yields_no_reward_or_negative(self):
        self.f.report.update(complete=False, actual_fit_calls=0); self.f.bind_report()
        result = g.consume_graph(self.f.root)
        self.assertEqual(result['result_class'], 'NOT_RUN_RESOURCE_OR_SOURCE_ONLY')
        self.assertFalse(result['scientific_negative']); self.assertIsNone(result['policy_reward'])
        self.assertFalse(result['dev1_eligible'])

    def test_report_scope_or_parent_mismatch_rejected(self):
        self.f.report['matched']['parent_recipe_hash'] = 'b'*64; self.f.bind_report()
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_invented_delta_rejected(self):
        self.f.report['delta_vs_parent'] = -1.; self.f.bind_report()
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_false_eligibility_rejected(self):
        self.f.report['proposed_dev1_eligible'] = True; self.f.bind_report()
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_signal_wrong_report_hash_rejected(self):
        self.f.signal['report_sha256'] = 'b'*64; dump(self.f.home / 'RESULT_SIGNAL.json', self.f.signal)
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_boolean_fit_counter_rejected(self):
        self.f.report['actual_fit_calls'] = True; self.f.bind_report()
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_scorer_outside_query_rejected(self):
        self.f.report['scored_target_ids'] = [0]; self.f.bind_report()
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_root_gate_wrong_ready_rejected(self):
        self.f.gate['ready_sha256'] = 'b'*64; dump(self.f.home / 'ROOT_GATE.json', self.f.gate)
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_native_multiple_threads_rejected(self):
        self.f.report['native'][0]['num_threads'] = 2; self.f.bind_report()
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_sampled_resource_shortage_rejected(self):
        self.f.report['resources']['minimum_free_gib'] = 4.; self.f.bind_report()
        with self.assertRaises(g.FeedbackError): self.f.verify()

    def test_consumption_applies_exact_stop_and_repeat_is_idempotent(self):
        first = g.consume_graph(self.f.root)
        self.assertTrue(first['scientific_negative']); self.assertEqual(first['evidence_origin'], 'GENERATED_STDLIB_METADATA_FIXTURE')
        self.assertEqual(first['feedback_array_decodes'], 0)
        queue = g.read(self.f.root / 'runtime/QUEUE_DECISIONS.json')['decisions']['graph_diffusion']
        self.assertFalse(queue['dev1_eligible']); self.assertFalse(queue['fullfit_eligible']); self.assertTrue(queue['disable_exact_recipe'])
        hashes = {str(path): g.sha(path) for path in (self.f.root / 'runtime/GRAPH_FEEDBACK.json',
            self.f.root / 'runtime/QUEUE_DECISIONS.json', self.f.home / 'GRAPH_FEEDBACK.json')}
        second = g.consume_graph(self.f.root); self.assertTrue(second['idempotent'])
        self.assertEqual(hashes, {path: g.sha(path) for path in hashes})

    def test_changed_report_refuses_overwrite(self):
        g.consume_graph(self.f.root); queue = self.f.root / 'runtime/QUEUE_DECISIONS.json'; before = g.sha(queue)
        self.f.report['extra_metadata'] = 'changed'; self.f.bind_report()
        with self.assertRaises(g.FeedbackError): g.consume_graph(self.f.root)
        self.assertEqual(g.sha(queue), before)

    def test_explicit_new_review_preserves_first_receipt(self):
        g.consume_graph(self.f.root); history = self.f.root / 'runtime/GRAPH_FEEDBACK_HISTORY'
        first = {str(f): g.sha(f) for f in history.glob('*.json')}
        self.f.report['extra_metadata'] = 'new review'; self.f.bind_report()
        g.consume_graph(self.f.root, review_id='explicit_revision_review')
        self.assertEqual(len(list(history.glob('*.json'))), 2)
        self.assertEqual(first, {f: g.sha(f) for f in first})

    def test_missing_after_consumption_preserves_stop(self):
        g.consume_graph(self.f.root); queue = self.f.root / 'runtime/QUEUE_DECISIONS.json'; before = g.sha(queue)
        (self.f.home / 'REPORT.json').unlink()
        with self.assertRaises(g.FeedbackError): g.consume_graph(self.f.root)
        self.assertEqual(g.sha(queue), before)

    def test_concurrency_lock_fails_closed(self):
        runtime = self.f.root / 'runtime'; runtime.mkdir()
        opaque(runtime / 'GRAPH_FEEDBACK_CONSUME.lock', b'existing')
        with self.assertRaises(g.FeedbackError): g.consume_graph(self.f.root)

    def test_fixture_flag_cannot_be_removed(self):
        del self.f.report['metadata_fixture']; self.f.bind_report()
        with self.assertRaises(g.FeedbackError): g.consume_graph(self.f.root)

    def test_no_process_or_numeric_import_in_consumer(self):
        tree = g.ast.parse(Path(g.__file__).read_text(encoding='utf-8'))
        imports = [n.names[0].name for n in g.ast.walk(tree) if isinstance(n, g.ast.Import)]
        for prohibited in ('numpy', 'torch', 'scipy', 'subprocess', 'psutil'):
            self.assertNotIn(prohibited, imports)

    def test_output_receipt_excludes_rows_coefficients_and_predictions(self):
        receipt = g.consume_graph(self.f.root); encoded = json.dumps(receipt)
        for forbidden in ('fit_ids', 'query_ids', 'scored_target_ids', 'worker_target_ids', 'coefficients'):
            self.assertNotIn('"'+forbidden+'"', encoded)


if __name__ == '__main__': unittest.main()
