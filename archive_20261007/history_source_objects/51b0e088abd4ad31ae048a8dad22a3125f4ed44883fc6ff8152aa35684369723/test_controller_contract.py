"""Synthetic receipt engineering only: ZERO model/optimizer/GPU updates.

Fake complete-state/audit proofs are labelled simulation_only and exercise
controller rejects; they do not prove a real model saved/replayed correctly.
"""
from __future__ import annotations
import copy
import json
import time
import unittest
from pathlib import Path
import numpy as np
from control_schema import (SCOPES, ARMS, SSL_ARMS, STUDY_KEYS, AUDIT_FLAGS,
    ContractError, digest, file_sha, ids_sha, validate_worker_receipt)
from stage_controller import StageController
from local_scorer import LocalTruthProvider, score_completed_batch

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / ('engineering_fixture_%d' % time.time_ns())
FIXTURES.mkdir(parents=True)


def write(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return dict(path=str(p), sha256=file_sha(p))


class Clock:
    def __init__(self): self.value = 100.
    def __call__(self): self.value += 1.; return self.value


class Fixture:
    def __init__(self, label, main_error=2.):
        self.root = FIXTURES / label; self.root.mkdir()
        self.clock = Clock(); self.serial = 0; self.main_error = main_error
        self.query = {s:np.asarray([s + ':toyQ' + str(i) for i in range(3)]) for s in SCOPES}
        self.y = np.asarray([[100., 200.], [100., 200.], [100., 200.]])
        self.contract = dict(schema='feature_stage_study_contract_v1', simulation_only=True,
            study_binding={k:digest('synthetic:' + k) for k in STUDY_KEYS},
            scopes={}, seeds={s:42 for s in SCOPES}, max_workers=8, threads_per_worker=2,
            SSL_target=6000, head_targets=[6000, 12000, 20000], T2_reference_bindings={},
            stage_capsules={s:{a:dict(path=str(self.root / 'fake_capsule' / s / a),
                manifest_sha256=digest('synthetic:' + s + a)) for a in ('ssl', 'head')} for s in SCOPES},
            environment_contract=dict(path=str(self.root / 'fake_environment.json'), sha256=digest('synthetic:environment')),
            runtime_output_root=str(self.root / 'worker_outputs'), policy_source_sha256=digest('synthetic:policy'),
            local_scorer_source_sha256=file_sha(HERE / 'local_scorer.py'))
        self.references = {}; truth_bindings = {}
        for scope in SCOPES:
            ids = self.query[scope]
            bind = dict(FIT_features_sha256=digest(scope + ':synthetic_feature'),
                FIT_targets_sha256=digest(scope + ':synthetic_FIT_target'),
                ordered_FIT_ids_sha256=digest(scope + ':synthetic_FIT_IDs'),
                query_features_sha256=digest(scope + ':synthetic_query_features'), ordered_query_ids_sha256=ids_sha(ids.tolist()))
            self.contract['scopes'][scope] = bind
            prediction = self.root / 'references' / (scope + '.npz'); prediction.parent.mkdir(exist_ok=True)
            np.savez(prediction, query_ids=ids, prediction=self.y + 4.)
            source = write(self.root / 'references' / (scope + '_source.json'), dict(simulation_only=True, kind='synthetic_reference_source'))
            audit = write(self.root / 'references' / (scope + '_audit.json'), dict(simulation_only=True, passed=True, kind='synthetic_saved_audit'))
            refbind = dict(prediction_sha256=file_sha(prediction), source_result_sha256=source['sha256'],
                saved_audit_sha256=audit['sha256'], ordered_FIT_ids_sha256=bind['ordered_FIT_ids_sha256'],
                ordered_query_ids_sha256=bind['ordered_query_ids_sha256'])
            self.contract['T2_reference_bindings'][scope] = refbind
            proof = write(self.root / 'references' / (scope + '_admission.json'),
                dict(schema='feature_actual_sameFIT_T2_reference_admission_v1', simulation_only=True, scope=scope,
                     reference_binding=refbind, actual_same_FIT_T2=True, saved_source_recipe_ID_audit_passed=True,
                     source_recipe_version_sha256=digest('synthetic:recipe')))
            self.references[scope] = dict(prediction=dict(path=str(prediction), sha256=file_sha(prediction)),
                source_result=source, saved_audit=audit, root_reference_admission=proof)
            truth = self.root / 'metric_only' / (scope + '.npz'); truth.parent.mkdir(exist_ok=True)
            np.savez(truth, query_ids=ids, query_y=self.y)
            truth_bindings[scope] = dict(path=str(truth), sha256=file_sha(truth), ordered_query_ids_sha256=ids_sha(ids.tolist()))
        private = write(self.root / 'LOCAL_SYNTHETIC_METRIC_BINDINGS.json',
            dict(schema='feature_local_metric_only_bindings_v1', simulation_only=True, scopes=truth_bindings))
        self.provider = LocalTruthProvider(private, self.root, simulation_only=True)
        self.controller = StageController(self.contract, self.root, self.clock)

    def fake_result(self, intent):
        self.serial += 1
        folder = self.root / 'fake_receipts' / ('r%04d' % self.serial); folder.mkdir(parents=True)
        terminal = write(folder / 'TERMINAL_SYNTHETIC_NOT_MODEL.json',
            dict(simulation_only=True, not_a_model_state=True, chain=intent['chain_id'],
                 stage=intent['stage'], step=intent['target_step']))
        result = dict(schema='feature_stage_worker_receipt_v1', status='completed',
            intent_sha256=digest(intent), **{k:copy.deepcopy(intent[k]) for k in
                ('simulation_only', 'chain_id', 'scope', 'arm', 'stage', 'seed', 'study_binding', 'scope_binding',
                 'start_step', 'parent_checkpoint_sha256', 'ssl_boundary_checkpoint_sha256')},
            stage_completed_steps=intent['target_step'], segment_updates=intent['target_step']-intent['start_step'],
            backward_calls=intent['target_step']-intent['start_step'], optimizer_steps=intent['target_step']-intent['start_step'],
            terminal_checkpoint={**terminal, 'complete_state_sha256':digest('synthetic:' + str(self.serial))},
            query_truth_physically_absent=True, query_metrics_computed=False, elapsed_seconds=2., score=None,
            FIT_targets_physically_absent=intent['stage']=='ssl', query_features_physically_absent=intent['stage']=='ssl')
        if intent['stage'] == 'head':
            error = {'scratch_mae':4.5, 'random_frozen':6., 'identity_ssl_frozen':5.,
                     'marginal_ssl_frozen':self.main_error}[intent['arm']]
            if isinstance(error, dict): error = error[intent['scope']]
            p = folder / 'SYNTHETIC_PREDICTION.npz'
            np.savez(p, query_ids=self.query[intent['scope']], prediction=self.y + np.asarray(error))
            result['prediction'] = dict(path=str(p), sha256=file_sha(p),
                ordered_query_ids_sha256=self.contract['scopes'][intent['scope']]['ordered_query_ids_sha256'])
        else: result['prediction'] = None
        result_ref = write(folder / 'SYNTHETIC_RESULT.json', result)
        audit = dict(schema='feature_stage_saved_audit_v1', simulation_only=True, passed=True, optimizer_updates=0,
            worker_receipt_sha256=result_ref['sha256'], intent_sha256=digest(intent),
            study_binding=intent['study_binding'], scope_binding=intent['scope_binding'], stage=intent['stage'],
            stage_completed_steps=intent['target_step'], terminal_checkpoint_sha256=terminal['sha256'],
            complete_state_sha256=result['terminal_checkpoint']['complete_state_sha256'],
            **{k:True for k in AUDIT_FLAGS})
        if intent['stage']=='head': audit['prediction_sha256'] = result['prediction']['sha256']
        audit_ref = write(folder / 'SYNTHETIC_AUDIT.json', audit)
        return result_ref, audit_ref, result, audit

    def complete_intent(self, intent):
        result, audit, _, _ = self.fake_result(intent)
        self.controller.accept_worker_result(result['path'])
        self.controller.accept_saved_audit(audit['path'])
        return result, audit

    def complete_batch(self):
        while any(c['head_steps'] < self.controller.state['common_head_target'] for c in self.controller.state['chains'].values()):
            intents = self.controller.plan_next_intents()
            if not intents: raise RuntimeError('Synthetic controller unexpectedly stuck')
            for intent in intents: self.complete_intent(intent)

    def score_batch(self):
        batch = score_completed_batch(self.controller, self.references, self.provider)
        self.controller.accept_baseline_metrics(batch['baselines'])
        for feedback in batch['feedback']: self.controller.consume_feedback(feedback)
        return batch

    def decision(self, action='continue', target=12000):
        return dict(schema='feature_model_continuation_decision_v1', simulation_only=True,
            study_binding=self.contract['study_binding'], observation_sha256=self.controller.policy_observation()['observation_sha256'],
            policy_source_sha256=self.contract['policy_source_sha256'], from_step=self.controller.state['common_head_target'],
            to_step=target if action=='continue' else None, action=action, all12_matched_chains=True, restore_terminal_not_best=True)


class ControllerContractTests(unittest.TestCase):
    def fx(self, name, **kw): return Fixture(name, **kw)

    def test_SSL_intents_exclude_targets_and_query_and_cap8(self):
        f = self.fx('stage_closure')
        jobs = f.controller.plan_next_intents()
        self.assertEqual(len(jobs), 8)
        for job in jobs:
            if job['stage']=='ssl':
                self.assertEqual(set(job['scope_binding']), {'FIT_features_sha256', 'ordered_FIT_ids_sha256'})
                self.assertIsNone(job['parent_checkpoint'])
                self.assertIsNone(job['ssl_boundary_checkpoint'])
        self.assertEqual(f.controller.plan_next_intents(), [])

    def test_uncompleted_SSL_audit_never_admits_head(self):
        f = self.fx('SSL_audit_wait')
        job = next(j for j in f.controller.plan_next_intents() if j['stage']=='ssl')
        result, _, _, _ = f.fake_result(job)
        f.controller.accept_worker_result(result['path'])
        c = f.controller.state['chains'][job['chain_id']]
        self.assertEqual(c['ssl_steps'], 0)
        self.assertIsNone(c['ssl_terminal'])
        self.assertIsNone(c['stage_receipts'].get('head:6000'))
        self.assertFalse(any(j['chain_id']==job['chain_id'] for j in f.controller.plan_next_intents()))

    def test_bad_real_clock_or_backward_does_not_count_as_model_failure(self):
        f = self.fx('bad_count')
        job = f.controller.plan_next_intents()[0]
        ref, _, result, _ = f.fake_result(job)
        result['backward_calls'] -= 1
        bad = write(Path(ref['path']).parent / 'BAD_COUNTS.json', result)
        with self.assertRaises(ContractError): f.controller.accept_worker_result(bad['path'])
        f.controller.record_invalid_execution(digest(job), 'synthetic bad counter')
        c = f.controller.state['chains'][job['chain_id']]
        self.assertEqual(c['head_updates'] + c['SSL_updates'], 0)
        self.assertEqual(c['head_scores'], {})
        self.assertFalse(f.controller.state['invalid_executions'][0]['treated_as_negative_model_reward'])

    def test_changed_source_or_fixture_into_live_rejected(self):
        f = self.fx('source_change')
        job = f.controller.plan_next_intents()[0]
        ref, _, result, _ = f.fake_result(job)
        result['study_binding']['source_bundle_sha256'] = digest('changed')
        bad = write(Path(ref['path']).parent / 'CHANGED_SOURCE.json', result)
        with self.assertRaises(ContractError): f.controller.accept_worker_result(bad['path'])
        c = copy.deepcopy(f.contract); c['simulation_only'] = False
        with self.assertRaises(ContractError): StageController(c, f.root, f.clock)

    def test_zero_update_fresh_disk_audit_required(self):
        f = self.fx('freshdisk_audit')
        job = f.controller.plan_next_intents()[0]
        result, ref, _, audit = f.fake_result(job)
        f.controller.accept_worker_result(result['path'])
        for field, value in [('optimizer_updates',1), ('freshprocess_disk_saved_decode_checked',False), ('simulation_only',False)]:
            changed=copy.deepcopy(audit); changed[field]=value
            bad=write(Path(ref['path']).parent / ('BAD_'+field+'.json'), changed)
            with self.assertRaises(ContractError): f.controller.accept_saved_audit(bad['path'])
        self.assertTrue(f.controller.accept_saved_audit(ref['path']))

    def test_batch_provenance_gate_precedes_first_truth_read(self):
        f = self.fx('pretruth_partial')
        f.controller.plan_next_intents()
        with self.assertRaises(ContractError): score_completed_batch(f.controller, f.references, f.provider)
        self.assertEqual(f.provider.loads, 0)
        g = self.fx('pretruth_tamper'); g.complete_batch()
        terminal = next(iter(g.controller.state['chains'].values()))['head_terminal']
        Path(terminal['path']).write_text('tampered fixture', encoding='utf-8')
        with self.assertRaises(ContractError): score_completed_batch(g.controller, g.references, g.provider)
        self.assertEqual(g.provider.loads, 0)

    def test_primary_exact_stage_budget_feedback_consumed_once(self):
        f = self.fx('primary_budget'); f.complete_batch()
        c = f.controller.state['chains'].values()
        self.assertEqual(sum(x['SSL_updates'] for x in c), 36000)
        self.assertEqual(sum(x['head_updates'] for x in c), 72000)
        self.assertEqual(sum(x['SSL_backward_calls']+x['head_backward_calls'] for x in c), 108000)
        self.assertTrue(all(x['head_steps']==6000 for x in c))
        self.assertTrue(all(x['head_scores']=={} for x in c))
        batch=f.score_batch(); self.assertEqual(f.provider.loads, 3)
        before=len(f.controller.state['events'])
        self.assertFalse(f.controller.consume_feedback(batch['feedback'][0]))
        self.assertEqual(len(f.controller.state['events']), before)
        changed=copy.deepcopy(batch['feedback'][0]); changed['joint_score'] += .1
        with self.assertRaises(ContractError): f.controller.consume_feedback(changed)
        self.assertTrue(f.controller.gate_report()['passed'])
        self.assertEqual(f.controller.plan_next_intents(), [])

    def test_result_audit_replay_never_double_counts(self):
        f = self.fx('replay')
        job=f.controller.plan_next_intents()[0]
        result,audit=f.complete_intent(job)
        before=f.controller.snapshot()
        self.assertFalse(f.controller.accept_worker_result(result['path']))
        self.assertFalse(f.controller.accept_saved_audit(audit['path']))
        self.assertEqual(f.controller.snapshot(), before)

    def test_gate_blocks_mean_gain_with_one_losing_fold(self):
        f=self.fx('worst_fold',main_error={SCOPES[0]:6., SCOPES[1]:1., SCOPES[2]:1.})
        f.complete_batch(); f.score_batch()
        gate=f.controller.gate_report()
        self.assertGreater(gate['mean_delta_vs_T2'],0)
        self.assertFalse(gate['gates']['no_fold_joint_loss_vs_T2'])
        with self.assertRaises(ContractError): f.controller.consume_model_decision(f.decision())

    def test_gate_blocks_joint_gain_with_one_mean_target_worse(self):
        f=self.fx('target_tradeoff',main_error=[1.,5.]); f.complete_batch(); f.score_batch()
        gate=f.controller.gate_report()
        self.assertGreater(gate['mean_delta_vs_T2'],0)
        self.assertFalse(gate['gates']['neither_mean_target_WMAPE_worse'])
        with self.assertRaises(ContractError): f.controller.consume_model_decision(f.decision())

    def test_continue_requires_current_real_feedback_policy_source(self):
        f=self.fx('policy_bind'); f.complete_batch(); f.score_batch()
        for field,value in [('observation_sha256',digest('unknown history')),('policy_source_sha256',digest('other policy')),
                            ('to_step',20000),('restore_terminal_not_best',False),('all12_matched_chains',False)]:
            d=f.decision(); d[field]=value
            with self.assertRaises(ContractError): f.controller.consume_model_decision(d)

    def test_group_terminal_resume_and_276k_cap(self):
        f=self.fx('deep_exact'); f.complete_batch(); f.score_batch()
        old={k:v['head_terminal']['sha256'] for k,v in f.controller.state['chains'].items()}
        decision=f.decision(); self.assertTrue(f.controller.consume_model_decision(decision))
        self.assertFalse(f.controller.consume_model_decision(decision))
        jobs=f.controller.plan_next_intents()
        self.assertTrue(all(j['stage']=='head' and j['start_step']==6000 and j['target_step']==12000
                            and j['parent_checkpoint_sha256']==old[j['chain_id']] for j in jobs))
        for j in jobs: f.complete_intent(j)
        f.complete_batch(); f.score_batch(); f.controller.consume_model_decision(f.decision(target=20000))
        f.complete_batch(); f.score_batch()
        c=f.controller.state['chains'].values()
        self.assertEqual(sum(x['SSL_updates']+x['head_updates'] for x in c),276000)
        self.assertTrue(all(x['ssl_steps']==(6000 if x['arm'] in SSL_ARMS else 0) for x in c))
        with self.assertRaises(ContractError): f.controller.consume_model_decision(f.decision(target=40000))
        f.controller.consume_model_decision(f.decision(action='stop'))
        self.assertEqual(f.controller.state['phase'],'completed')

    def test_snapshot_recovery_preserves_inflight_and_rejects_changes(self):
        f=self.fx('recovery'); jobs=f.controller.plan_next_intents()
        f.complete_intent(jobs[0]); snap=f.controller.snapshot()
        clone=StageController(f.contract,f.root,f.clock).restore(snap)
        self.assertEqual(clone.snapshot(),snap)
        self.assertEqual(len(clone.state['inflight']),7)
        changed=copy.deepcopy(f.contract); changed['study_binding']['environment_sha256']=digest('new env')
        with self.assertRaises(ContractError): StageController(changed,f.root,f.clock).restore(snap)
        bad=copy.deepcopy(snap); bad['state']['common_head_target']=20000
        with self.assertRaises(ContractError): clone.restore(bad)

    def test_scoring_rejects_reference_swap_before_truth(self):
        f=self.fx('reference_swap'); f.complete_batch()
        bad=copy.deepcopy(f.references); bad[SCOPES[0]]['prediction']['sha256']=digest('deployment CSV')
        with self.assertRaises(ContractError): score_completed_batch(f.controller,bad,f.provider)
        self.assertEqual(f.provider.loads,0)


if __name__ == '__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ControllerContractTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(schema='feature_controller_synthetic_engineering_gate_v1',
        passed=result.wasSuccessful(),tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        fixture_root=str(FIXTURES),simulation_only=True,synthetic_receipt_state_machine_only=True,
        actual_model_optimizer_updates=0,actual_model_backward_calls=0,CUDA_updates=0,
        official_FIT_or_query_truth_read=False,SSH_or_process_launch=False,
        source_hashes={name:file_sha(HERE/name) for name in
            ('control_schema.py','stage_controller.py','local_scorer.py','test_controller_contract.py')},
        fake_receipt_counts_are_not_actual_research_updates=True,
        limitations=['No real worker, CUDA, environment or model saved-decode was validated by these fake receipts.',
            'No native adapter/process launch is implemented or admitted by this controller gate.',
            'The policy decision interface binds supplied actual history; this gate does not claim the independent policy learned.'])
    write(HERE/'CONTROLLER_SYNTHETIC_ENGINEERING_GATE.json',report)
    raise SystemExit(0 if result.wasSuccessful() else 1)
