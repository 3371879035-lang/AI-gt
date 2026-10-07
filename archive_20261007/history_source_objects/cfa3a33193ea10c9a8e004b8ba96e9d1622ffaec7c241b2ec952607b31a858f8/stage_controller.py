"""Pure stage scheduler with real receipt/audit/score replay gates.

This module never starts processes, uses SSH, changes a CURRENT pointer, reads
targets, or imports a training model. A separately admitted native adapter owns
launches. Every returned intent is content-addressed and single-consumption.
"""
from __future__ import annotations
import copy
import json
import time
from pathlib import Path
from control_schema import (SCOPES, ARMS, SSL_ARMS, SSL_TARGET, HEAD_TARGETS,
    ContractError, require, digest, file_sha, hash64, finite, chain_id, stage_binding,
    validate_study, validate_worker_receipt, validate_saved_audit)


class StageController:
    def __init__(self, contract, artifact_root, clock=time.time):
        self.contract = copy.deepcopy(validate_study(contract))
        self.contract_sha256 = digest(self.contract)
        self.artifact_root = Path(artifact_root).resolve()
        self.clock = clock
        self.state = dict(schema='feature_stage_controller_state_v1', contract_sha256=self.contract_sha256,
            study_binding=copy.deepcopy(contract['study_binding']), simulation_only=contract['simulation_only'],
            common_head_target=6000, phase='primary_staged', serial=0, chains={}, inflight={},
            consumed_worker={}, consumed_audits={}, consumed_feedback={}, consumed_decisions={},
            baseline_metrics={}, primary_gate=None, decisions=[], invalid_executions=[], events=[])
        for scope in SCOPES:
            for arm in ARMS:
                self.state['chains'][chain_id(scope, arm)] = dict(scope=scope, arm=arm,
                    seed=contract['seeds'][scope], ssl_steps=0, head_steps=0, ssl_terminal=None,
                    head_terminal=None, stage_receipts={}, head_scores={}, status='cold',
                    SSL_updates=0, head_updates=0, SSL_backward_calls=0, head_backward_calls=0,
                    audited_available_cost_seconds=0., worker_elapsed_seconds=0.)

    def _event(self, kind, data):
        self.state['serial'] += 1
        previous = self.state['events'][-1]['event_sha256'] if self.state['events'] else None
        event = dict(serial=self.state['serial'], kind=kind, data=copy.deepcopy(data),
                     controller_observed_at=float(self.clock()), previous_event_sha256=previous)
        event['event_sha256'] = digest(event)
        self.state['events'].append(event)

    def _artifact(self, ref):
        p = Path(ref['path']).resolve()
        require(p.is_relative_to(self.artifact_root), 'Artifact escaped admitted private artifact root')
        require(p.is_file() and file_sha(p) == ref['sha256'], 'Artifact bytes do not match receipt')
        return p

    def _outstanding(self, name):
        return any(v['intent']['chain_id'] == name for v in self.state['inflight'].values())

    def plan_next_intents(self):
        require(self.state['phase'] not in ('stopped_fixed_recipe', 'completed'), 'This fixed study is closed')
        if self.state['phase'] == 'await_model_decision':
            return []
        room = self.contract['max_workers'] - len(self.state['inflight'])
        planned = []
        for name, chain in self.state['chains'].items():
            if len(planned) >= room:
                break
            if self._outstanding(name):
                continue
            ssl = chain['arm'] in SSL_ARMS and chain['ssl_steps'] < SSL_TARGET
            stage = 'ssl' if ssl else 'head'
            start = chain['ssl_steps'] if ssl else chain['head_steps']
            target = SSL_TARGET if ssl else self.state['common_head_target']
            if start >= target:
                continue
            require(not ssl or start == 0, 'No partial SSL receipt masquerades as completed endpoint')
            if not ssl and chain['arm'] in SSL_ARMS:
                require(chain['ssl_terminal'] is not None and chain['ssl_steps'] == SSL_TARGET,
                        'Head must wait for audited fixed SSL terminal')
            parent = None if start == 0 else chain['head_terminal']['sha256']
            boundary = chain['ssl_terminal']['sha256'] if not ssl and chain['arm'] in SSL_ARMS else None
            intent = dict(schema='feature_stage_launch_intent_v1', simulation_only=self.contract['simulation_only'],
                launch_authorized=not self.contract['simulation_only'], ordinal=self.state['serial'] + 1,
                chain_id=name, scope=chain['scope'], arm=chain['arm'], stage=stage, seed=chain['seed'],
                start_step=start, target_step=target, study_binding=copy.deepcopy(self.contract['study_binding']),
                scope_binding=stage_binding(self.contract['scopes'][chain['scope']], stage),
                parent_checkpoint_sha256=parent, ssl_boundary_checkpoint_sha256=boundary,
                threads_per_worker=2, primary_gate_required_for_deeper=target > 6000,
                target_is_administrative_not_learned_stop=True)
            intent.update(capsule=copy.deepcopy(self.contract['stage_capsules'][chain['scope']][stage]),
                environment_contract=copy.deepcopy(self.contract['environment_contract']),
                parent_checkpoint=None if parent is None else
                    {k:chain['head_terminal'][k] for k in ('path', 'sha256')},
                ssl_boundary_checkpoint=None if boundary is None else
                    {k:chain['ssl_terminal'][k] for k in ('path', 'sha256')},
                output_dir=str(Path(self.contract['runtime_output_root']) / name /
                    ('%06d_%s_%d_to_%d' % (intent['ordinal'], stage, start, target))))
            if target > 6000:
                require(self.state['primary_gate'] and self.state['primary_gate']['passed'], 'Primary gate not passed')
                require(self.state['decisions'] and self.state['decisions'][-1]['to_step'] == target,
                        'Deep stage requires actual consumed model decision')
            intent_sha = digest(intent)
            self.state['inflight'][intent_sha] = dict(intent=intent, issued_at=float(self.clock()),
                child_identity=None, result=None, result_sha256=None, result_observed_at=None)
            chain['status'] = stage + '_intent_issued'
            self._event('launch_intent_created', dict(intent_sha256=intent_sha, intent=intent))
            planned.append(intent)
        return planned

    def bind_child_identity(self, intent_sha, identity):
        require(intent_sha in self.state['inflight'], 'Unissued launch identity')
        require(set(identity) == {'pid', 'create_time', 'exe', 'cmdline'}, 'Exact own-child identity')
        require(type(identity['pid']) is int and identity['pid'] > 0 and finite(identity['create_time'])
                and isinstance(identity['exe'], str) and isinstance(identity['cmdline'], list)
                and all(isinstance(x, str) for x in identity['cmdline']), 'Own-child identity values')
        slot = self.state['inflight'][intent_sha]
        require(slot['child_identity'] in (None, identity), 'Cannot replace an existing process identity')
        slot['child_identity'] = copy.deepcopy(identity)
        self._event('own_child_identity_bound', dict(intent_sha256=intent_sha, identity=identity))

    def accept_worker_result(self, result_path):
        ref = dict(path=str(result_path), sha256=file_sha(result_path))
        self._artifact(ref)
        result = json.loads(Path(result_path).read_text(encoding='utf-8-sig'))
        token = result.get('intent_sha256')
        if token in self.state['consumed_worker']:
            require(self.state['consumed_worker'][token] == ref['sha256'], 'Conflicting worker receipt replay')
            return False
        require(token in self.state['inflight'], 'Unissued/unknown worker result')
        slot = self.state['inflight'][token]
        if slot['result_sha256'] is not None:
            require(slot['result_sha256'] == ref['sha256'], 'Conflicting pending receipt')
            return False
        if not self.contract['simulation_only']:
            require(slot['child_identity'] is not None, 'Live result lacks admitted own process identity')
        validate_worker_receipt(slot['intent'], result)
        self._artifact(result['terminal_checkpoint'])
        if slot['intent']['stage'] == 'head':
            self._artifact(result['prediction'])
        slot['result'] = result
        slot['result_sha256'] = ref['sha256']
        slot['result_path'] = ref['path']
        slot['result_observed_at'] = float(self.clock())
        self.state['chains'][result['chain_id']]['status'] = result['stage'] + '_waiting_saved_audit'
        self._event('completed_worker_receipt_awaiting_audit', dict(intent_sha256=token, worker_receipt_sha256=ref['sha256']))
        return True

    def accept_saved_audit(self, audit_path):
        ref = dict(path=str(audit_path), sha256=file_sha(audit_path))
        self._artifact(ref)
        audit = json.loads(Path(audit_path).read_text(encoding='utf-8-sig'))
        token = audit.get('intent_sha256')
        if token in self.state['consumed_audits']:
            require(self.state['consumed_audits'][token] == ref['sha256'], 'Conflicting audit replay')
            return False
        require(token in self.state['inflight'], 'Audit for unknown launch intent')
        slot = self.state['inflight'][token]
        require(slot['result'] is not None, 'Audit cannot precede a completed receipt')
        intent, result = slot['intent'], slot['result']
        validate_saved_audit(intent, result, slot['result_sha256'], audit)
        # Recheck terminal and prediction bytes at the moment execution becomes usable.
        self._artifact(result['terminal_checkpoint'])
        if intent['stage'] == 'head':
            self._artifact(result['prediction'])
        chain = self.state['chains'][intent['chain_id']]
        stage = intent['stage']
        updates = result['segment_updates']
        available_at = float(self.clock())
        execution = dict(intent=copy.deepcopy(intent), worker_receipt_path=slot['result_path'],
            worker_receipt_sha256=slot['result_sha256'], saved_audit_path=ref['path'], saved_audit_sha256=ref['sha256'],
            terminal_checkpoint=copy.deepcopy(result['terminal_checkpoint']), prediction=copy.deepcopy(result.get('prediction')),
            stage_completed_steps=intent['target_step'], completed_segment_updates=updates,
            backward_calls=result['backward_calls'], optimizer_steps=result['optimizer_steps'],
            worker_elapsed_seconds=float(result['elapsed_seconds']),
            audited_available_cost_seconds=max(0., available_at-slot['issued_at']),
            receipt_to_audit_seconds=max(0., available_at-slot['result_observed_at']), audited_available_at=available_at,
            score=None, audit_passed=True)
        chain['stage_receipts'][stage + ':' + str(intent['target_step'])] = execution
        chain[stage + '_steps'] = intent['target_step']
        chain[stage + '_terminal'] = copy.deepcopy(result['terminal_checkpoint'])
        counter_name = 'SSL' if stage == 'ssl' else 'head'
        chain[counter_name + '_updates'] += updates
        chain[counter_name + '_backward_calls'] += result['backward_calls']
        chain['worker_elapsed_seconds'] += result['elapsed_seconds']
        chain['audited_available_cost_seconds'] += execution['audited_available_cost_seconds']
        chain['status'] = 'head_ready' if stage == 'ssl' else 'head_waiting_local_score'
        self.state['consumed_worker'][token] = slot['result_sha256']
        self.state['consumed_audits'][token] = ref['sha256']
        del self.state['inflight'][token]
        self._event('saved_audit_execution_committed', dict(chain_id=intent['chain_id'], stage=stage,
            stage_completed_steps=intent['target_step'], execution=execution))
        return True

    def record_invalid_execution(self, intent_sha, reason):
        require(intent_sha in self.state['inflight'], 'Invalid evidence must bind this study intent')
        require(isinstance(reason, str) and reason, 'Traceable invalid-execution reason')
        record = dict(intent_sha256=intent_sha, reason=reason, treated_as_negative_model_reward=False,
                      automatic_retry=False, preserved=True)
        self.state['invalid_executions'].append(record)
        self._event('invalid_execution_preserved_no_quality', record)

    def scoring_inputs(self, step):
        require(step == self.state['common_head_target'], 'Only current common terminal may supply feedback')
        require(not self.state['inflight'], 'All batch artifacts must be completed/audited before local truth')
        inputs = []
        for name, chain in self.state['chains'].items():
            require(chain['head_steps'] == step and 'head:' + str(step) in chain['stage_receipts'],
                    'All twelve matched terminal heads must be audited before scoring')
            execution = chain['stage_receipts']['head:' + str(step)]
            require(execution['audit_passed'], 'Missing saved audit')
            inputs.append(dict(chain_id=name, scope=chain['scope'], arm=chain['arm'], seed=chain['seed'],
                execution=copy.deepcopy(execution), scope_binding=copy.deepcopy(self.contract['scopes'][chain['scope']])))
        require(len(inputs) == 12, 'Exactly all twelve terminal heads')
        return inputs

    def accept_baseline_metrics(self, baselines):
        self.scoring_inputs(self.state['common_head_target'])
        require(set(baselines) == set(SCOPES), 'Three fixed baseline metrics required')
        for scope, item in baselines.items():
            require(item.get('schema') == 'feature_local_T2_metric_receipt_v1'
                    and item.get('simulation_only') == self.contract['simulation_only']
                    and item.get('scope') == scope and item.get('study_binding') == self.contract['study_binding'],
                    'Actual same-scope baseline receipt')
            require(item.get('reference_binding') == self.contract['T2_reference_bindings'][scope]
                    and item.get('actual_same_FIT_T2') is True and item.get('own_inner_only') is True,
                    'Historical/full-deployment prediction is not a matched T2 reference')
            self._metrics(item)
        if self.state['baseline_metrics']:
            require(self.state['baseline_metrics'] == baselines, 'Baseline feedback cannot be retuned or replaced')
            return False
        self.state['baseline_metrics'] = copy.deepcopy(baselines)
        self._event('local_same_FIT_T2_metrics_bound', dict(receipts=baselines))
        return True

    @staticmethod
    def _metrics(item):
        w = item.get('wmape_by_target')
        require(isinstance(w, list) and len(w) == 2 and all(finite(v) and v >= 0 for v in w), 'Two actual finite target WMAPEs')
        require(finite(item.get('joint_score')) and abs(item['joint_score']-(100-50*sum(w))) <= 1e-10,
                'Joint score does not agree with target WMAPEs')

    def consume_feedback(self, feedback):
        require(feedback.get('schema') == 'feature_local_score_receipt_v1', 'Local feedback schema')
        name, step = feedback.get('chain_id'), feedback.get('head_step')
        require(name in self.state['chains'], 'Feedback for unseen branch')
        key = name + ':' + str(step)
        feedback_sha = digest(feedback)
        if key in self.state['consumed_feedback']:
            require(self.state['consumed_feedback'][key] == feedback_sha, 'Conflicting feedback replay')
            return False
        self.scoring_inputs(step)
        chain = self.state['chains'][name]
        execution = chain['stage_receipts']['head:' + str(step)]
        require(feedback.get('simulation_only') == self.contract['simulation_only']
                and feedback.get('study_binding') == self.contract['study_binding']
                and feedback.get('scope') == chain['scope'] and feedback.get('arm') == chain['arm'], 'Feedback scope/source changed')
        require(feedback.get('worker_receipt_sha256') == execution['worker_receipt_sha256']
                and feedback.get('saved_audit_sha256') == execution['saved_audit_sha256']
                and feedback.get('prediction_sha256') == execution['prediction']['sha256']
                and feedback.get('ordered_query_ids_sha256') == self.contract['scopes'][chain['scope']]['ordered_query_ids_sha256'],
                'Feedback did not come from this audited terminal prediction')
        require(feedback.get('own_inner_only') is True and feedback.get('all12_artifacts_audited_before_truth') is True
                and feedback.get('unknown_branches_scored') is False, 'Feedback truth/replay boundary')
        require(feedback.get('local_generator_sha256') == self.contract['local_scorer_source_sha256'],
                'Feedback local generator identity')
        self._metrics(feedback)
        chain['head_scores'][str(step)] = copy.deepcopy(feedback)
        execution['score'] = feedback['joint_score']
        chain['status'] = 'at_scored_terminal'
        self.state['consumed_feedback'][key] = feedback_sha
        self._event('completed_feedback_consumed_once', dict(feedback_sha256=feedback_sha, feedback=feedback,
            execution_cost_available=execution['audited_available_cost_seconds']))
        if all(str(step) in c['head_scores'] for c in self.state['chains'].values()):
            self.state['phase'] = 'await_model_decision'
        return True

    def gate_report(self):
        require(self.state['baseline_metrics'], 'Gate has no actual matched T2 metrics')
        step = 6000
        require(all(str(step) in c['head_scores'] for c in self.state['chains'].values()), 'All twelve primary feedbacks required')
        scores = lambda arm: [self.state['chains'][chain_id(s, arm)]['head_scores'][str(step)] for s in SCOPES]
        m, i, r = scores('marginal_ssl_frozen'), scores('identity_ssl_frozen'), scores('random_frozen')
        t = [self.state['baseline_metrics'][s] for s in SCOPES]
        mean = lambda values: sum(values)/3
        dt = [a['joint_score']-b['joint_score'] for a, b in zip(m, t)]
        di = [a['joint_score']-b['joint_score'] for a, b in zip(m, i)]
        dr = [a['joint_score']-b['joint_score'] for a, b in zip(m, r)]
        dw = [mean([a['wmape_by_target'][j]-b['wmape_by_target'][j] for a, b in zip(m, t)]) for j in range(2)]
        gates = dict(mean_vs_T2_positive=mean(dt)>0, mean_vs_identity_positive=mean(di)>0,
            mean_vs_random_positive=mean(dr)>0, no_fold_joint_loss_vs_T2=all(v>=0 for v in dt),
            neither_mean_target_WMAPE_worse=all(v<=0 for v in dw))
        report = dict(schema='feature_primary_continuation_gate_v1', primary_step=step,
            all12_feedback_present=True, gates=gates, passed=all(gates.values()),
            per_fold_delta_vs_T2=dt, mean_delta_vs_T2=mean(dt), mean_delta_vs_identity=mean(di),
            mean_delta_vs_random=mean(dr), mean_target_WMAPE_change_vs_T2=dw,
            independent_noise_calibrated=False, administrative_budget_not_convergence_proof=True,
            failure_scope='this fixed source/protocol only; not the whole method family')
        return report

    def policy_observation(self):
        target = self.state['common_head_target']
        self.scoring_inputs(target)
        require(all(str(target) in c['head_scores'] for c in self.state['chains'].values()), 'Incomplete actual feedback cannot enter policy')
        observation = dict(schema='feature_completed_policy_observation_v1', study_binding=self.contract['study_binding'],
            simulation_only=self.contract['simulation_only'], current_common_terminal=target,
            primary_gate=self.gate_report(), baseline_metrics=self.state['baseline_metrics'], chains={})
        for name, c in self.state['chains'].items():
            observation['chains'][name] = {k:copy.deepcopy(c[k]) for k in ('scope', 'arm', 'head_steps', 'ssl_steps',
                'head_scores', 'SSL_updates', 'head_updates', 'SSL_backward_calls', 'head_backward_calls',
                'worker_elapsed_seconds', 'audited_available_cost_seconds')}
        observation['observation_sha256'] = digest(observation)
        return observation

    def consume_model_decision(self, decision):
        decision_sha = digest(decision)
        if decision_sha in self.state['consumed_decisions']:
            return False
        require(self.state['phase'] == 'await_model_decision', 'Only all-completed feedback enables a decision')
        observation = self.policy_observation()
        require(decision.get('schema') == 'feature_model_continuation_decision_v1'
                and decision.get('simulation_only') == self.contract['simulation_only']
                and decision.get('study_binding') == self.contract['study_binding']
                and decision.get('observation_sha256') == observation['observation_sha256'], 'Decision did not consume actual complete history')
        require(hash64(decision.get('policy_source_sha256'))
                and decision['policy_source_sha256'] == self.contract.get('policy_source_sha256'), 'Unbound model policy source')
        source, action = self.state['common_head_target'], decision.get('action')
        require(decision.get('from_step') == source and action in ('continue', 'stop'), 'Decision stage/action')
        primary_gate = self.gate_report()
        self.state['primary_gate'] = primary_gate
        next_index = HEAD_TARGETS.index(source) + 1
        next_target = HEAD_TARGETS[next_index] if next_index < len(HEAD_TARGETS) else None
        if action == 'continue':
            require(primary_gate['passed'], 'No continuation if any prospective primary gate fails')
            require(next_target is not None and decision.get('to_step') == next_target, 'Only next common quartet terminal target')
            require(decision.get('all12_matched_chains') is True and decision.get('restore_terminal_not_best') is True,
                    'Selective/rewound continuation rejected')
            self.state['common_head_target'] = next_target
            self.state['phase'] = 'matched_terminal_continuation'
        else:
            require(decision.get('to_step') is None, 'A stop does not admit another target')
            self.state['phase'] = 'completed' if source == HEAD_TARGETS[-1] else 'stopped_fixed_recipe'
        self.state['consumed_decisions'][decision_sha] = True
        self.state['decisions'].append(copy.deepcopy(decision))
        self._event('actual_model_decision_consumed', dict(decision_sha256=decision_sha, decision=decision,
            primary_gate=primary_gate, budget_cap_is_not_learned_stop=source == 20000))
        return True

    def snapshot(self):
        payload = copy.deepcopy(self.state)
        return dict(schema='feature_stage_controller_snapshot_v1', state=payload, state_sha256=digest(payload))

    def restore(self, snapshot):
        require(snapshot.get('schema') == 'feature_stage_controller_snapshot_v1'
                and digest(snapshot.get('state')) == snapshot.get('state_sha256'), 'Saved controller state changed')
        s = snapshot['state']
        require(s['contract_sha256'] == self.contract_sha256 and s['study_binding'] == self.contract['study_binding']
                and s['simulation_only'] == self.contract['simulation_only'], 'Version/source/config changes cannot resume')
        require(set(s['chains']) == set(self.state['chains']), 'Unknown chain injected into restore')
        previous = None
        for event in s['events']:
            saved = event['event_sha256']
            body = {k:v for k,v in event.items() if k != 'event_sha256'}
            require(digest(body) == saved and body['previous_event_sha256'] == previous, 'Event replay integrity')
            previous = saved
        require(len(s['events']) == s['serial'], 'Event serial ledger mismatch')
        self.state = copy.deepcopy(s)
        return self
