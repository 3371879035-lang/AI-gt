"""A freeze-bound live research controller, with test-injected transports.

Model mechanisms remain opaque names selected by the independent model agent.
Only completed valid segment feedback controls continue/stop/structural requests.
No blind restart, peer-process killing, external LLM or paid API operation.
"""
import argparse
import base64
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import psutil

HERE = Path(__file__).resolve().parent
POLICY_HOME = HERE.parents[1] / 'gpu_breakthrough_20261003/policy_evolution_v1'
sys.path.insert(0, str(POLICY_HOME))
from dispatch_adapter import next_actions, load_deployment, validate_live_binding, write_new
from scheduler_hook import completed_segment, apply_admission_receipts
from native_transport import NativeTransport, sha, canonical_hash
from local_scalar_scorer import LocalScalarScorer


def read(path):
    p = Path(path).resolve()
    assert p.is_relative_to(HERE), 'Controller metadata outside its study'
    assert p.suffix == '.json'
    return json.loads(p.read_text(encoding='utf-8-sig'))


def within(path):
    p = Path(path).resolve()
    assert p.is_relative_to(HERE), 'Local output escaped its study'
    return p


class PolicyController:
    def __init__(self, freeze_path, runtime, transport, scorer, simulation=False):
        self.freeze_path = within(freeze_path)
        self.freeze_sha = sha(self.freeze_path)
        self.freeze = read(self.freeze_path)
        self.runtime = within(runtime)
        self.transport, self.scorer = transport, scorer
        self.simulation = simulation
        assert bool(transport.simulation_only) == simulation and bool(scorer.simulation_only) == simulation
        assert self.freeze.get('integration_fixture_only', False) == simulation
        self.started = time.monotonic()
        self.elapsed_offset = 0.0
        self.serial = 0
        self.children = {}
        self.private = {}
        self.current_path = None

    def elapsed(self):
        return self.elapsed_offset + time.monotonic() - self.started

    def name(self, folder, label):
        self.serial += 1
        return self.runtime / folder / (str(self.serial).zfill(6) + '__' + label + '.json')

    def event(self, label, data):
        p = self.name('events', label)
        write_new(p, {'schema': 'model_dream_controller_event_v1', 'source_freeze_sha256': self.freeze_sha,
            'event': label, 'elapsed_seconds': self.elapsed(), 'simulation_only': self.simulation, **data})
        return p

    def _pointer(self, state_path):
        self.current_path = within(state_path)
        pointer = self.runtime / 'CURRENT_STATE.json'
        tmp = self.runtime / 'CURRENT_STATE.pending.json'
        payload = {'source_freeze_sha256': self.freeze_sha, 'state_path': str(state_path),
                   'state_sha256': sha(state_path), 'serial': self.serial}
        assert not tmp.exists(), 'Interrupted pointer commit preserved; review recovery explicitly'
        write_new(tmp, payload)
        os.replace(tmp, pointer)

    def _authority(self, identity_receipt_path):
        identity_receipt_path = within(identity_receipt_path)
        authority = {'schema': 'model_dream_current_controller_authority_v1',
            'source_freeze_sha256': self.freeze_sha, 'identity_receipt_path': str(identity_receipt_path),
            'identity_receipt_sha256': sha(identity_receipt_path),
            'process_identity': read(identity_receipt_path)['process_identity']}
        pending = self.runtime / 'CONTROLLER_CURRENT_AUTHORITY.pending.json'
        assert not pending.exists(), 'Interrupted authority commit needs explicit root reconciliation'
        write_new(pending, authority)
        os.replace(pending, self.runtime / 'CONTROLLER_CURRENT_AUTHORITY.json')

    def state(self):
        assert self.current_path is not None
        return read(self.current_path)

    def _save_private(self):
        p = self.name('private_state', 'bindings')
        write_new(p, {'schema': 'model_dream_private_controller_bindings_v1',
            'source_freeze_sha256': self.freeze_sha, 'managed_children': self.children,
            'chain_bindings': self.private, 'state_path': str(self.current_path),
            'state_sha256': sha(self.current_path), 'serial': self.serial,
            'elapsed_seconds': self.elapsed(), 'simulation_only': self.simulation})
        return p

    def _verify_live_freeze(self):
        d, ds = load_deployment()
        assert sha(self.freeze_path) == self.freeze_sha
        assert self.freeze['schema'] == 'future_freeze_v1'
        assert self.freeze['study_schema'] == 'model_dream_source_freeze_v1'
        assert self.freeze['status'] == 'valid' and self.freeze['research_authorized'] is True
        assert self.freeze['max_workers'] <= 8 and self.freeze['threads_per_worker'] == 2
        assert self.freeze['policy_decision_sha256'] == ds
        assert set(self.freeze['controller_source_hashes']) == {'policy_controller.py', 'native_transport.py',
            'local_scalar_scorer.py', 'check_policy_controller.py'}
        assert set(self.freeze['worker_source_hashes']) == {'source/__init__.py', 'source/packet_contract.py',
            'source/model.py', 'source/engine.py', 'research_worker.py', 'cuda_contract_gate.py'}
        for name, expected in self.freeze['controller_source_hashes'].items():
            assert sha(HERE / name) == expected
        for name, expected in self.freeze['worker_source_hashes'].items():
            assert sha(HERE / name) == expected
        for name in ['root_review', 'engineering_cuda', 'deployment']:
            ref = self.freeze['gates'][name]
            path = within(ref.get('local_path', ref['path']))
            assert sha(path) == ref['sha256']
            gate = read(path)
            assert gate['passed'] is True
            if name != 'deployment':
                assert gate['worker_source_hashes'] == self.freeze['worker_source_hashes']
        root_ref = self.freeze['gates']['root_review']
        assert read(root_ref.get('local_path', root_ref['path']))['live_research_launch_authorized'] is True
        choice = self.freeze['worker_choice']
        assert choice['engineering_evidence_sha256'] == self.freeze['gates']['engineering_cuda']['sha256']
        assert choice['measured_useful_throughput_choice'] is True
        assert choice['chosen_workers'] == self.freeze['max_workers']

    def initialize(self):
        self.runtime.mkdir(parents=True, exist_ok=True)
        if not self.simulation:
            self._verify_live_freeze()
        me = psutil.Process()
        identity = {'pid': me.pid, 'created': me.create_time(), 'exe': me.exe(), 'cmdline': me.cmdline()}
        claim = self.runtime / 'CONTROLLER_IDENTITY.json'
        assert not claim.exists(), 'Recorded controller exists; no blind restart; use explicit reviewed recovery'
        write_new(claim, {'schema': 'model_dream_controller_identity_v1', 'process_identity': identity,
            'source_freeze_sha256': self.freeze_sha, 'simulation_only': self.simulation})
        self._authority(claim)
        chains = []
        for name, initial in sorted(self.freeze['initial_jobs'].items()):
            assert sha(initial['job_path']) == initial['job_sha256']
            job = read(initial['job_path'])
            assert job['chain'] == name and job['target_steps'] == 6000 and job['resume'] is None
            assert job['schema'] == 'model_dream_worker_job_v1' and job['device'] == 'cuda:0' and job['threads'] == 2
            chains.append({'name': name, 'scope': job['scope'], 'arm': job['method'],
                'protocol': copy.deepcopy(self.freeze['protocol']), 'completed_updates': 0,
                'completed_segments': 0, 'seconds_per_update': 1.0, 'status': 'queued', 'points': []})
            self.private[name] = {'seed': job['seed'], 'anchor_binding': None, 'terminal_result': None}
        scopes = {s['scope'] for s in chains}
        assert scopes == {'repeat_f0_inner', 'repeat_f1_inner', 'repeat_f2_inner'}
        initial_state = {'schema': 'completed_aggregate_scheduler_state_v1',
            'source_freeze_path': str(self.freeze_path), 'source_freeze_sha256': self.freeze_sha,
            'invalid_executions_as_negative_reward': False, 'reserved_updates': 0,
            'active_workers': 0, 'elapsed_seconds': self.elapsed(), 'chains': chains,
            'completed_feedback_receipts': [], 'simulation_only': self.simulation}
        path = self.name('states', 'initialized')
        write_new(path, initial_state)
        self._pointer(path)
        self._save_private()
        return path

    def recover(self, authorization_path, binding_path):
        """Explicit root-reviewed recovery; never recreate/retry a worker job."""
        if not self.simulation:
            self._verify_live_freeze()
        auth, binding = read(authorization_path), read(binding_path)
        assert auth['schema'] == 'model_dream_explicit_recovery_authorization_v1'
        assert auth['source_freeze_sha256'] == binding['source_freeze_sha256'] == self.freeze_sha
        assert auth['approved_by_root'] is True and auth['binding_sha256'] == sha(binding_path)
        old = read(self.runtime / 'CONTROLLER_IDENTITY.json')['process_identity']
        try:
            process = psutil.Process(old['pid'])
            alive = process.create_time() == old['created'] and process.exe() == old['exe'] and process.cmdline() == old['cmdline']
        except psutil.NoSuchProcess: alive = False
        except psutil.Error as error: raise RuntimeError('Prior controller identity status unknown; recovery denied') from error
        assert not alive, 'Prior controller identity is still alive'
        for prior_claim in (self.runtime / 'recovery_claims').glob('*.json'):
            ident = read(prior_claim)['process_identity']
            try:
                q = psutil.Process(ident['pid'])
                active = q.create_time() == ident['created'] and q.exe() == ident['exe'] and q.cmdline() == ident['cmdline']
            except psutil.NoSuchProcess: active = False
            except psutil.Error as error: raise RuntimeError('Prior recovery identity status unknown; recovery denied') from error
            assert not active, 'A reviewed recovery controller is already alive'
        recovery_claim = self.runtime / 'recovery_claims' / (sha(authorization_path) + '.json')
        assert not recovery_claim.exists(), 'Recovery authorization already consumed'
        pending = [p for p in (self.runtime / 'dispatch_intents').glob('*.json')
                   if not p.stem.endswith('.committed') and not p.with_name(p.stem + '.committed.json').exists()]
        assert not pending, 'Incomplete dispatch intent requires individual root reconciliation before recovery'
        for p in (self.runtime / 'dispatch_intents').glob('*.committed.json'):
            commit = read(p)
            original = p.with_name(p.name.replace('.committed.json', '.json'))
            assert sha(original) == commit['intent_sha256']
            assert sha(commit['state_path']) == commit['state_sha256']
        assert sha(binding['state_path']) == binding['state_sha256']
        self.serial = binding['serial'] + 100
        self.elapsed_offset = binding['elapsed_seconds']
        self.started = time.monotonic()
        self.current_path = within(binding['state_path'])
        self.children = binding['managed_children']
        self.private = binding['chain_bindings']
        state = self.state()
        d, ds = load_deployment()
        validate_live_binding(self.freeze_path, self.freeze, state, d, ds)
        assert set(self.children) == {c['name'] for c in state['chains'] if c['status'] == 'running'}
        for chain, private in self.private.items():
            if private['anchor_binding'] is not None:
                scope = next(c['scope'] for c in state['chains'] if c['name'] == chain)
                self.scorer.validate_anchor(private['anchor_binding'], chain, scope)
        me = psutil.Process()
        write_new(recovery_claim, {'authorization_sha256': sha(authorization_path),
            'binding_sha256': sha(binding_path), 'source_freeze_sha256': self.freeze_sha,
            'process_identity': {'pid': me.pid, 'created': me.create_time(), 'exe': me.exe(), 'cmdline': me.cmdline()}})
        self._authority(recovery_claim)
        self.event('explicit_recovery_no_relaunch', {'authorization_sha256': sha(authorization_path),
                    'binding_sha256': sha(binding_path), 'managed_child_count': len(self.children)})

    def _job(self, proposal):
        name, target = proposal['chain'], proposal['action']['target']
        if proposal['completed_updates_at_decision'] == 0:
            spec = self.freeze['initial_jobs'][name]
            job_path = within(spec['job_path'])
            assert sha(job_path) == spec['job_sha256']
            argv = copy.deepcopy(spec['argv'])
            assert canonical_hash(argv) == spec['argv_sha256']
            argv = [self.freeze_sha if p == '{freeze_sha256}' else p for p in argv]
            return job_path, read(job_path), argv
        template = self.freeze['continuation_templates'][name][str(target)]
        assert canonical_hash(template['job']) == template['template_sha256']
        job = copy.deepcopy(template['job'])
        previous = self.private[name]['terminal_result']
        assert previous is not None and previous['result']['completed_steps'] == proposal['completed_updates_at_decision']
        result = previous['result']
        terminal = result['checkpoint_records'][-1]
        assert terminal['step'] == result['completed_steps']
        job['resume'] = {'checkpoint': terminal['checkpoint'], 'sha256': terminal['checkpoint_sha256'],
            'complete_state_sha256': terminal['complete_state_sha256'], 'completed_steps': terminal['step'],
            'source_result': {'path': previous['remote_result_path'], 'sha256': previous['result_sha256']}}
        assert job['chain'] == name and job['target_steps'] == target
        path = self.name('jobs', name + '__to' + str(target).zfill(5))
        write_new(path, job)
        argv_template = template['argv_template']
        assert canonical_hash(argv_template) == template['argv_template_sha256']
        replacements = {'{job}': template['remote_job_path'], '{freeze}': self.freeze['transport']['remote_freeze'],
                        '{freeze_sha256}': self.freeze_sha}
        argv = [replacements.get(item, item) for item in argv_template]
        return path, job, argv

    def consume(self, actions_path):
        actions = read(actions_path)
        self._prelaunch(actions, actions_path)
        launches = {}
        intent_path = self.name('dispatch_intents', 'claim')
        write_new(intent_path, {'schema': 'model_dream_dispatch_intent_v1', 'actions_path': str(actions_path),
            'actions_sha256': sha(actions_path), 'state_path': str(self.current_path),
            'source_freeze_sha256': self.freeze_sha, 'simulation_only': self.simulation})
        for proposal in actions['continue_segments']:
            path, job, argv = self._job(proposal)
            receipt = self.transport.launch(path, job, argv, canonical_hash(argv))
            assert receipt['actually_launched'] is True and receipt['source_freeze_sha256'] == self.freeze_sha
            receipt.update(target=proposal['action']['target'])
            launch_path = self.event('native_worker_launched', {'launch_receipt': receipt,
                'job_path': str(path), 'job_sha256': sha(path), 'argv_sha256': canonical_hash(argv),
                'chain': proposal['chain']})
            launches[proposal['chain']] = receipt
            self.children[proposal['chain']] = {'id': proposal['chain'] + '__to' + str(job['target_steps']).zfill(5),
                'chain': proposal['chain'], 'job': job, 'job_path': str(path), 'launch_receipt_path': str(launch_path), **receipt}
        self._commit_consumption(actions, actions_path, launches, intent_path)

    def _prelaunch(self, actions, actions_path):
        """Reject malformed/stale/resource-invalid actions before any native launch."""
        state = self.state()
        d, ds = load_deployment()
        validate_live_binding(self.freeze_path, self.freeze, state, d, ds)
        assert actions['schema'] == 'policy_scheduler_actions_v1'
        assert actions['scheduler_input_sha256'] == sha(self.current_path)
        assert Path(actions['source_freeze_path']).resolve() == self.freeze_path
        assert actions['source_freeze_sha256'] == self.freeze_sha == state['source_freeze_sha256']
        assert actions['policy_decision_sha256'] == self.freeze['policy_decision_sha256'] == ds
        assert actions['policy_code_sha256'] == self.freeze['policy_code_sha256'] == d['selected_code_sha256']
        assert actions['selected_policy'] == self.freeze['policy_name'] == d['selected_policy']
        assert sha(actions_path) not in state.get('consumed_action_sha256s', [])
        claim = self.freeze_path.parent / 'policy_action_consumption' / (actions['scheduler_input_sha256'] + '.json')
        assert not claim.exists(), 'Scheduler input already consumed'
        chains = {c['name']: c for c in state['chains']}
        names = [p['chain'] for p in actions['continue_segments']]
        stopped = [p['chain'] for p in actions['stop_retaining_checkpoint']]
        assert len(names) == len(set(names)) and len(stopped) == len(set(stopped))
        assert not set(names).intersection(stopped)
        updates = 0
        for proposal in actions['continue_segments']:
            chain = chains[proposal['chain']]
            assert chain['status'] == 'queued' and chain['name'] not in self.children
            assert chain['completed_updates'] == proposal['completed_updates_at_decision']
            target = proposal['action']['target']
            assert type(target) is int and target in self.freeze['protocol']['segment_targets']
            delta = target - chain['completed_updates']
            assert type(proposal['new_updates_reserved_if_admitted']) is int
            assert proposal['new_updates_reserved_if_admitted'] == delta > 0
            updates += delta
        for proposal in actions['stop_retaining_checkpoint']:
            chain = chains[proposal['chain']]
            assert chain['status'] == 'queued' and chain['completed_updates'] == proposal['completed_updates_at_decision']
        assert state['active_workers'] == len(self.children) == sum(c['status'] == 'running' for c in chains.values())
        assert 0 <= state['active_workers'] + len(names) <= self.freeze['max_workers']
        assert 0 <= state['reserved_updates'] + updates <= self.freeze['total_update_budget']

    def _commit_consumption(self, actions, actions_path, launches, intent_path):
        stops = {}
        for stop in actions['stop_retaining_checkpoint']:
            retained = stop['action']['retained']
            assert retained is None or retained['checkpoint_sha256']
            stops[stop['chain']] = {'retained': retained}
            self.event('stop_retaining_checkpoint', {'chain': stop['chain'], 'retained': retained,
                'no_running_process_killed': True})
        branch = None
        if actions['structural_branch_request']:
            request = {'schema': 'model_dream_source_edit_request_v1', 'source_edit_requested': True,
                'source_freeze_sha256': self.freeze_sha, 'policy_decision_sha256': self.freeze['policy_decision_sha256'],
                'unobserved_score': None, 'actual_completed_history_state': str(self.current_path),
                'history_state_sha256': sha(self.current_path), 'request': actions['structural_branch_request'],
                'independent_model_agent_owns_next_mechanism': True, 'root_source_review_required_before_new_freeze': True,
                'no_model_or_official_gain_claimed': True, 'simulation_only': self.simulation}
            p = self.event('structural_source_edit_requested', request)
            branch = {'source_edit_requested': True, 'unobserved_score': None, 'request_path': str(p), 'request_sha256': sha(p)}
        next_state = self.name('states', 'admissions_consumed')
        apply_admission_receipts(actions_path, self.current_path, launches, stops, branch, next_state)
        self._pointer(next_state)
        committed = intent_path.with_name(intent_path.stem + '.committed.json')
        write_new(committed, {'intent_sha256': sha(intent_path), 'state_path': str(next_state), 'state_sha256': sha(next_state)})
        self._save_private()

    def _exclude_invalid(self, chain, reason, evidence):
        state = self.state()
        entry = next(c for c in state['chains'] if c['name'] == chain)
        assert entry['status'] == 'running'
        entry['status'] = 'invalid_execution_preserved'
        state['active_workers'] -= 1
        state['elapsed_seconds'] = self.elapsed()
        self.children.pop(chain)
        self.event('invalid_execution_no_model_reward', {'chain': chain, 'reason': reason,
            'evidence': evidence, 'score': None, 'automatic_retry': False, 'processes_killed': False})
        path = self.name('states', 'invalid_execution_preserved')
        write_new(path, state)
        self._pointer(path)
        self._save_private()
        actions = self.name('actions', 'after_invalid')
        next_actions(self.freeze_path, self.current_path, actions)
        self.consume(actions)

    def tick(self):
        active = list(self.children.values())
        statuses = self.transport.statuses(active) if active else {}
        for child in active:
            name, status = child['chain'], statuses[child['id']]
            if status.get('failed'):
                if status.get('alive') is not False:
                    continue
                self._exclude_invalid(name, 'worker_failed', {'failure': status['failed'], 'failure_sha256': status.get('failed_sha256')})
            elif status.get('result'):
                if status.get('alive') is not False:
                    continue  # A terminal file does not free a still-live worker slot.
                output = self.runtime / 'artifacts' / child['id']
                output.mkdir(parents=True, exist_ok=True)
                raw = base64.b64decode(status['result_bytes_base64'])
                assert hashlib.sha256(raw).hexdigest() == status['result_sha256']
                result_path = output / 'RESULT.json'
                assert not result_path.exists(), 'Completed receipt already consumed; no repeated feedback'
                result_path.write_bytes(raw)
                entry = next(c for c in self.state()['chains'] if c['name'] == name)
                try:
                    scoring_job = copy.deepcopy(child['job'])
                    scoring_job['_controller_source_result_path'] = status['result_path']
                    scored = self.scorer.score(result_path, scoring_job, output, entry['completed_updates'],
                        self.elapsed(), self.transport, self.private[name]['anchor_binding'])
                except Exception as error:
                    self._exclude_invalid(name, 'saved_state_data_hash_or_metric_contract_failed',
                        {'worker_result_sha256': status['result_sha256'], 'error_type': type(error).__name__, 'message': str(error)})
                    continue
                self.private[name]['anchor_binding'] = scored['anchor_binding']
                self.private[name]['terminal_result'] = {'result': scored['result'],
                    'remote_result_path': status['result_path'], 'result_sha256': status['result_sha256']}
                self.children.pop(name)
                receipt_path = self.name('aggregate_receipts', child['id'])
                state_path, actions_path = self.name('states', 'completed_feedback'), self.name('actions', 'completed_feedback')
                completed_segment(self.freeze_path, self.current_path, scored['aggregate'], receipt_path, state_path, actions_path)
                self._pointer(state_path)
                self.event('completed_segment_valid_own_inner_feedback', {'chain': name,
                    'worker_result_sha256': status['result_sha256'], 'aggregate_receipt_sha256': sha(receipt_path),
                    'aggregate_receipt_path': str(receipt_path), 'saved_state_audit_path': scored['saved_state_audit_path'],
                    'saved_state_audit_sha256': scored['saved_state_audit_sha256'], 'query_truth_uploaded': False})
                self._save_private()
                self.consume(actions_path)
            elif status.get('alive') is False:
                self._exclude_invalid(name, 'recorded_identity_ended_without_result_or_failed', {'recorded_identity': child['process_identity']})
        return len(self.children)

    def run(self, max_ticks=None):
        if self.current_path is None:
            self.initialize()
            actions = self.name('actions', 'initial')
            next_actions(self.freeze_path, self.current_path, actions)
            self.consume(actions)
        ticks = 0
        while self.children:
            self.tick()
            ticks += 1
            if max_ticks is not None and ticks >= max_ticks:
                assert self.simulation
                break
            if self.children and not self.simulation:
                time.sleep(8)
        if not self.children:
            state = self.state()
            self.event('controller_batch_closed', {'active_workers': state['active_workers'],
                'reserved_updates': state['reserved_updates'], 'statuses': {c['name']: c['status'] for c in state['chains']},
                'valid_completed_feedback_receipts': len(state['completed_feedback_receipts']),
                'new_model_score_gain_claimed': False, 'scientific_root_review_pending': True})
        return self.state()


def main():
    assert str(Path(sys.executable).resolve()).lower() == r'd:\python\python.exe'
    assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', required=True)
    p.add_argument('--metric-bindings', required=True)
    p.add_argument('--runtime', required=True)
    p.add_argument('--live', action='store_true', required=True)
    p.add_argument('--recover-authorization')
    p.add_argument('--recover-binding')
    args = p.parse_args()
    freeze = read(args.freeze)
    controller = PolicyController(args.freeze, args.runtime,
        NativeTransport(freeze, sha(args.freeze)), LocalScalarScorer(freeze, sha(args.freeze), args.metric_bindings))
    try:
        if args.recover_authorization:
            controller._verify_live_freeze()
            controller.recover(args.recover_authorization, args.recover_binding)
        controller.run()
    except Exception as error:
        p = controller.runtime / 'CONTROLLER_FAILED_PRESERVED.json'
        if not p.exists():
            write_new(p, {'schema': 'model_dream_controller_failure_v1', 'source_freeze_sha256': controller.freeze_sha,
                'error_type': type(error).__name__, 'message': str(error), 'managed_children_preserved': controller.children,
                'automatic_retry': False, 'other_processes_killed': False, 'model_negative_reward': False})
        raise


if __name__ == '__main__':
    main()
