"""Native runtime for the reviewed pure controller; local metric truth stays local.

An actual root admission pins these adapter bytes before live construction.
This runtime never retries unknown launches, rewinds an optimizer, rewrites
remote receipts, changes another phase, or requests an official score.
"""
from __future__ import annotations
import argparse
import copy
import json
import os
import sys
import time
import threading
from pathlib import Path, PurePosixPath
import psutil
import stage_controller as core
from control_schema import require, digest, file_sha, validate_study, validate_worker_receipt
from local_scorer import LocalTruthProvider, score_completed_batch
from native_transport import NativeTransport

HERE = Path(__file__).resolve().parent
PLAN_LOCK = threading.RLock()


def verified_json(ref):
    require(set(ref) == {'path', 'sha256'} and file_sha(ref['path']) == ref['sha256'],
            'Runtime metadata source bytes changed')
    return json.loads(Path(ref['path']).read_text(encoding='utf-8-sig'))


def write_once(path, payload):
    path = Path(path)
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == raw, 'Existing runtime evidence preserved; mismatch')
    else:
        with path.open('xb') as f: f.write(raw)
    return dict(path=str(path.resolve()), sha256=file_sha(path))


class MirroredStageController(core.StageController):
    """Keep remote references in state, provide read-only local scoring views."""
    def __init__(self, contract, artifact_root, transport, clock=time.time):
        self.transport = transport
        super().__init__(contract, artifact_root, clock)

    def _artifact(self, ref):
        p = (self.transport.local_path(ref['path']) if str(ref['path']).startswith('/')
             else Path(ref['path']).resolve())
        require(p.is_relative_to(self.artifact_root) and p.is_file()
                and file_sha(p) == ref['sha256'], 'Mapped artifact missing or changed')
        return p

    def plan_next_intents(self):
        # The core performs one path composition. POSIX paths are required for
        # a Linux worker even when the desktop scheduler runs on Windows.
        # Scope only that synchronous composition; core source bytes stay exact.
        with PLAN_LOCK:
            old_path = core.Path
            try:
                core.Path = PurePosixPath
                return super().plan_next_intents()
            finally:
                core.Path = old_path

    def scoring_inputs(self, step):
        inputs = super().scoring_inputs(step)
        for item in inputs:
            e = item['execution']
            for name in ('terminal_checkpoint', 'prediction'):
                if e.get(name) and str(e[name]['path']).startswith('/'):
                    e[name]['path'] = str(self.transport.local_path(e[name]['path']))
        return inputs


class NativeRuntime:
    def __init__(self, config, config_sha256, *, fixture_transport=None, snapshot=None):
        self.config = copy.deepcopy(config)
        self.config_sha256 = config_sha256
        require(config.get('schema') == 'feature_native_runtime_config_v1', 'Native config schema')
        self.contract = validate_study(verified_json(config['contract']))
        require(file_sha(HERE/'stage_controller.py') == config['source_hashes']['stage_controller.py']
                and file_sha(HERE/'control_schema.py') == config['source_hashes']['control_schema.py']
                and file_sha(HERE/'local_scorer.py') == config['source_hashes']['local_scorer.py'],
                'Reviewed controller source changed')
        native_sources = {name:file_sha(HERE/name) for name in ('native_transport.py','runtime_adapter.py')}
        require(native_sources == config['native_source_hashes'], 'Native adapter source changed')
        self.simulation_only = self.contract['simulation_only']
        if not self.simulation_only:
            admission = verified_json(self.contract['root_live_admission'])
            require(admission.get('native_source_hashes') == native_sources,
                    'Root live admission must bind these actual native adapter bytes')
        self.run_dir = Path(config['run_directory']).resolve()
        self.workspace = Path(config['allowed_workspace']).resolve()
        require(self.run_dir.is_relative_to(HERE) and self.run_dir.name.startswith('runtime_'),
                'Only this controller-owned unique runtime directory')
        self.transport = fixture_transport or NativeTransport(config['transport'], self.contract,
                                                               self.run_dir/'mirror')
        require(self.transport.simulation_only == self.simulation_only, 'Runtime/transport fixture boundary')
        self.controller = MirroredStageController(self.contract, self.run_dir/'mirror', self.transport)
        self.state = dict(schema='feature_native_runtime_state_v1', config_sha256=config_sha256,
            native_source_hashes=native_sources, simulation_only=self.simulation_only,
            serial=0, managed={}, history=[], attempted_launches={}, awaiting_audit={},
            attention=None, closed=False, controller=self.controller.snapshot())
        if snapshot is None:
            require(not self.run_dir.exists(), 'Existing runtime must be explicitly restored, never relaunched')
            self.run_dir.mkdir(parents=True)
        else:
            require(snapshot.get('schema') == 'feature_native_runtime_snapshot_v1'
                    and digest(snapshot['state']) == snapshot['state_sha256'], 'Runtime snapshot bytes changed')
            require(snapshot['state']['config_sha256'] == config_sha256
                    and snapshot['state']['native_source_hashes'] == native_sources
                    and snapshot['state']['simulation_only'] == self.simulation_only,
                    'Config/source/version changes cannot resume native runtime')
            self.state = copy.deepcopy(snapshot['state'])
            prior = self.state.get('controller_driver')
            if prior:
                try:
                    owner=psutil.Process(prior['pid'])
                    if owner.create_time()==prior['create_time']:
                        require(not owner.is_running(), 'Previous own runtime driver is still active')
                except psutil.NoSuchProcess:pass
            self.controller.restore(self.state['controller'])
        self.persist('runtime_constructed' if snapshot is None else 'runtime_restored_no_relaunch')

    def persist(self, event, detail=None):
        self.state['serial'] += 1
        self.state['history'].append(dict(serial=self.state['serial'], event=event,
                                         detail=detail, observed_at=time.time()))
        self.state['controller'] = self.controller.snapshot()
        payload = dict(schema='feature_native_runtime_snapshot_v1', state=copy.deepcopy(self.state),
                       state_sha256=digest(self.state))
        ref = write_once(self.run_dir/'snapshots'/('%08d.json'%self.state['serial']),payload)
        pointer = self.run_dir/'LATEST.json'
        pending = pointer.with_name('LATEST.pending.json')
        pending.write_text(json.dumps(ref,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        os.replace(pending,pointer)
        return ref

    def attention(self, token, reason):
        if token in self.controller.state['inflight']:
            self.controller.record_invalid_execution(token,reason)
        self.state['attention'] = dict(intent_sha256=token,reason=reason,automatic_retry=False,
                                       treated_as_negative_model_reward=False)
        self.persist('needs_explicit_attention',self.state['attention'])

    def _launch(self, kind, token, intent, result_ref=None):
        key = kind+':'+token
        require(key not in self.state['attempted_launches'], 'No repeat native launch attempt')
        self.state['attempted_launches'][key] = dict(kind=kind,intent_sha256=token,
                                                    started_at=time.time(),outcome='unknown')
        self.persist('native_launch_attempt_recorded',dict(key=key))
        try:
            launch = (self.transport.launch_worker(intent) if kind=='worker'
                      else self.transport.launch_audit(intent,result_ref))
            require(launch['actually_launched'] is True and launch['intent_sha256']==token,
                    'Native launch identity receipt')
            if kind=='worker':self.controller.bind_child_identity(token,launch['process_identity'])
            self.state['managed'][key] = launch
            self.state['attempted_launches'][key]['outcome']='own_identity_bound'
            self.persist('own_native_child_bound',dict(key=key,launch=launch))
        except Exception as error:
            self.attention(token,'Native '+kind+' launch unknown/invalid: '+type(error).__name__+': '+str(error))

    def _resources_admit(self):
        resources=self.transport.aggregate_resources()
        self.state['last_aggregate_resources']=resources
        minimum=self.config.get('minimum_free_RAM_bytes',1024**3)
        return resources.get('free_RAM_bytes',0)>=minimum

    def _process_finished(self, key, row):
        launch=self.state['managed'][key];kind,token=key.split(':',1)
        if row.get('failed'):
            local,failed=self.transport.raw_json(row['failed'])
            self.attention(token,kind+' implementation/audit failure retained: '+str(local))
            return
        target = 'result' if kind=='worker' else 'audit'
        if row.get(target):
            local,receipt=self.transport.raw_json(row[target])
            # A receipt can be saved just before child exit. Preserve ownership
            # tracking until the exact own process has actually ended.
            if row.get('alive') is not False:return
            require(row.get('identity_status') in ('confirmed_absent','own_identity_exact'),
                    'Unexpected PID reuse/mismatch; saved receipt alone cannot recover ownership')
            if kind=='worker':
                validate_worker_receipt(self.controller.state['inflight'][token]['intent'],receipt)
                self.state['awaiting_audit'][token] = dict(intent=copy.deepcopy(
                    self.controller.state['inflight'][token]['intent']),worker_receipt_ref=row['result'])
                # Start the complete remote saved-point audit before the local
                # link transfers the terminal state required for local admission.
                del self.state['managed'][key]
                self.persist('normal_worker_complete_remote_audit_ready',dict(intent_sha256=token))
                self._launch('audit',token,self.state['awaiting_audit'][token]['intent'],row['result'])
                if self.state['attention']:return
                self.transport.fetch_admission_artifacts(receipt)
                self.controller.accept_worker_result(local)
            else:
                self.controller.accept_saved_audit(local)
                self.state['awaiting_audit'].pop(token,None)
            self.state['history'].append(dict(event='native_child_normal_complete',kind=kind,
                                             intent_sha256=token,receipt=row[target],restart=False))
            self.state['managed'].pop(key,None)
            self.persist('completed_native_'+kind+'_consumed',dict(intent_sha256=token))
            return
        if row.get('alive') is False:
            self.attention(token,kind+' child ended without valid completion/failure marker; cause unknown')
        elif row.get('alive') is None:
            self.attention(token,kind+' own process identity unavailable; no automatic restart')

    def _score_if_complete(self):
        target=self.controller.state['common_head_target']
        if self.controller.state['inflight'] or not all(c['head_steps']==target
                for c in self.controller.state['chains'].values()):return
        if all(str(target) in c['head_scores'] for c in self.controller.state['chains'].values()):return
        # This interface constructs/reads private bindings only after candidate
        # completion; the scorer checks all artifacts and references before y.
        references=verified_json(self.config['reference_records'])
        provider=LocalTruthProvider(self.config['private_metric_bindings'],self.workspace,
                                    self.simulation_only)
        batch=score_completed_batch(self.controller,references,provider)
        write_once(self.run_dir/'feedback'/('head_%d.json'%target),batch)
        self.controller.accept_baseline_metrics(batch['baselines'])
        for feedback in batch['feedback']:self.controller.consume_feedback(feedback)
        observation=self.controller.policy_observation()
        write_once(self.run_dir/'observations'/('head_%d.json'%target),observation)
        self.persist('complete_actual_feedback_and_model_observation',dict(head_step=target,
            observation_sha256=observation['observation_sha256'],unknown_score_fabricated=False))

    def _admit_pending_worker_receipts(self):
        # An explicitly restored scheduler may have started a fresh audit and
        # exited before its local terminal download. Recover evidence only;
        # this neither starts another audit nor repeats an optimizer update.
        for token,item in self.state['awaiting_audit'].items():
            slot=self.controller.state['inflight'].get(token)
            if slot is not None and slot['result'] is None:
                local,receipt=self.transport.raw_json(item['worker_receipt_ref'])
                validate_worker_receipt(slot['intent'],receipt)
                self.transport.fetch_admission_artifacts(receipt)
                self.controller.accept_worker_result(local)
                self.persist('restored_pending_worker_evidence_admitted_no_training',dict(intent_sha256=token))

    def consume_decision_file(self, ref):
        decision=verified_json(ref)
        accepted=self.controller.consume_model_decision(decision)
        if accepted:self.persist('source_bound_model_decision_consumed',dict(reference=ref))
        return accepted

    def tick(self, *, allow_launch=True):
        require(not self.state['attention'], 'Runtime requires explicit attention; no automatic retry')
        if self.state['closed']:return self.summary()
        self._admit_pending_worker_receipts()
        statuses=self.transport.statuses(self.state['managed'])
        for key,row in statuses.items():
            try:self._process_finished(key,row)
            except Exception as error:
                self.attention(key.split(':',1)[1],'Invalid saved native evidence: '+type(error).__name__+': '+str(error))
            if self.state['attention']:return self.summary()
        self._score_if_complete()
        phase=self.controller.state['phase']
        if phase in ('stopped_fixed_recipe','completed'):
            self.state['closed']=True;self.persist('fixed_phase_closed_normal_no_restart')
            return self.summary()
        if phase=='await_model_decision':return self.summary()
        if not allow_launch:return self.summary()
        if not self._resources_admit():
            self.persist('resource_gate_queued_not_training');return self.summary()
        # Audits are fresh children; only one attempt per completed intent.
        for token,item in list(self.state['awaiting_audit'].items()):
            if 'audit:'+token not in self.state['attempted_launches']:
                self._launch('audit',token,item['intent'],item['worker_receipt_ref'])
                if self.state['attention']:return self.summary()
        # Restored issued intents with no attempted launch are safe to launch;
        # attempted/unknown intents are deliberately never automatically retried.
        for intent in self.controller.plan_next_intents():
            self.persist('pure_controller_new_launch_intent',dict(intent_sha256=digest(intent)))
        for token,slot in list(self.controller.state['inflight'].items()):
            if 'worker:'+token not in self.state['attempted_launches']:
                self._launch('worker',token,slot['intent'])
                if self.state['attention']:break
        return self.summary()

    def summary(self):
        c=self.controller.state
        return dict(schema='feature_native_runtime_summary_v1',simulation_only=self.simulation_only,
            phase=c['phase'],common_head_target=c['common_head_target'],
            active_own_children=len(self.state['managed']),outstanding_intents=len(c['inflight']),
            completed_SSL=sum(x['ssl_steps']==6000 for x in c['chains'].values()),
            completed_current_heads=sum(x['head_steps']==c['common_head_target'] for x in c['chains'].values()),
            audited_SSL_updates=sum(x['SSL_updates'] for x in c['chains'].values()),
            audited_head_updates=sum(x['head_updates'] for x in c['chains'].values()),
            attention=self.state['attention'],closed=self.state['closed'],
            official_score_reward=False,other_processes_touched=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True);p.add_argument('--config-sha',required=True)
    p.add_argument('--resume-snapshot');p.add_argument('--resume-snapshot-sha')
    p.add_argument('--once',action='store_true');p.add_argument('--read-only',action='store_true')
    p.add_argument('--decision');p.add_argument('--decision-sha')
    args=p.parse_args()
    config=verified_json(dict(path=args.config,sha256=args.config_sha))
    snapshot=None
    if args.resume_snapshot:
        snapshot=verified_json(dict(path=args.resume_snapshot,sha256=args.resume_snapshot_sha))
    if args.read_only:
        require(snapshot is not None,'Read-only check requires explicit saved snapshot')
        transport=NativeTransport(config['transport'],verified_json(config['contract']),
                                  Path(config['run_directory'])/'mirror')
        require(snapshot['state']['config_sha256']==args.config_sha,'Read-only config identity')
        print(json.dumps(dict(statuses=transport.statuses(snapshot['state']['managed']),
                              resources=transport.aggregate_resources()),ensure_ascii=False));return
    require(not config.get('simulation_only',False),'Synthetic native runtime runs only in the labelled fixture')
    runtime=NativeRuntime(config,args.config_sha,snapshot=snapshot)
    own=psutil.Process(os.getpid())
    identity=dict(pid=own.pid,create_time=own.create_time(),exe=own.exe(),cmdline=own.cmdline())
    runtime.state['controller_driver']=identity
    runtime.persist('own_controller_driver_identity_bound',identity)
    write_once(runtime.run_dir/('DRIVER_%d.json'%own.pid),dict(schema='feature_native_runtime_own_driver_v1',
        process_identity=identity,
        config_sha256=args.config_sha,actually_running=True))
    if args.decision:
        runtime.consume_decision_file(dict(path=args.decision,sha256=args.decision_sha))
    while True:
        summary=runtime.tick();print(json.dumps(summary,ensure_ascii=False),flush=True)
        if args.once or summary['attention'] or summary['closed'] or summary['phase']=='await_model_decision':break
        time.sleep(10)


if __name__=='__main__':main()
