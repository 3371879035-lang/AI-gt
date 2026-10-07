"""Pure scheduler for a fixed 72000-update batch; no process launch or truth.

The only release from a running slot is a complete four-point saved audit.
The CLI writes intents/state and consumes existing receipts; it has no native
transport, SSH, process control, CUDA, training or 12000/20000-step operation.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath

import control_schema as s


class AdaptationController:
    def __init__(self, contract):
        s.validate_study(contract)
        self.contract = copy.deepcopy(contract)
        self.contract_sha256 = s.digest(contract)
        self._replaying = False
        self.state = self._empty()

    def _empty(self):
        return {'schema':'warm_adaptation_controller_state_v1',
            'contract_sha256':self.contract_sha256,
            'study_binding':copy.deepcopy(self.contract['study_binding']),
            'simulation_only':self.contract['simulation_only'], 'serial':0, 'events':[],
            'chains':{s.chain_id(scope,arm):{'status':'pending','intent':None,
                'worker_receipt':None,'saved_audit':None,'identity':None,'score':None}
                for scope in s.SCOPES for arm in s.ARMS},
            'new_audited_updates':0,'new_audited_backward_calls':0,
            'ancestral_SSL_steps_per_child':6000,'ancestral_head_steps_per_child':6000,
            'scoring_receipt':None,'gate':None,'decision':None,'invalid_executions':[]}

    def _event(self, kind, payload):
        event = {'serial':self.state['serial']+1, 'kind':kind, 'payload':copy.deepcopy(payload),
            'previous_event_sha256':self.state['events'][-1]['event_sha256'] if self.state['events'] else None}
        event['event_sha256'] = s.digest(event)
        self.state['events'].append(event)
        self.state['serial'] += 1

    def _preflight(self):
        s.validate_study(self.contract)
        s.require(self.contract_sha256 == s.digest(self.contract), 'Contract mutated')

    def _chain(self, chain):
        s.require(chain in self.state['chains'], 'Unknown chain')
        return self.state['chains'][chain]

    def _load(self, ref):
        s.ref(ref, 'receipt', True)
        return s.read_json(ref['path'])

    def _intent(self, scope, arm):
        pk = s.parent_key(scope,s.parent_arm(arm))
        root = self.contract['runtime_output_root']
        output_path = PurePosixPath(root) if root.startswith('/') else PureWindowsPath(root)
        s.require(output_path.is_absolute(), 'Absolute portable worker output root')
        return {'schema':'warm_adaptation_launch_intent_v1',
            'simulation_only':self.contract['simulation_only'], 'chain_id':s.chain_id(scope,arm),
            'scope':scope,'arm':arm,'stage':s.STAGE,'seed':self.contract['seeds'][scope],
            'start_step':0,'target_step':6000,'checkpoint_points':list(s.POINTS),
            'study_binding':copy.deepcopy(self.contract['study_binding']),
            'scope_binding':copy.deepcopy(self.contract['scopes'][scope]),
            'parent_binding':copy.deepcopy(self.contract['parents'][pk]),
            'initial_state_binding':copy.deepcopy(self.contract['initial_states'][pk]),
            'stage_capsule':copy.deepcopy(self.contract['stage_capsules'][pk]),
            'audit_capsule':copy.deepcopy(self.contract['audit_capsules'][pk]),
            'environment_contract':copy.deepcopy(self.contract['environment_contract']),
            'root_live_admission':copy.deepcopy(self.contract['root_live_admission']),
            'engine_admission':copy.deepcopy(self.contract['engine_admissions'][s.chain_id(scope,arm)]),
            'threads':2,'output_dir':str(output_path/s.chain_id(scope,arm)/'adaptation_000000_to_006000')}

    def plan_next_intents(self):
        self._preflight()
        if self.state['invalid_executions'] or self.state['decision'] is not None:
            return []
        occupied = sum(c['status'] in ('planned','result_received','failed') for c in self.state['chains'].values())
        available = self.contract['max_workers']-occupied
        if available <= 0:
            return []
        intents = []
        for scope in s.SCOPES:
            for arm in s.ARMS:
                c = self._chain(s.chain_id(scope,arm))
                if c['status'] == 'pending' and len(intents) < available:
                    intent = self._intent(scope,arm)
                    s.validate_intent(intent,self.contract)
                    native_output = (os.name=='nt' and not intent['output_dir'].startswith('/')) or (os.name!='nt' and intent['output_dir'].startswith('/'))
                    if not self._replaying and native_output:
                        s.require(not Path(intent['output_dir']).exists(), 'Worker output already exists; no restart')
                    intents.append(intent)
        if intents:
            for intent in intents:
                c = self._chain(intent['chain_id'])
                c['intent'] = copy.deepcopy(intent); c['status'] = 'planned'
            self._event('plan', {'intents':intents})
        return copy.deepcopy(intents)

    def bind_child_identity(self, chain, identity):
        self._preflight()
        c = self._chain(chain)
        s.validate_identity(identity)
        s.require(c['status'] == 'planned', 'Identity only for a planned child')
        if c['identity'] is not None:
            s.require(c['identity'] == identity, 'Child identity changed')
            return False
        c['identity'] = copy.deepcopy(identity)
        self._event('identity', {'chain_id':chain,'identity':identity})
        return True

    def accept_worker_result(self, chain, receipt_ref):
        self._preflight()
        c = self._chain(chain)
        result = self._load(receipt_ref)
        s.require(c['intent'] is not None, 'Unplanned result')
        s.validate_worker_receipt(c['intent'],result)
        if c['worker_receipt'] is not None:
            s.require(c['worker_receipt'] == receipt_ref, 'Conflicting duplicate worker receipt')
            return False
        s.require(c['status'] == 'planned', 'Receipt for nonrunning child')
        s.require(c['identity'] is not None and result['identity'] == c['identity'], 'Actual driver-bound own identity required')
        expected_sources = {n:r['sha256'] for n,r in self.contract['source_files'].items()}
        s.require(result['source_hashes'] == expected_sources, 'Receipt exact overall worker sources')
        for record in result['checkpoint_records']:
            self._verify_record(record)
        s.ref(result['scalar_trace'], 'FIT-only scalar trace', True)
        c['worker_receipt'] = copy.deepcopy(receipt_ref)
        c['status'] = 'result_received'
        self._event('worker_result', {'chain_id':chain,'ref':receipt_ref})
        return True

    @staticmethod
    def _verify_record(record):
        checkpoint = record['checkpoint']
        s.ref({k:checkpoint[k] for k in ('path','sha256')}, 'saved checkpoint', True)
        s.ref(record['FIT_decode'], 'saved FIT decode', True)
        s.ref(record['statistics'], 'saved statistics', True)

    def accept_saved_audit(self, chain, audit_ref):
        self._preflight()
        c = self._chain(chain)
        s.require(c['worker_receipt'] is not None, 'Audit precedes complete worker result')
        result = self._load(c['worker_receipt']); audit = self._load(audit_ref)
        s.validate_saved_audit(c['intent'],result,c['worker_receipt']['sha256'],audit)
        if c['saved_audit'] is not None:
            s.require(c['saved_audit'] == audit_ref, 'Conflicting duplicate audit')
            return False
        s.require(c['status'] == 'result_received', 'Audit for noncompleted child')
        for record,point in zip(result['checkpoint_records'],audit['saved_points']):
            self._verify_record(record)
            q = point['query_prediction']
            s.ref({k:q[k] for k in ('path','sha256')}, 'saved query decode', True)
        c['saved_audit'] = copy.deepcopy(audit_ref); c['status'] = 'audited'
        self.state['new_audited_updates'] += 6000
        self.state['new_audited_backward_calls'] += 6000
        self._event('saved_audit', {'chain_id':chain,'ref':audit_ref})
        return True

    def record_invalid_execution(self, chain, reason, evidence_ref):
        self._preflight()
        c = self._chain(chain)
        s.require(c['status'] in ('planned','result_received'), 'Invalid execution must identify existing child')
        s.require(isinstance(reason,str) and reason, 'Invalidity reason required')
        s.ref(evidence_ref, 'failure evidence', True)
        failure = {'chain_id':chain,'reason':reason,'evidence':copy.deepcopy(evidence_ref)}
        if failure in self.state['invalid_executions']:
            return False
        c['status'] = 'failed'
        self.state['invalid_executions'].append(failure)
        self._event('invalid',failure)
        return True

    def scoring_inputs(self):
        """All byte gates run before the scorer may call a truth provider."""
        self._preflight()
        s.require(not self.state['invalid_executions'], 'Invalid execution is not model evidence')
        s.require(all(c['status']=='audited' for c in self.state['chains'].values())
                  and self.state['new_audited_updates'] == self.state['new_audited_backward_calls'] == 72000,
                  'All twelve completed and saved audited stages required before truth')
        out = []
        for chain,c in self.state['chains'].items():
            result = self._load(c['worker_receipt']); audit = self._load(c['saved_audit'])
            s.validate_saved_audit(c['intent'],result,c['worker_receipt']['sha256'],audit)
            for record,point in zip(result['checkpoint_records'],audit['saved_points']):
                self._verify_record(record)
                q = point['query_prediction']
                s.ref({k:q[k] for k in ('path','sha256')}, 'all-point query prediction', True)
            out.append({'chain_id':chain,'intent':copy.deepcopy(c['intent']),
                'worker_receipt':copy.deepcopy(c['worker_receipt']),
                'saved_audit':copy.deepcopy(c['saved_audit']),
                'terminal_prediction':copy.deepcopy(audit['saved_points'][-1]['query_prediction'])})
        return out

    def accept_scoring_receipt(self, receipt_ref):
        inputs = self.scoring_inputs()
        receipt = self._load(receipt_ref)
        s.closed(receipt, {'schema','simulation_only','contract_sha256','study_binding','primary_step',
            'all_twelve_saved_audits_before_truth','truth_loads','metrics','T2_metrics',
            'worker_receipt_sha256s','saved_audit_sha256s','reference_bindings','gate',
            'local_generator_sha256','metric_bindings_sha256'}, 'local scoring receipt')
        s.require(receipt['schema']=='warm_adaptation_local_scoring_receipt_v1'
            and receipt['simulation_only']==self.contract['simulation_only']
            and receipt['contract_sha256']==self.contract_sha256
            and receipt['study_binding']==self.contract['study_binding']
            and type(receipt['primary_step']) is int and receipt['primary_step']==6000
            and receipt['all_twelve_saved_audits_before_truth'] is True
            and type(receipt['truth_loads']) is int and receipt['truth_loads']==3, 'Local scoring provenance')
        s.require(receipt['local_generator_sha256']==self.contract['controller_source_files']['local_scorer.py']['sha256']
                  and receipt['metric_bindings_sha256']==self.contract['local_metric_bindings_sha256'], 'Local scorer and truth metadata identity')
        s.require(receipt['worker_receipt_sha256s']=={v['chain_id']:v['worker_receipt']['sha256'] for v in inputs}
            and receipt['saved_audit_sha256s']=={v['chain_id']:v['saved_audit']['sha256'] for v in inputs}
            and receipt['reference_bindings']==self.contract['T2_reference_bindings'], 'Scored artifacts drift')
        gate = compute_gate(receipt['metrics'],receipt['T2_metrics'])
        s.require(receipt['gate']==gate, 'Decision rule changed')
        if self.state['scoring_receipt'] is not None:
            s.require(self.state['scoring_receipt']==receipt_ref, 'Conflicting duplicate scoring receipt')
            return False
        for chain,metric in receipt['metrics'].items():
            self._chain(chain)['score'] = copy.deepcopy(metric)
        self.state['scoring_receipt'] = copy.deepcopy(receipt_ref)
        self.state['gate'] = gate
        self._event('scored', {'ref':receipt_ref})
        return True

    def consume_model_decision(self, decision):
        self._preflight()
        s.require(self.state['gate'] is not None, 'Unknown scores cannot drive model decision')
        allowed = 'candidate_for_independent_confirmation' if self.state['gate']['passed'] else 'stop'
        s.require(decision==allowed, 'This stage has no extension, rescue or unadmitted confirmation')
        if self.state['decision'] is not None:
            s.require(self.state['decision']==decision, 'Decision cannot change')
            return False
        self.state['decision'] = decision
        self._event('decision', {'decision':decision})
        return True

    def snapshot(self):
        state = copy.deepcopy(self.state)
        return {'schema':'warm_adaptation_controller_snapshot_v1','state':state,'state_sha256':s.digest(state)}

    def restore(self, snapshot):
        self._preflight()
        s.closed(snapshot, {'schema','state','state_sha256'}, 'controller snapshot')
        s.require(snapshot['schema']=='warm_adaptation_controller_snapshot_v1'
            and snapshot['state_sha256']==s.digest(snapshot['state']), 'Snapshot integrity')
        saved = snapshot['state']
        s.require(saved.get('contract_sha256')==self.contract_sha256
                  and saved.get('study_binding')==self.contract['study_binding']
                  and saved.get('simulation_only')==self.contract['simulation_only'], 'Source-bound restore')
        fresh = AdaptationController(self.contract)
        fresh._replaying = True
        previous = None
        for i,event in enumerate(saved.get('events',[]),1):
            s.closed(event, {'serial','kind','payload','previous_event_sha256','event_sha256'}, 'event')
            body = {k:v for k,v in event.items() if k!='event_sha256'}
            s.require(type(event['serial']) is int and event['serial']==i
                      and event['previous_event_sha256']==previous and event['event_sha256']==s.digest(body), 'Event ledger')
            p = event['payload']; kind = event['kind']
            if kind=='plan':
                s.require(fresh.plan_next_intents()==p['intents'], 'Plan replay mismatch')
            elif kind=='identity': fresh.bind_child_identity(p['chain_id'],p['identity'])
            elif kind=='worker_result': fresh.accept_worker_result(p['chain_id'],p['ref'])
            elif kind=='saved_audit': fresh.accept_saved_audit(p['chain_id'],p['ref'])
            elif kind=='invalid': fresh.record_invalid_execution(p['chain_id'],p['reason'],p['evidence'])
            elif kind=='scored': fresh.accept_scoring_receipt(p['ref'])
            elif kind=='decision': fresh.consume_model_decision(p['decision'])
            else: raise s.ContractError('Unknown event kind')
            s.require(fresh.state['events'][-1]==event, 'Replay event drift')
            previous = event['event_sha256']
        s.require(fresh.state==saved, 'Snapshot fields not supported by event replay')
        self.state = copy.deepcopy(fresh.state)
        return self


def validate_metric(metric):
    s.closed(metric, {'Iron_WMAPE','Time_WMAPE','joint_score'}, 'aggregate metric')
    s.require(all(s.finite(v) for v in metric.values()) and metric['Iron_WMAPE']>=0 and metric['Time_WMAPE']>=0,
              'Finite two-target WMAPE')
    expected = 100.0-50.0*(metric['Iron_WMAPE']+metric['Time_WMAPE'])
    s.require(math.isclose(metric['joint_score'],expected,rel_tol=1e-12,abs_tol=1e-12), 'Joint score definition')


def compute_gate(metrics, t2_metrics):
    s.closed(metrics, {s.chain_id(scope,arm) for scope in s.SCOPES for arm in s.ARMS}, 'all twelve metrics')
    s.closed(t2_metrics, s.SCOPES, 'all same-FIT T2 metrics')
    for metric in list(metrics.values())+list(t2_metrics.values()): validate_metric(metric)
    means = {arm:{k:sum(metrics[s.chain_id(scope,arm)][k] for scope in s.SCOPES)/3.0
                  for k in ('Iron_WMAPE','Time_WMAPE','joint_score')} for arm in s.ARMS}
    t2_mean = {k:sum(t2_metrics[scope][k] for scope in s.SCOPES)/3.0 for k in ('Iron_WMAPE','Time_WMAPE','joint_score')}
    mt = means['marginal_tether']
    deltas = {scope:metrics[s.chain_id(scope,'marginal_tether')]['joint_score']-t2_metrics[scope]['joint_score'] for scope in s.SCOPES}
    interaction = {scope:metrics[s.chain_id(scope,'marginal_tether')]['joint_score']
        -metrics[s.chain_id(scope,'marginal_plain')]['joint_score']
        -metrics[s.chain_id(scope,'identity_tether')]['joint_score']
        +metrics[s.chain_id(scope,'identity_plain')]['joint_score'] for scope in s.SCOPES}
    checks = {'marginal_tether_mean_above_marginal_plain':mt['joint_score']>means['marginal_plain']['joint_score'],
        'marginal_tether_mean_above_identity_tether':mt['joint_score']>means['identity_tether']['joint_score'],
        'marginal_tether_mean_above_sameFIT_T2':mt['joint_score']>t2_mean['joint_score'],
        'no_negative_fold_joint_vs_T2':all(v>=0 for v in deltas.values()),
        'neither_mean_target_WMAPE_worse_vs_T2':all(mt[k]<=t2_mean[k] for k in ('Iron_WMAPE','Time_WMAPE'))}
    return {'primary_step':6000,'passed':all(checks.values()),'checks':checks,'arm_means':means,
        'T2_mean':t2_mean,'marginal_tether_minus_T2_by_fold':deltas,'factorial_interaction_by_fold':interaction,
        'factorial_interaction_mean':sum(interaction.values())/3.0,
        'allowed_decision':'candidate_for_independent_confirmation' if all(checks.values()) else 'stop',
        'further_updates_admitted':0,'independent_confirmation_requires_new_contract':True}


def main():
    p = argparse.ArgumentParser(description='Source-only fixed warm adaptation scheduler; never launches workers')
    p.add_argument('--contract',required=True); p.add_argument('--state',required=True)
    p.add_argument('--operation',required=True,choices=('initialize','plan','bind-identity','accept-result','accept-audit','accept-score','decide','snapshot'))
    p.add_argument('--chain'); p.add_argument('--artifact'); p.add_argument('--artifact-sha256')
    p.add_argument('--decision'); p.add_argument('--output')
    args = p.parse_args()
    ctl = AdaptationController(s.read_json(args.contract)); state_path = Path(args.state)
    if args.operation=='initialize': s.require(not state_path.exists(),'Existing state cannot be overwritten')
    else: s.require(state_path.is_file(),'Existing complete state required'); ctl.restore(s.read_json(state_path))
    receipt = {'path':args.artifact,'sha256':args.artifact_sha256}
    out = None
    if args.operation=='plan': out = ctl.plan_next_intents()
    elif args.operation=='bind-identity': ctl.bind_child_identity(args.chain,ctl._load(receipt))
    elif args.operation=='accept-result': ctl.accept_worker_result(args.chain,receipt)
    elif args.operation=='accept-audit': ctl.accept_saved_audit(args.chain,receipt)
    elif args.operation=='accept-score': ctl.accept_scoring_receipt(receipt)
    elif args.operation=='decide': ctl.consume_model_decision(args.decision)
    if args.output:
        output = Path(args.output); s.require(not output.exists(),'Output already exists')
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(out if out is not None else ctl.snapshot(),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    state_path.parent.mkdir(parents=True,exist_ok=True)
    temporary = state_path.with_name(state_path.name+'.writing')
    s.require(not temporary.exists(),'Incomplete prior state write requires review')
    temporary.write_text(json.dumps(ctl.snapshot(),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(state_path)


if __name__=='__main__': main()
