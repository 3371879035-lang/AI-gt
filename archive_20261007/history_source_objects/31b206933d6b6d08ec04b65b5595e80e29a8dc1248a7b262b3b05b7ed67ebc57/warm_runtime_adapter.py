"""Canonical POSIX receipts, verified local mirrors, unchanged strict guards.

Only file-read location is adapted in private instances of the reviewed three
modules. JSON bodies, intent/contract/state hashes, source checks and closed
schemas are never rewritten. Local metric truth never enters transport.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import sys
import time
import uuid
from pathlib import Path, PurePosixPath

import control_schema as s
from warm_native_transport import NativeTransport

HERE=Path(__file__).resolve().parent
CORE_NAMES=('control_schema.py','adaptation_controller.py','local_scorer.py')
NATIVE_NAMES=('warm_native_transport.py','warm_runtime_adapter.py')


def read_verified(ref):
    s.ref(ref,'native metadata',True)
    return s.read_json(ref['path'])


def write_once(path,value):
    path=Path(path);raw=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():s.require(path.read_bytes()==raw,'Preserve existing runtime bytes')
    else:
        with path.open('xb') as stream:stream.write(raw)
    return {'path':str(path.resolve()),'sha256':s.file_sha(path)}


class ArtifactMirror:
    def __init__(self,policy):
        s.closed(policy,{'schema','remote_root','local_mirror','allowed_workspace','fixed_paths'},'artifact mirror policy')
        s.require(policy['schema']=='warm_artifact_mirror_policy_v1','Mirror schema')
        self.policy=copy.deepcopy(policy);self.policy_sha256=s.digest(policy)
        self.remote_root=PurePosixPath(policy['remote_root'])
        s.require(self.remote_root.is_absolute() and '..' not in self.remote_root.parts,'Absolute own remote mirror root')
        self.workspace=Path(policy['allowed_workspace']).resolve();self.local_root=Path(policy['local_mirror']).resolve()
        s.require(self.local_root.is_relative_to(self.workspace),'Mirror outside authorized workspace')
        s.require(isinstance(policy['fixed_paths'],dict),'Explicit fixed metadata aliases')
        for logical,local in policy['fixed_paths'].items():
            self._remote(logical)
            path=Path(local).resolve()
            s.require(path.is_relative_to(self.workspace) and 'metric_only' not in path.parts
                      and not Path(local).is_symlink(),'Fixed mirror must not expose truth or escape workspace')

    def _remote(self,path):
        p=PurePosixPath(str(path))
        s.require(p.is_absolute() and '..' not in p.parts and p.is_relative_to(self.remote_root),
                  'Original logical path must be whitelisted inside this own new phase')
        return p

    def path(self,path):
        text=str(path)
        if text.startswith('/'):
            logical=PurePosixPath(text)
            if logical.is_relative_to(self.remote_root):
                remote=self._remote(text)
                mapped=self.policy['fixed_paths'].get(str(remote))
                out=Path(mapped) if mapped is not None else self.local_root.joinpath(*remote.relative_to(self.remote_root).parts)
            else:
                # A Linux local controller also has absolute POSIX source paths.
                out=Path(path)
                s.require(out.resolve().is_relative_to(self.workspace),'Unknown external POSIX path is not a mirror alias')
        else:out=Path(path)
        resolved=out.resolve()
        s.require(resolved.is_relative_to(self.workspace) and not out.is_symlink(),'Local read outside authorized workspace or symlink')
        return resolved

    def path_factory(self,path):
        return self.path(path)


class NumpyReadView:
    def __init__(self,np,mirror):self.original=np;self.mirror=mirror
    def __getattr__(self,name):return getattr(self.original,name)
    def load(self,file,*args,**kwargs):
        return self.original.load(self.mirror.path(file),*args,**kwargs)


class GuardSuite:
    """Private module instances adapt I/O only, without touching global modules."""
    def __init__(self,mirror,source_hashes):
        s.closed(source_hashes,CORE_NAMES,'reviewed strict core sources')
        for name,sha in source_hashes.items():s.require(s.file_sha(HERE/name)==sha,'Executing core source changed '+name)
        def load(name):
            spec=importlib.util.spec_from_file_location('warm_private_'+uuid.uuid4().hex,HERE/name)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            return module
        self.schema=load('control_schema.py');self.schema.Path=mirror.path_factory
        self.core=load('adaptation_controller.py');self.core.s=self.schema
        self.scorer=load('local_scorer.py');self.scorer.s=self.schema
        self.scorer.AdaptationController=self.core.AdaptationController;self.scorer.compute_gate=self.core.compute_gate
        self.scorer.np=NumpyReadView(self.scorer.np,mirror)
        self.mirror=mirror


def runtime_projection(config,contract):
    """No final-contract file SHA or late Root bytes appear in this projection."""
    return {'schema':'warm_native_runtime_projection_v1','study_binding':contract['study_binding'],
        'controller_source_hashes':config['source_hashes'],'native_source_hashes':config['native_source_hashes'],
        'transport':config['transport'],'mirror_policy_sha256':config['mirror_policy']['sha256'],
        'metric_bindings_sha256':config['metric_bindings']['sha256'],
        'T2_reference_records_sha256':config['T2_reference_records']['sha256'],
        'runtime_output_root':contract['runtime_output_root'],'run_directory':config['run_directory'],
        'target_updates':6000,'chain_count':12,'total_new_updates':72000}


class NativeRuntime:
    def __init__(self,config,config_sha256,*,fixture_transport=None,snapshot=None):
        s.closed(config,{'schema','contract','source_hashes','native_source_hashes','mirror_policy','transport',
            'metric_bindings','T2_reference_records','run_directory'},'warm native runtime config')
        s.require(config['schema']=='warm_native_runtime_config_v1' and s.hash64(config_sha256),'Native runtime identity')
        self.config=copy.deepcopy(config);self.config_sha256=config_sha256
        native_hashes={name:s.file_sha(HERE/name) for name in NATIVE_NAMES}
        s.require(config['native_source_hashes']==native_hashes,'Native source version changed')
        self.policy=read_verified(config['mirror_policy']);self.mirror=ArtifactMirror(self.policy)
        self.suite=GuardSuite(self.mirror,config['source_hashes'])
        self.contract=read_verified(config['contract'])
        self.suite.schema.validate_study(self.contract)
        s.require(self.contract['local_metric_bindings_sha256']==config['metric_bindings']['sha256'],'Local truth binding identity')
        s.require(self.policy['remote_root']==config['transport']['remote_root'],'Canonical remote roots differ')
        self.mirror._remote(config['transport']['remote_freeze'])
        s.require(PurePosixPath(self.contract['runtime_output_root']).is_relative_to(self.mirror.remote_root),'Frozen output inside own new phase')
        self.simulation_only=self.contract['simulation_only']
        s.require((fixture_transport is not None)==self.simulation_only,'Explicit simulation transport required')
        self.projection=runtime_projection(config,self.contract)
        if not self.simulation_only:
            root=self.suite.schema.read_json(self.contract['root_live_admission']['path'])
            s.require(root.get('native_source_hashes')==native_hashes
                      and root.get('native_runtime_projection_sha256')==s.digest(self.projection), 'New Root must bind exact runtime source and nonself projection')
        self.run_dir=Path(config['run_directory']).resolve()
        s.require(self.run_dir.is_relative_to(HERE) and self.run_dir.name.startswith('runtime_warm_'),'Only controller-owned new runtime directory')
        self.transport=fixture_transport or NativeTransport(config['transport'],self.contract,self.mirror)
        s.require(self.transport.simulation_only==self.simulation_only,'Runtime/transport mode changed')
        self.controller=self.suite.core.AdaptationController(self.contract)
        self.state={'schema':'warm_native_runtime_state_v1','config_sha256':config_sha256,
            'native_source_hashes':native_hashes,'simulation_only':self.simulation_only,
            'projection_sha256':s.digest(self.projection),'serial':0,'history':[], 'managed':{},
            'attempted_launches':{},'attention':None,'closed':False,'controller':self.controller.snapshot()}
        if snapshot is None:
            s.require(not self.run_dir.exists(),'Existing runtime requires explicit restore, never a second new run')
            self.run_dir.mkdir(parents=True,exist_ok=False)
        else:
            s.closed(snapshot,{'schema','state','state_sha256'},'native snapshot')
            s.require(snapshot['schema']=='warm_native_runtime_snapshot_v1' and s.digest(snapshot['state'])==snapshot['state_sha256'],'Native snapshot integrity')
            saved=snapshot['state']
            s.require(saved['config_sha256']==config_sha256 and saved['native_source_hashes']==native_hashes
                and saved['projection_sha256']==s.digest(self.projection) and saved['simulation_only']==self.simulation_only,'Config/source/mode changes cannot resume')
            self._verify_history(saved)
            if not self.simulation_only and saved.get('controller_own_identity'):
                self._previous_driver_inactive(saved['controller_own_identity'])
            self.state=copy.deepcopy(saved);self.controller.restore(self.state['controller'])
            s.require(self.run_dir.is_dir(),'Missing original runtime directory')
        self.persist('runtime_constructed' if snapshot is None else 'runtime_restored_no_relaunch')

    @staticmethod
    def _verify_history(state):
        previous=None;attempts={};managed={};attention=None;closed=False;driver=None
        for i,event in enumerate(state['history'],1):
            body={k:v for k,v in event.items() if k!='event_sha256'}
            s.require(type(event['serial']) is int and event['serial']==i and event['previous_event_sha256']==previous
                and event['event_sha256']==s.digest(body),'Runtime event ledger')
            previous=event['event_sha256']
            detail=event['detail'];kind=event['event']
            if kind=='launch_attempt_recorded':
                s.require(detail['key'] not in attempts,'Duplicate launch event in history')
                attempts[detail['key']]=copy.deepcopy(detail['attempt'])
            elif kind=='own_child_bound':
                key=detail['key'];s.require(key in attempts and key not in managed,'Unattempted child bound')
                attempts[key]['outcome']='identity_bound';managed[key]=dict(detail['launch'],chain_id=detail['chain_id'])
            elif kind in ('worker_complete_retained_slot','all_points_audited_slot_released'):
                prefix='worker:' if kind.startswith('worker_') else 'audit:'
                keys=[k for k,v in managed.items() if k.startswith(prefix) and v['chain_id']==detail['chain_id']]
                s.require(len(keys)==1,'Completion event lacks one owned child');del managed[keys[0]]
            elif kind=='needs_attention':attention=copy.deepcopy(detail)
            elif kind=='fixed_batch_closed':closed=True
            elif kind=='controller_own_identity_first':driver=copy.deepcopy(detail)
            else:s.require(kind in ('runtime_constructed','runtime_restored_no_relaunch','intents_committed_before_launch'),'Unknown native history event')
        s.require(state['serial']==len(state['history']),'Runtime ledger serial')
        s.require(state['attempted_launches']==attempts and state['managed']==managed
            and state['attention']==attention and state['closed']==closed,'Runtime fields not supported by ownership event replay')
        s.require(state.get('controller_own_identity')==driver,'Own runtime identity not supported by event ledger')

    @staticmethod
    def _previous_driver_inactive(identity):
        import psutil
        s.validate_identity(identity)
        try:
            own=psutil.Process(identity['pid'])
            if own.create_time()!=identity['create_time']:return
            s.require(own.exe()==identity['executable'],'Previous own runtime executable differs')
            s.require(own.cmdline()==identity['argv'],'Previous own runtime argv differs')
            s.require(not own.is_running() or own.status()==psutil.STATUS_ZOMBIE,'Previous own runtime remains active; no second driver')
        except psutil.NoSuchProcess:return

    def persist(self,event,detail=None):
        self.state['serial']+=1
        item={'serial':self.state['serial'],'event':event,'detail':copy.deepcopy(detail),
            'previous_event_sha256':self.state['history'][-1]['event_sha256'] if self.state['history'] else None}
        item['event_sha256']=s.digest(item);self.state['history'].append(item)
        self.state['controller']=self.controller.snapshot()
        snapshot={'schema':'warm_native_runtime_snapshot_v1','state':copy.deepcopy(self.state),'state_sha256':s.digest(self.state)}
        reference=write_once(self.run_dir/'snapshots'/('%08d.json'%self.state['serial']),snapshot)
        pending=self.run_dir/'LATEST.pending.json';s.require(not pending.exists(),'Incomplete runtime pointer write needs review')
        pending.write_text(json.dumps(reference,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        os.replace(pending,self.run_dir/'LATEST.json');return reference

    def attention(self,reason,chain=None,evidence=None):
        self.state['attention']={'reason':str(reason),'chain_id':chain,'evidence':evidence,
            'automatic_retry':False,'treated_as_negative_model_reward':False}
        self.persist('needs_attention',self.state['attention'])

    def _launch(self,kind,intent,result_ref=None):
        token=s.digest(intent);key=kind+':'+token
        s.require(key not in self.state['attempted_launches'],'No second launch attempt for an intent/kind')
        self.state['attempted_launches'][key]={'kind':kind,'chain_id':intent['chain_id'],'intent_sha256':token,'outcome':'unknown'}
        self.persist('launch_attempt_recorded',{'key':key,'attempt':self.state['attempted_launches'][key]})
        try:
            launch=self.transport.launch_worker(intent) if kind=='worker' else self.transport.launch_audit(intent,result_ref)
            s.require(launch['schema']=='warm_native_launch_receipt_v1' and launch['launch_accepted'] is True
                and launch['simulation_only']==self.simulation_only and launch['actually_launched'] is (not self.simulation_only)
                and launch['intent_sha256']==token and launch['kind']==kind
                and launch['freeze_sha256']==intent['study_binding']['freeze_sha256'],'Own native launch receipt identity')
            s.validate_identity(launch['identity'])
            s.require(launch['identity']['argv']==launch['argv'],'Native driver and child exact argv')
            if kind=='worker':self.controller.bind_child_identity(intent['chain_id'],launch['identity'])
            self.state['managed'][key]=dict(launch,chain_id=intent['chain_id'])
            self.state['attempted_launches'][key]['outcome']='identity_bound'
            self.persist('own_child_bound',{'key':key,'launch':launch,'chain_id':intent['chain_id']})
        except Exception as error:self.attention('Launch unknown/invalid; no retry: '+repr(error),intent['chain_id'])

    def _finished(self,key,row):
        managed=self.state['managed'][key];chain=managed['chain_id'];kind=managed['kind']
        if row.get('failed'):
            self.transport.fetch(row['failed']['path'],row['failed']['sha256'])
            self.attention('Saved implementation/audit failure',chain,row['failed']);return
        label='result' if kind=='worker' else 'audit'
        if row.get(label):
            if row.get('alive') is not False:return
            s.require(row.get('identity_status') in ('confirmed_absent','own_identity_exact'),'Saved receipt does not resolve PID reuse/identity mismatch')
            ref=row[label];receipt=self.transport.raw_json(ref)
            intent=self.controller.state['chains'][chain]['intent']
            if kind=='worker':
                self.suite.schema.validate_worker_receipt(intent,receipt)
                s.require(receipt['identity']==managed['identity'],'Worker driver/receipt identity exact')
                self.transport.fetch_worker_artifacts(receipt)
                self.controller.accept_worker_result(chain,ref)
                del self.state['managed'][key];self.persist('worker_complete_retained_slot',{'chain_id':chain,'ref':ref})
                self._launch('audit',intent,ref)
            else:
                s.require(receipt['identity']==managed['identity'],'Fresh audit driver/receipt identity exact')
                self.transport.fetch_audit_artifacts(receipt)
                self.controller.accept_saved_audit(chain,ref)
                del self.state['managed'][key];self.persist('all_points_audited_slot_released',{'chain_id':chain,'ref':ref})
        elif row.get('alive') is False:
            self.attention('Owned process ended without a valid complete receipt; no retry',chain)

    def tick(self):
        if self.state['closed'] or self.state['attention'] is not None:return
        self.controller._preflight()
        try:
            for key,attempt in self.state['attempted_launches'].items():
                if attempt['outcome']=='unknown' and key not in self.state['managed']:
                    self.attention('Restored unknown native launch is never retried',attempt['chain_id']);return
            rows=self.transport.statuses(self.state['managed'])
            for key in list(self.state['managed']):
                s.require(key in rows,'Unknown own child status; not dead')
                self._finished(key,rows[key])
                if self.state['attention'] is not None:return
            # Recover only a never-attempted action after a persisted boundary.
            for chain in self.controller.state['chains'].values():
                intent=chain['intent']
                if intent is None:continue
                kind='worker' if chain['status']=='planned' else 'audit' if chain['status']=='result_received' else None
                if kind is not None and kind+':'+s.digest(intent) not in self.state['attempted_launches']:
                    self._launch(kind,intent,chain['worker_receipt'] if kind=='audit' else None)
                    if self.state['attention'] is not None:return
            if all(c['status']=='audited' for c in self.controller.state['chains'].values()):
                provider=self.suite.scorer.LocalTruthProvider(self.config['metric_bindings'],self.policy['allowed_workspace'],self.simulation_only)
                reference_records=read_verified(self.config['T2_reference_records'])
                report=self.suite.scorer.score_completed_batch(self.controller,reference_records,provider)
                ref=write_once(self.run_dir/'LOCAL_SCORE.json',report)
                self.controller.accept_scoring_receipt(ref)
                self.controller.consume_model_decision(report['gate']['allowed_decision'])
                self.state['closed']=True;self.persist('fixed_batch_closed',{'local_scoring':ref,'decision':self.controller.state['decision']});return
            intents=self.controller.plan_next_intents()
            if intents:self.persist('intents_committed_before_launch',{'intent_sha256s':[s.digest(i) for i in intents]})
            for intent in intents:
                self._launch('worker',intent)
                if self.state['attention'] is not None:return
        except Exception as error:self.attention('Runtime validation failed; no model negative reward: '+repr(error))


def main():
    p=argparse.ArgumentParser(description='Admitted warm native runtime; source inspection makes no launch')
    p.add_argument('--config',required=True);p.add_argument('--config-sha256',required=True)
    p.add_argument('--execute',action='store_true');p.add_argument('--resume');p.add_argument('--resume-sha256')
    args=p.parse_args();s.require(args.execute,'Explicit execute flag and new Root admission are required')
    s.require(sys.flags.utf8_mode and sys.flags.dont_write_bytecode,'Python -X utf8 -B required')
    config=read_verified({'path':args.config,'sha256':args.config_sha256})
    s.require((args.resume is None)==(args.resume_sha256 is None),'Resume metadata paired hash')
    snapshot=read_verified({'path':args.resume,'sha256':args.resume_sha256}) if args.resume else None
    runtime=NativeRuntime(config,args.config_sha256,snapshot=snapshot)
    import psutil
    process=psutil.Process(os.getpid());argv=process.cmdline()
    runtime.state['controller_own_identity']={'pid':process.pid,'create_time':process.create_time(),
        'executable':process.exe(),'argv':argv,'argv_sha256':s.digest(argv)}
    runtime.persist('controller_own_identity_first',runtime.state['controller_own_identity'])
    while not runtime.state['closed'] and runtime.state['attention'] is None:
        runtime.tick()
        if not runtime.state['closed'] and runtime.state['attention'] is None:time.sleep(10)


if __name__=='__main__':main()
