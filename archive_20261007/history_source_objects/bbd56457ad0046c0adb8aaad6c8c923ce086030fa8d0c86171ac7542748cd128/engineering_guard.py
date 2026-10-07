"""Closed file-hash guard and cross-process engineering budget; stdlib only.

No code here creates an admission or declares a CUDA gate passed.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from contextlib import contextmanager

PROPOSAL_SHA='3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699'
CORE_SHA='ef07ad263b0fbaaf474c10d0fb5f0b6e14140e7c21e3d799a0f5ceed116afda4'
SOURCE_FILES=('engineering_guard.py','cuda_engineering_runner.py')
BUDGET={'main_optimizer_updates':24,'fresh_replay_optimizer_updates':12,
        'independent_plain_oracle_optimizer_updates':6,'aggregate_optimizer_updates':42,
        'aggregate_backward_calls':42,'per_instance_max_updates':2,
        'per_arm_main_updates':2,'per_arm_replay_updates':1,'plain_oracle_updates':1,
        'research_optimizer_updates':0,'research_backward_calls':0}
SCOPES=('repeat_f0_inner','repeat_f1_inner','repeat_f2_inner')
ARMS=('identity_tether','identity_plain','marginal_tether','marginal_plain')
INPUT_KEYS={'scope','parent_arm','parent_checkpoint','parent_complete_state_sha256',
            'FIT_features','FIT_targets','ordered_FIT_ids_sha256',
            'original_study_binding','original_scope_binding'}
MANIFEST_KEYS={'schema','proposal','core_directory','core_source_sha256','cpu_actual_audit',
               'inputs','admissions','output_directory','runtime','budget'}
RUNTIME_KEYS={'threads','interop_threads','expected_torch_version','expected_numpy_version',
              'expected_CUDA_runtime_version','expected_visible_device_count','device'}
ROOT_KEYS={'schema','status','proposal_sha256','core_source_sha256','runner_source_sha256',
           'manifest_sha256','budget','permitted_devices','permitted_modes','output_directory'}

def require(ok,message):
    if not ok:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def bundle_sha(directory=None):
    directory=Path(__file__).resolve().parent if directory is None else Path(directory)
    return hashlib.sha256(json.dumps({n:sha(directory/n) for n in SOURCE_FILES},
                     sort_keys=True,separators=(',',':')).encode()).hexdigest()
def load_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def file_ref(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}
def checked_ref(value):
    require(isinstance(value,dict) and set(value)=={'path','sha256'},'Closed actual file reference')
    path=Path(value['path'])
    require(path.is_absolute() and path.is_file() and not path.is_symlink()
            and sha(path)==value['sha256'],'Actual referenced file hash/path')
    return path
def guard(manifest_path,root_path,root_sha,mode):
    """Validate all authorization bytes before importing torch or touching CUDA."""
    manifest_path=Path(manifest_path);root_path=Path(root_path)
    checked_ref({'path':str(manifest_path),'sha256':sha(manifest_path)})
    checked_ref({'path':str(root_path),'sha256':root_sha})
    manifest=load_json(manifest_path);root=load_json(root_path)
    require(set(manifest)==MANIFEST_KEYS and manifest['schema']=='bounded_actual_FIT_CUDA_engineering_manifest_v1',
            'Closed engineering manifest; no query/audit packet interface')
    require(set(root)==ROOT_KEYS and root['schema']=='bounded_actual_FIT_CUDA_Root_authorization_v1'
            and root['status']=='ADMITTED','Actual file-hash Root engineering authorization required')
    require(root['proposal_sha256']==PROPOSAL_SHA and root['core_source_sha256']==CORE_SHA
            and root['runner_source_sha256']==bundle_sha() and root['manifest_sha256']==sha(manifest_path),
            'Root binds exact reviewed proposal/core/runner/manifest bytes')
    require(manifest['budget']==root['budget']==BUDGET,'Exact aggregate42 engineering budget')
    require(root['permitted_devices']==['cuda:0'] and root['permitted_modes']==['main','fresh_replay']
            and mode in root['permitted_modes'],'Explicit bounded CUDA mode authorization')
    require(manifest['core_source_sha256']==CORE_SHA and sha(checked_ref(manifest['proposal']))==PROPOSAL_SHA,
            'Exact proposal and immutable core identity')
    core=Path(manifest['core_directory']);require(core.is_absolute(),'Absolute core directory')
    core_items={n:sha(checked_ref(file_ref(core/n))) for n in ('feature_model.py','adaptation_engine.py')}
    require(hashlib.sha256(json.dumps(core_items,sort_keys=True,separators=(',',':')).encode()).hexdigest()==CORE_SHA,
            'Reviewed ef07 core bytes unchanged')
    require(set(manifest['runtime'])==RUNTIME_KEYS and manifest['runtime']['device']=='cuda:0'
            and manifest['runtime']['expected_visible_device_count']==1,'Fixed single CUDA runtime contract')
    for k in ('threads','interop_threads'):
        require(type(manifest['runtime'][k]) is int and 1<=manifest['runtime'][k]<=16,'Bounded runtime threads')
    proposal=load_json(checked_ref(manifest['proposal']))
    cpu=load_json(checked_ref(manifest['cpu_actual_audit']))
    require(cpu.get('passed') is True and cpu.get('source_sha256')==CORE_SHA
            and cpu.get('proposal_sha256')==PROPOSAL_SHA and cpu.get('parent_count')==6
            and cpu.get('same_state_factorial_forks')==12 and cpu.get('actual_FIT_optimizer_updates')==0
            and cpu.get('query_truth_read') is False,'Signed actual six-parent CPU audit')
    inputs=manifest['inputs'];require(isinstance(inputs,list) and len(inputs)==6,'Exact six signed parents')
    seen=set()
    for record in inputs:
        require(set(record)==INPUT_KEYS,'Closed FIT-only input record')
        key=(record['scope'],record['parent_arm']);require(key not in seen,'Unique parent record');seen.add(key)
        boundary=next((v for v in proposal['warm_parent_boundaries']
                       if (v['scope'],v['parent_arm'])==key),None)
        require(boundary is not None and record['parent_checkpoint']['sha256']==boundary['local_terminal_checkpoint']['sha256']
                and record['parent_complete_state_sha256']==boundary['complete_state_sha256_in_original_receipt']
                and record['original_study_binding']==boundary['original_study_binding']
                and record['original_scope_binding']==boundary['original_scope_binding'],'Exact proposal warm parent')
        for name in ('parent_checkpoint','FIT_features','FIT_targets'):checked_ref(record[name])
        for name in ('FIT_features','FIT_targets'):
            require(record[name]['sha256']==record['original_scope_binding'][name+'_sha256'],'Original FIT packet hash')
        require(record['ordered_FIT_ids_sha256']==record['original_scope_binding']['ordered_FIT_ids_sha256'],
                'Original FIT identities')
        signed_cpu=[v for v in cpu['rows'] if v['scope']==key[0] and v['arm'].startswith(key[1].split('_')[0]+'_')]
        require(len(signed_cpu)==2 and all(v['parent_checkpoint_sha256']==record['parent_checkpoint']['sha256']
                and v['parent_complete_state_sha256']==record['parent_complete_state_sha256'] for v in signed_cpu),
                'CPU signed parent identities; CPU cache hashes deliberately not used for GPU')
    require(seen=={(s,a+'_ssl_frozen') for s in SCOPES for a in ('identity','marginal')},'Exact parent factorial')
    admissions=manifest['admissions'];require(isinstance(admissions,list) and len(admissions)==12,'Twelve engine admissions')
    admitted=set()
    for row in admissions:
        require(set(row)=={'scope','arm','admission'},'Closed engine admission reference')
        key=(row['scope'],row['arm']);require(key not in admitted,'Unique chain admission');admitted.add(key)
        doc=load_json(checked_ref(row['admission']))
        require(doc.get('kind')=='cuda_engineering' and doc.get('target_updates')==2
                and (doc.get('scope'),doc.get('arm'))==key,'Engineering-only max2 engine admission')
    require(admitted=={(s,a) for s in SCOPES for a in ARMS},'Exact twelve engineering arms')
    output=Path(manifest['output_directory']);require(output.is_absolute() and str(output)==root['output_directory'],
                                                    'Root binds exact output directory')
    require(not output.is_symlink() and not any(p.is_symlink() for p in output.parents),'No symlink output ancestors')
    return manifest,root

def write_new(path,value):
    path=Path(path)
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    return file_ref(path)

class BudgetJournal:
    """Reserve before backward; cross-process attempts survive interrupted calls.

    A failed/abandoned reservation is never recycled. The O_EXCL lock has no
    automatic stale-lock recovery, and an existing output directory prevents
    a second main launch under the same Root authorization.
    """
    def __init__(self,output):self.output=Path(output);self.journal=self.output/'ENGINEERING_BUDGET.jsonl';self.lock=self.output/'BUDGET.lock'
    @contextmanager
    def locked(self):
        fd=os.open(self.lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        try:yield
        finally:os.close(fd);self.lock.unlink()
    def events(self):
        if not self.journal.exists():return []
        return [json.loads(v) for v in self.journal.read_text(encoding='utf-8').splitlines()]
    def append(self,event):
        with self.journal.open('a',encoding='utf-8') as f:
            f.write(json.dumps(event,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    def reserve(self,scope,arm,purpose,index):
        require(scope in SCOPES and arm in ARMS and purpose in ('main','fresh_replay','plain_oracle'),'Exact engineering allocation')
        limit={'main':2,'fresh_replay':1,'plain_oracle':1}[purpose]
        require(type(index) is int and 1<=index<=limit and (purpose!='plain_oracle' or arm.endswith('_plain')),
                'Exact per-arm engineering allocation')
        token='|'.join((scope,arm,purpose,str(index)))
        with self.locked():
            events=self.events();reservations=[v for v in events if v['event']=='reserve']
            require(not any(v['token']==token for v in reservations) and len(reservations)<42,
                    'No engineering retry/reuse or aggregate budget overrun')
            self.append({'event':'reserve','token':token,'scope':scope,'arm':arm,'purpose':purpose,'index':index})
        return token
    def mark(self,token,action):
        require(action in ('backward_started','backward_completed','optimizer_started','optimizer_completed'),'Exact execution event')
        with self.locked():
            events=self.events();require(any(v['event']=='reserve' and v['token']==token for v in events),'Reserved actual operation')
            require(not any(v['event']==action and v['token']==token for v in events),'Each reserved operation executes at most once')
            prior={'backward_completed':'backward_started','optimizer_started':'backward_completed',
                   'optimizer_completed':'optimizer_started'}.get(action)
            require(prior is None or any(v['event']==prior and v['token']==token for v in events),'Backward/optimizer operation order')
            self.append({'event':action,'token':token})
    def summary(self):
        events=self.events();counts={k:sum(v['event']==k for v in events) for k in
                  ('reserve','backward_started','backward_completed','optimizer_started','optimizer_completed')}
        counts['by_purpose']={p:sum(v['event']=='reserve' and v['purpose']==p for v in events)
                              for p in ('main','fresh_replay','plain_oracle')}
        counts['research_optimizer_updates']=counts['research_backward_calls']=0
        return counts
