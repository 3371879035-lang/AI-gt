"""Review scaffold: stdlib mirror of ef07 admission checks before torch/CUDA.

Owned by the independent reviewer. This file is NOT an extra capsule runtime
source or authority. Scout may inline this function into its hash-bound worker
and regenerate that worker's source graph; never import an unbound helper from
outside a closed capsule. No helper execution/testing/admission creation here.
"""
import hashlib
import json
from pathlib import Path

PROPOSAL_SHA='3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699'
CORE_SHA='ef07ad263b0fbaaf474c10d0fb5f0b6e14140e7c21e3d799a0f5ceed116afda4'
PARENT_ARMS={'marginal_tether':'marginal_ssl_frozen','marginal_plain':'marginal_ssl_frozen',
             'identity_tether':'identity_ssl_frozen','identity_plain':'identity_ssl_frozen'}

def require(ok,message):
    if not ok:raise ValueError(message)

def checked_document(reference,name):
    require(isinstance(reference,dict) and set(reference)=={'path','sha256'},'Closed pre-CUDA ref '+name)
    path=Path(reference['path'])
    require(path.is_absolute() and path.is_file() and not path.is_symlink()
            and hashlib.sha256(path.read_bytes()).hexdigest()==reference['sha256'],
            'Actual pre-CUDA referenced file bytes '+name)
    document=json.loads(path.read_text(encoding='utf-8-sig'))
    require(isinstance(document,dict) and document.get('proposal_sha256')==PROPOSAL_SHA
            and document.get('core_source_sha256')==CORE_SHA,'Pre-CUDA current proposal/core '+name)
    return document

def verify_pre_cuda_engine_admission(ctx):
    """Call after context validates capsule sources, before runtime imports torch.

    ctx contains intent,binding,engineering,device from the existing worker.
    This validates permission metadata only. Core still independently validates
    exact FIT tensors/parent state before constructing or updating its session.
    """
    intent=ctx['intent'];binding=ctx['binding']
    if ctx['device']=='cpu':
        require(ctx['engineering'] is True and intent['mode']=='cpu_zero_update'
                and intent['target_step']==0,'CPU branch is actual FIT zero-update only')
        return 0
    require(ctx['device']=='cuda:0' and binding['proposal_sha256']==PROPOSAL_SHA
            and binding['model_bundle_sha256']==CORE_SHA,'Exact pre-CUDA device/current core')
    kind='cuda_engineering' if ctx['engineering'] else 'scientific_adaptation'
    arm=intent['arm'];scope=intent['scope'];budget=intent['target_step']
    require(arm in PARENT_ARMS and scope in ('repeat_f0_inner','repeat_f1_inner','repeat_f2_inner'),
            'Exact pre-CUDA arm/scope')
    require(type(budget) is int and (1<=budget<=16 if ctx['engineering'] else budget==6000),
            'Exact bounded engineering or scientific6000 budget')
    admission=intent['engine_admission']
    require(isinstance(admission,dict) and set(admission)=={'schema','kind','proposal_sha256',
            'core_source_sha256','scope','arm','target_updates','refs'}
            and admission['schema']=='supervised_adaptation_admission_v1', 'Closed pre-CUDA core admission')
    require(admission['kind']==kind and admission['scope']==scope and admission['arm']==arm
            and admission['target_updates']==budget and admission['proposal_sha256']==PROPOSAL_SHA
            and admission['core_source_sha256']==CORE_SHA,'Exact pre-CUDA admission identity/budget')
    references=admission['refs']
    require(isinstance(references,dict) and set(references)=={'freeze','study_contract','root_admission','CPU_gate','CUDA_gate'},
            'Complete pre-CUDA admission refs')
    documents={};hashes={}
    for name,reference in references.items():
        if kind=='cuda_engineering' and name=='CUDA_gate':
            require(reference is None,'Engineering cannot use a completed CUDA gate');continue
        documents[name]=checked_document(reference,name);hashes[name]=reference['sha256']
    require(documents['freeze'].get('schema')=='supervised_adaptation_source_freeze_v1',
            'Current mathematical freeze schema before CUDA')
    study=documents['study_contract']
    require(study.get('schema')=='supervised_adaptation_study_contract_v1'
            and type(study.get('target_updates')) is int and study['target_updates']==budget,
            'Current fixed mathematical study before CUDA')
    study_scope=study['scopes'][scope]
    for name in ('FIT_features_sha256','FIT_targets_sha256','ordered_FIT_ids_sha256'):
        require(study_scope[name]==intent['scope_binding'][name],'Exact pre-CUDA FIT input binding '+name)
    parent=study_scope['parents'][PARENT_ARMS[arm]];parent_binding=intent['parent_binding']
    require(parent['checkpoint_sha256']==parent_binding['checkpoint']['sha256']
            and parent['complete_state_sha256']==parent_binding['complete_state_sha256'],
            'Exact pre-CUDA warm terminal parent')
    root=documents['root_admission']
    require(root.get('schema')=='supervised_adaptation_root_admission_v1'
            and root.get('status')=='ADMITTED' and root.get('kind')==kind
            and type(root.get('target_updates')) is int and root['target_updates']==budget
            and scope in root.get('scopes',[]) and arm in root.get('arms',[])
            and 'cuda:0' in root.get('permitted_devices',[]),'Explicit pre-CUDA Root authority')
    require(root.get('bound_refs')=={name:sha for name,sha in hashes.items() if name!='root_admission'},
            'Root binds exact pre-CUDA freeze/study/engineering gate files')
    if not ctx['engineering']:
        require(references['root_admission']==intent['root_live_admission'] and root.get('study_binding')==binding,
                'Same actual Root authority as worker whole source freeze')
    require(documents['CPU_gate'].get('schema')=='supervised_adaptation_CPU_engineering_gate_v1'
            and documents['CPU_gate'].get('passed') is True,'Actual completed CPU gate before CUDA')
    if kind=='scientific_adaptation':
        require(documents['CUDA_gate'].get('schema')=='supervised_adaptation_CUDA_engineering_gate_v1'
                and documents['CUDA_gate'].get('passed') is True,'Actual completed CUDA gate before scientific CUDA')
    return budget
