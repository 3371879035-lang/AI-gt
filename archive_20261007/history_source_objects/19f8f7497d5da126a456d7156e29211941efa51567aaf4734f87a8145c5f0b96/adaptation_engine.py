"""Reviewable device-explicit supervised-adaptation implementation.

This module has no training CLI/controller/transport. CPU actual FIT sessions
remain zero-update. CUDA and6000-step scientific sessions require future exact
file-hash-bound admission; their source is implemented but not executed here.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from feature_model import (FeatureRepresentation, FitPreprocessor, PhysicalHead,
                           physical_loss, state_hash, tensor_hash, validate_fields)

PROPOSAL_SHA256 = '3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699'
ARMS = {'marginal_tether':('marginal_ssl_frozen',.01),
        'marginal_plain':('marginal_ssl_frozen',0.),
        'identity_tether':('identity_ssl_frozen',.01),
        'identity_plain':('identity_ssl_frozen',0.)}
BINDING_KEYS = {'proposal_sha256','source_sha256','scope','FIT_features_sha256',
    'FIT_targets_sha256','ordered_FIT_ids_sha256','parent_checkpoint_sha256',
    'parent_complete_state_sha256','original_study_binding','original_scope_binding',
    'parent_source_hashes'}
PARENT_KEYS = {'schema','study_binding','scope_binding','intent','source_hashes',
               'session','runtime_state','trace','ledger'}
PARENT_SESSION_KEYS = {'schema','binding','arm','seed','declared_head_ceiling','step',
    'backward_calls','fit_x_sha256','fit_y_sha256','fit_ids','ssl_boundary',
    'frozen_sha256','representation','head','optimizer','row_rng','rng','opt_config'}
RNG_KEYS = {'python','numpy','torch_cpu','torch_cuda'}
SNAPSHOT_KEYS = {'schema','binding','arm','lambda_weight','engineering_kind',
    'engineering_update_limit','step','backward_calls','engineering_ledger',
    'parent_provenance','fit_x_sha256','fit_y_sha256','fit_ids','head_parameter_names',
    'encoder_parameter_names','model','head','reference','reference_cache','v0',
    'fixed_hashes','optimizer','row_rng','rng','runtime_state','runtime_contract',
    'device','max_updates','admission_sha256','parent_cuda_rng_archive'}
STATE_SCHEMA='supervised_adaptation_complete_state_v2'
PRIMARY_ADAPTATION_UPDATES=6000
ADMISSION_KEYS={'schema','kind','proposal_sha256','core_source_sha256','scope','arm','target_updates','refs'}

def require(ok, message):
    if not ok: raise ValueError(message)

def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source_bundle_hash():
    base=Path(__file__).resolve().parent
    items={name:file_sha(base/name) for name in ('feature_model.py','adaptation_engine.py')}
    return hashlib.sha256(json.dumps(items,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def tree_hash(value):
    """Literal legacy structural digest, required for exact parent envelopes."""
    h=hashlib.sha256()
    def add(x):
        if isinstance(x,torch.Tensor): h.update(b'T'+tensor_hash(x).encode())
        elif isinstance(x,np.ndarray): h.update(b'N'+str(x.dtype).encode()+repr(x.shape).encode()+x.tobytes())
        elif isinstance(x,dict):
            h.update(b'D')
            for k in sorted(x,key=lambda k:(type(k).__name__,repr(k))): add(k); add(x[k])
        elif isinstance(x,(tuple,list)):
            h.update(b'U' if isinstance(x,tuple) else b'L')
            for v in x: add(v)
        else: h.update(type(x).__name__.encode()+repr(x).encode()+b';')
    add(value); return h.hexdigest()

def ids_sha(ids):
    return hashlib.sha256('\n'.join(map(str,ids)).encode('utf-8')).hexdigest()

def capture_rng(cuda_archive=None,device='cpu'):
    if str(device)=='cpu':
        require(not torch.cuda.is_initialized(),'CPU engineering must not initialize CUDA')
        cuda=copy.deepcopy([] if cuda_archive is None else cuda_archive)
    else:
        require(str(device)=='cuda:0' and torch.cuda.is_initialized(),'Exact initialized CUDA device')
        cuda=[t.clone() for t in torch.cuda.get_rng_state_all()]
    return {'python':random.getstate(),'numpy':np.random.get_state(),
            'torch_cpu':torch.get_rng_state().clone(),
            'torch_cuda':cuda}

def restore_rng(rng,device='cpu'):
    require(set(rng)==RNG_KEYS,'Closed RNG state required')
    require(isinstance(rng['torch_cpu'],torch.Tensor) and rng['torch_cpu'].dtype==torch.uint8,
            'Exact Torch CPU RNG tensor')
    require(isinstance(rng['torch_cuda'],list) and all(isinstance(t,torch.Tensor)
            and t.dtype==torch.uint8 and t.device.type=='cpu' for t in rng['torch_cuda']),
            'Original CUDA RNG bytes must remain archived on CPU')
    if str(device)=='cpu':
        require(not torch.cuda.is_initialized(),'No CUDA initialization in CPU engineering')
    else:
        require(str(device)=='cuda:0' and torch.cuda.is_initialized()
                and len(rng['torch_cuda'])==torch.cuda.device_count()==1,
                'Exact original all-CUDA RNG device count')
    random.setstate(rng['python']); np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch_cpu'])
    if str(device)=='cuda:0':torch.cuda.set_rng_state_all(rng['torch_cuda'])

def restore_rng_cpu(rng):return restore_rng(rng,'cpu')

def cpu_tree(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)

def validate_admission(admission,kind,arm,device,binding,engineering_limit):
    """File hashes plus explicit Root status; no boolean-only admission bypass."""
    require(isinstance(admission,dict) and set(admission)==ADMISSION_KEYS
            and admission['schema']=='supervised_adaptation_admission_v1','Missing closed signed admission')
    require(admission['kind']==kind and admission['arm']==arm and admission['scope']==binding['scope']
            and admission['proposal_sha256']==PROPOSAL_SHA256
            and admission['core_source_sha256']==source_bundle_hash() and device=='cuda:0',
            'Admission source/proposal/scope/arm/device identity')
    budget=admission['target_updates']
    require(type(budget) is int and (budget==PRIMARY_ADAPTATION_UPDATES if kind=='scientific_adaptation'
            else 1<=budget==engineering_limit<=16),'Fixed admitted stage budget')
    require(kind!='scientific_adaptation' or engineering_limit==0,'Scientific mode cannot alias an engineering budget')
    refs=admission['refs'];required={'freeze','study_contract','root_admission','CPU_gate','CUDA_gate'}
    require(isinstance(refs,dict) and set(refs)==required,'Complete admission reference set')
    docs={};hashes={}
    for name,value in refs.items():
        if name=='CUDA_gate' and kind=='cuda_engineering':
            require(value is None,'Engineering gate cannot impersonate completed CUDA gate');continue
        require(isinstance(value,dict) and set(value)=={'path','sha256'},'Closed gate reference '+name)
        path=Path(value['path'])
        require(path.is_absolute() and path.is_file() and not path.is_symlink()
                and file_sha(path)==value['sha256'],'Actual admission reference bytes '+name)
        doc=json.loads(path.read_text(encoding='utf-8-sig'));docs[name]=doc;hashes[name]=value['sha256']
        require(doc.get('proposal_sha256')==PROPOSAL_SHA256
                and doc.get('core_source_sha256')==source_bundle_hash(),'Gate source/proposal mismatch '+name)
    require(docs['freeze'].get('schema')=='supervised_adaptation_source_freeze_v1','Future independent source freeze required')
    study=docs['study_contract']
    require(study.get('schema')=='supervised_adaptation_study_contract_v1'
            and study.get('target_updates')==budget,'Exact fixed study budget')
    scope=study['scopes'][binding['scope']]
    for k in ('FIT_features_sha256','FIT_targets_sha256','ordered_FIT_ids_sha256'):
        require(scope[k]==binding[k],'Study scope input binding '+k)
    p=scope['parents'][ARMS[arm][0]]
    require(p['checkpoint_sha256']==binding['parent_checkpoint_sha256']
            and p['complete_state_sha256']==binding['parent_complete_state_sha256'],'Study exact warm parent')
    root=docs['root_admission']
    require(root.get('schema')=='supervised_adaptation_root_admission_v1' and root.get('status')=='ADMITTED'
            and root.get('kind')==kind and root.get('target_updates')==budget
            and binding['scope'] in root.get('scopes',[]) and arm in root.get('arms',[])
            and device in root.get('permitted_devices',[]),'Explicit Root admission')
    expected={k:v for k,v in hashes.items() if k!='root_admission'}
    require(root.get('bound_refs')==expected,'Root must bind exact freeze/study/engineering gates')
    require(docs['CPU_gate'].get('schema')=='supervised_adaptation_CPU_engineering_gate_v1'
            and docs['CPU_gate'].get('passed') is True,'Completed CPU engineering gate')
    if kind=='scientific_adaptation':
        require(docs['CUDA_gate'].get('schema')=='supervised_adaptation_CUDA_engineering_gate_v1'
                and docs['CUDA_gate'].get('passed') is True,'Actual completed CUDA engineering gate')
    return budget,tree_hash(admission)

def functional_tether(h, reference, v0):
    require(h.ndim==2 and h.shape==reference.shape and h.shape[1]==32,'Exact32-dimensional tether pair')
    require(v0.ndim==0 and bool(torch.isfinite(v0)) and float(v0)>1e-12,'Noncollapsed finite FIT reference scale')
    require(bool(torch.isfinite(h).all() and torch.isfinite(reference).all()),'Finite representation')
    # .mean() already divides by rows AND32 dimensions.
    return (h.double()-reference.detach().double()).square().mean()/v0.detach().double()

def representation_from_state(state):
    """Instantiate the exact copied architecture without refitting FIT stats."""
    net=FeatureRepresentation.__new__(FeatureRepresentation);nn.Module.__init__(net)
    prep=FitPreprocessor.__new__(FitPreprocessor);nn.Module.__init__(prep)
    for name in ('mean','scale','constant'):
        prep.register_buffer(name,state['preprocessor.'+name].detach().cpu().clone())
    net.preprocessor=prep
    net.encoder=nn.Sequential(nn.Linear(23,128),nn.LayerNorm(128),nn.ReLU(),
        nn.Linear(128,128),nn.LayerNorm(128),nn.ReLU(),nn.Linear(128,32),nn.LayerNorm(32))
    net.projection=nn.Sequential(nn.Linear(32,64),nn.ReLU(),nn.Linear(64,64))
    net.load_state_dict(state,strict=True)
    return net

def head_from_state(state):
    head=PhysicalHead.__new__(PhysicalHead);nn.Module.__init__(head)
    head.register_buffer('units',state['units'].detach().cpu().clone())
    head.register_buffer('log_base',state['log_base'].detach().cpu().clone())
    head.linear=nn.Linear(32,2)
    head.load_state_dict(state,strict=True)
    return head

def runtime_state(nets):
    modes={};requires={};grads={}
    for prefix,net in nets.items():
        modes.update({prefix+'.'+k:bool(v.training) for k,v in net.named_modules()})
        for k,p in net.named_parameters():
            name=prefix+'.'+k;requires[name]=bool(p.requires_grad)
            grads[name]=None if p.grad is None else p.grad.detach().cpu().clone()
    return {'module_training_modes':modes,'parameter_requires_grad':requires,'parameter_grads':grads}

def apply_runtime(nets,value):
    expected=runtime_state(nets)
    require(set(value)==set(expected) and all(set(value[k])==set(expected[k]) for k in expected),
            'Complete runtime modes/requires-grad/gradient identities')
    for prefix,net in nets.items():
        for k,module in net.named_modules():
            v=value['module_training_modes'][prefix+'.'+k]
            require(type(v) is bool,'Module training mode must be bool');module.training=v
        for k,p in net.named_parameters():
            name=prefix+'.'+k;flag=value['parameter_requires_grad'][name]
            require(type(flag) is bool,'Parameter requires_grad must be bool');p.requires_grad_(flag)
            g=value['parameter_grads'][name]
            require(g is None or (g.shape==p.shape and g.dtype==p.dtype and bool(torch.isfinite(g).all())),
                    'Saved gradient shape/dtype/finite')
            p.grad=None if g is None else g.detach().to(device=p.device,dtype=p.dtype).clone()

def validate_adam_state(value, named_groups, group_steps):
    require(set(value)=={'state','param_groups'},'Closed optimizer state')
    require(len(value['param_groups'])==len(named_groups),'Exact optimizer group count')
    seen=set()
    for group,names,step in zip(value['param_groups'],named_groups,group_steps):
        require(len(group['params'])==len(names),'Optimizer parameter count/order')
        require(group['lr']==.001 and group['weight_decay']==.0001
                and group['foreach'] is False and group['fused'] is False,
                'Inherited optimizer hyperparameters cannot change')
        require(tuple(group['betas'])==(.9,.999) and group['eps']==1e-8
                and group['amsgrad'] is False and group['maximize'] is False
                and group['capturable'] is False and group['differentiable'] is False,
                'Supported exact inherited AdamW options')
        for index,(_,parameter) in zip(group['params'],names):
            require(index not in seen,'Optimizer parameter alias');seen.add(index)
            if step==0:
                require(index not in value['state'],'Fresh encoder must have no optimizer moments at stage0')
                continue
            require(index in value['state'],'Missing retained optimizer moments')
            item=value['state'][index]
            require(set(item)=={'step','exp_avg','exp_avg_sq'},'Closed non-AMSGrad AdamW state')
            require(isinstance(item['step'],torch.Tensor) and item['step'].numel()==1
                    and bool(torch.isfinite(item['step'])) and float(item['step'])==step,
                    'Actual per-parameter AdamW step counter')
            for field in ('exp_avg','exp_avg_sq'):
                t=item[field]
                require(t.shape==parameter.shape and t.dtype==parameter.dtype and t.device==parameter.device
                        and bool(torch.isfinite(t).all()),'Optimizer moment shape/dtype/finite')
            require(bool((item['exp_avg_sq']>=0).all()),'Negative second moment')
    require(set(value['state'])<=seen,'Unknown optimizer parameter state')

class AdaptationSession:
    def __init__(self,parent_envelope,fit_x,fit_y,fit_ids,binding,arm,
                 engineering_kind='synthetic_fixture',engineering_update_limit=8,
                 device='cpu',admission=None):
        require(str(device) in ('cpu','cuda:0'),'Explicit supported device, no fallback')
        require(arm in ARMS,'Declared factorial arm')
        require(engineering_kind in ('synthetic_fixture','actual_FIT_zero_update','cuda_engineering','scientific_adaptation'),
                'Declared stage purpose')
        require(type(engineering_update_limit) is int and 0<=engineering_update_limit<=16,'Small engineering-only update budget')
        require(engineering_kind!='actual_FIT_zero_update' or engineering_update_limit==0,
                'Actual FIT admission allows zero updates only')
        require(set(binding)==BINDING_KEYS,'Closed source/input/parent binding')
        for k in ('proposal_sha256','source_sha256','FIT_features_sha256','FIT_targets_sha256',
                  'ordered_FIT_ids_sha256','parent_checkpoint_sha256','parent_complete_state_sha256'):
            v=binding[k];require(isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v),'Actual SHA256 format '+k)
        require(binding['proposal_sha256']==PROPOSAL_SHA256,'Exact original proposal identity')
        require(binding['source_sha256']==source_bundle_hash(),'Current proposed source bundle identity')
        if engineering_kind in ('cuda_engineering','scientific_adaptation'):
            max_updates,admission_sha=validate_admission(admission,engineering_kind,arm,str(device),binding,engineering_update_limit)
        else:
            require(str(device)=='cpu' and admission is None,'CPU engineering has no CUDA/admission alias')
            require(not torch.cuda.is_initialized(),'CPU engineering must not initialize CUDA')
            max_updates=engineering_update_limit;admission_sha=None
        validate_fields(fit_x)
        require(fit_x.dtype==torch.float64 and fit_x.device.type=='cpu','FIT feature CPU float64 coordinate contract')
        require(fit_y.dtype==torch.float64 and fit_y.device.type=='cpu' and fit_y.shape==(len(fit_x),2)
                and bool(torch.isfinite(fit_y).all() and (fit_y>0).all()),'Positive finite two-target FIT-only tensor')
        fit_ids=tuple(fit_ids)
        require(len(fit_ids)==len(fit_x) and len(set(fit_ids))==len(fit_ids)
                and ids_sha(fit_ids)==binding['ordered_FIT_ids_sha256'],'Exact ordered unique FIT IDs')
        if binding['scope']=='synthetic_engineering_only':
            require(engineering_kind in ('synthetic_fixture','cuda_engineering'),'Synthetic data cannot enter scientific stage')
            require(binding['scope']=='synthetic_engineering_only' and all(str(i).startswith('SYNTHETIC_') for i in fit_ids),
                    'Synthetic fixtures cannot alias actual FIT scopes or IDs')
        else:
            require(binding['scope'] in ('repeat_f0_inner','repeat_f1_inner','repeat_f2_inner') and len(fit_ids)==1468,
                    'Only exact signed1468FIT scope admitted')
        require(set(parent_envelope)==PARENT_KEYS and parent_envelope['schema']=='feature_stage_worker_complete_state_v1',
                'Closed exact legacy parent envelope')
        require(tree_hash(parent_envelope)==binding['parent_complete_state_sha256'],'Exact complete parent state digest')
        parent=parent_envelope['session']
        require(set(parent)==PARENT_SESSION_KEYS and parent['schema']=='feature_physical_head_complete_state_v1',
                'Exact legacy frozen physical head state')
        parent_arm,weight=ARMS[arm]
        require(parent['arm']==parent_arm and parent['step']==parent['backward_calls']==6000
                and parent['declared_head_ceiling']==20000,'Exact parent arm/head6000 terminal, no best rewind')
        require(parent_envelope['intent']['stage']=='head' and parent_envelope['intent']['arm']==parent_arm
                and parent_envelope['intent']['scope']==binding['scope'],'Exact parent intent stage/scope/arm')
        require(parent_envelope['study_binding']==binding['original_study_binding']
                and parent_envelope['scope_binding']==binding['original_scope_binding']
                and parent_envelope['source_hashes']==binding['parent_source_hashes'],'Original source/freeze/data binding')
        require(parent['binding']['scope']==binding['scope'] and parent['binding']['ordered_FIT_ids_sha256']==ids_sha(fit_ids)
                and parent['binding']['packet_sha256']==binding['FIT_features_sha256'],'Parent FIT engine binding')
        require(binding['original_scope_binding']['FIT_features_sha256']==binding['FIT_features_sha256']
                and binding['original_scope_binding']['FIT_targets_sha256']==binding['FIT_targets_sha256']
                and binding['original_scope_binding']['ordered_FIT_ids_sha256']==ids_sha(fit_ids),'Original packets and ID binding')
        require(parent['binding']['freeze_sha256']==binding['original_study_binding']['freeze_sha256']
                and parent['binding']['source_sha256']==binding['original_study_binding']['source_bundle_sha256'],
                'Exact parent original freeze/source')
        require(parent['fit_ids']==fit_ids and parent['fit_x_sha256']==tensor_hash(fit_x)
                and parent['fit_y_sha256']==tensor_hash(fit_y),'Parent exact FIT tensor contents and order')
        require(parent_envelope['ledger']['cumulative_updates']==parent_envelope['ledger']['cumulative_backward_calls']==6000,
                'Actual parent cumulative ledger')
        boundary=parent['ssl_boundary']
        require(boundary['endpoint']==6000 and boundary['arm']==parent_arm
                and boundary['binding']==parent['binding'] and boundary['seed']==parent['seed']
                and parent_envelope['intent']['seed']==parent['seed']
                and boundary['labels_used'] is False and boundary['inner_used'] is False
                and boundary['fit_x_sha256']==tensor_hash(fit_x)
                and boundary['model_sha256']==state_hash(parent['representation'])
                and parent['frozen_sha256']==state_hash(parent['representation']),
                'Exact fixed label-free SSL boundary and frozen terminal representation')
        require(parent['opt_config']=={'optimizer':'AdamW','lr':.001,'weight_decay':.0001,'clip':5.,
                'batch_size':128,'foreach':False,'fused':False},'No legacy optimizer recipe change')
        self.binding=copy.deepcopy(binding);self.arm=arm;self.lambda_weight=weight
        self.engineering_kind=engineering_kind;self.engineering_update_limit=engineering_update_limit
        self.device=str(device);self.max_updates=max_updates;self.admission_sha256=admission_sha
        if self.device=='cuda:0':
            require(torch.cuda.is_available(),'Admitted CUDA runtime unavailable; no CPU fallback')
            torch.cuda.set_device(0)
            require(torch.cuda.device_count()==len(parent['rng']['torch_cuda'])==1,'Exact parent-visible CUDA device count')
            require(torch.are_deterministic_algorithms_enabled()
                    and torch.backends.cuda.matmul.allow_tf32 is False
                    and torch.backends.cudnn.allow_tf32 is False
                    and torch.backends.cudnn.benchmark is False,
                    'Worker must apply fixed deterministic CUDA backend contract before construction')
        self.fit_x=fit_x.detach().clone().to(self.device);self.fit_y=fit_y.detach().clone().to(self.device);self.fit_ids=fit_ids
        self.fit_x_sha256=tensor_hash(self.fit_x);self.fit_y_sha256=tensor_hash(self.fit_y)
        self.rep=representation_from_state(parent['representation']);self.head=head_from_state(parent['head'])
        apply_runtime({'representation':self.rep,'head':self.head},parent_envelope['runtime_state'])
        require(all(not p.requires_grad and p.grad is None for p in self.rep.parameters()),'Parent SSL representation must actually be frozen')
        require(all(p.requires_grad for p in self.head.parameters()),'Parent head parameters active')
        self.reference=copy.deepcopy(self.rep).eval()
        for p in self.reference.parameters():p.requires_grad_(False);p.grad=None
        for p in self.rep.encoder.parameters():p.requires_grad_(True);p.grad=None
        for p in self.rep.projection.parameters():p.requires_grad_(False);p.grad=None
        self.rep.train();self.rep.projection.eval();self.head.train()
        # Verify parent moments against CPU parameter shapes before device movement.
        validate_adam_state(parent['optimizer'],[list(self.head.named_parameters())],[6000])
        self.rep.to(self.device);self.head.to(self.device);self.reference.to(self.device)
        self.head_parameter_names=['head.'+k for k,_ in self.head.named_parameters()]
        self.encoder_parameter_names=['representation.encoder.'+k for k,_ in self.rep.encoder.named_parameters()]
        head_named=list(self.head.named_parameters());encoder_named=list(self.rep.encoder.named_parameters())
        self.opt=torch.optim.AdamW(self.head.parameters(),lr=.001,weight_decay=.0001,foreach=False,fused=False)
        self.opt.load_state_dict(copy.deepcopy(parent['optimizer']))
        require(tree_hash(self.opt.state_dict())==tree_hash(parent['optimizer']),'Head optimizer moments/group restored exactly')
        group=copy.deepcopy(self.opt.param_groups[0]);group['params']=list(self.rep.encoder.parameters())
        # PyTorch disallows a named group alongside the exact old unnamed group.
        # Keep stable names in the explicit snapshot mapping, outside the groups.
        self.opt.add_param_group(group)
        self.parameters=list(self.head.parameters())+list(self.rep.encoder.parameters())
        require(sum(p.numel() for p in self.parameters)==24354,'Exact same adaptation active capacity')
        validate_adam_state(self.opt.state_dict(),[head_named,encoder_named],[6000,0])
        with torch.no_grad():
            # Fixed whole-FIT batch construction; no fitting of preprocessing.
            self.reference_cache=self.reference.encode(self.fit_x).detach().clone()
            mean=self.reference_cache.double().mean(0,keepdim=True)
            self.v0=(self.reference_cache.double()-mean).square().mean().detach()
        require(bool(torch.isfinite(self.v0)) and float(self.v0)>1e-12,'Collapsed reference cache is inadmissible')
        self.cuda_rng_archive=copy.deepcopy(parent['rng']['torch_cuda'])
        self.fixed_hashes=self._fixed_state_hashes()
        self.row_rng=torch.Generator(device='cpu');self.row_rng.set_state(parent['row_rng'])
        self.parent_provenance={'parent_checkpoint_sha256':binding['parent_checkpoint_sha256'],
            'parent_complete_state_sha256':binding['parent_complete_state_sha256'],
            'old_SSL_step':6000,'old_head_step':6000,'head_optimizer_sha256':tree_hash(parent['optimizer']),
            'parent_rng_sha256':tree_hash(parent['rng']),'parent_row_rng_sha256':tensor_hash(parent['row_rng']),
            'ssl_boundary':copy.deepcopy(boundary),'parent_seed':parent['seed']}
        self.step=0;self.backward_calls=0
        self.engineering_ledger={'synthetic_optimizer_updates':0,'synthetic_backward_calls':0,
            'actual_FIT_optimizer_updates':0,'actual_FIT_backward_calls':0,
            'CUDA_engineering_optimizer_updates':0,'CUDA_engineering_backward_calls':0,
            'research_optimizer_updates':0,'research_backward_calls':0}
        # All initialization/cache work occurs before final RNG restoration.
        restore_rng(parent['rng'],self.device)
        require(tree_hash(capture_rng(self.cuda_rng_archive,self.device))==tree_hash(parent['rng']),
                'Exact parent CPU/all-CUDA RNG restoration or CPU archive')
        self._assert_fixed()

    def _fixed_state_hashes(self):
        return {'preprocessor':state_hash(self.rep.preprocessor.state_dict()),
            'projection':state_hash(self.rep.projection.state_dict()),
            'head_buffers':tree_hash({'units':self.head.units,'log_base':self.head.log_base}),
            'reference':state_hash(self.reference.state_dict()),
            'reference_cache':tensor_hash(self.reference_cache),'v0':tensor_hash(self.v0),
            'archived_parent_CUDA_RNG':tree_hash(self.cuda_rng_archive)}

    def _assert_fixed(self):
        require(self._fixed_state_hashes()==self.fixed_hashes,'Fixed reference/cache/buffers mutated')
        require(not self.reference.training and not any(p.requires_grad or p.grad is not None for p in self.reference.parameters()),
                'Reference mode/flags/gradients immutable')
        require(not any(p.requires_grad or p.grad is not None for p in self.rep.projection.parameters()),'Projection must remain inactive')
        require(all(p.requires_grad for p in self.rep.encoder.parameters())
                and all(p.requires_grad for p in self.head.parameters()),'Exact active encoder/head flags')
        require(tensor_hash(self.fit_x)==self.fit_x_sha256 and tensor_hash(self.fit_y)==self.fit_y_sha256,'FIT bank mutated')
        require(not self.reference_cache.requires_grad and not self.v0.requires_grad,'Detached fixed cache and scale')

    def predict(self,x):
        self._assert_fixed();validate_fields(x)
        require(str(x.device)==self.device,'Prediction device must match session, no implicit fallback')
        return self.head(self.rep.encode(x))

    def update(self):
        require(self.engineering_kind!='actual_FIT_zero_update','Actual CPU FIT optimizer updates are not admitted')
        require(self.step<self.max_updates,'Fixed admitted update budget exhausted')
        self._assert_fixed()
        idx=torch.randperm(len(self.fit_x),generator=self.row_rng)[:min(128,len(self.fit_x))]
        active_idx=idx.to(self.device)
        self.rep.train();self.rep.projection.eval();self.head.train();self.opt.zero_grad(set_to_none=True)
        h=self.rep.encode(self.fit_x[active_idx]);prediction=self.head(h)
        risk=physical_loss(prediction,self.fit_y[active_idx],self.head.units)
        drift=functional_tether(h,self.reference_cache[active_idx],self.v0)
        loss=risk+self.lambda_weight*drift
        require(bool(torch.isfinite(loss)),'Finite adaptation objective')
        loss.backward()
        require(any(p.grad is not None for p in self.rep.encoder.parameters()),'Admitted supervision must reach encoder')
        require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in self.parameters),'Finite adaptation gradients')
        norm=torch.nn.utils.clip_grad_norm_(self.parameters,5.)
        self.opt.step();self.step+=1;self.backward_calls+=1
        if self.engineering_kind=='synthetic_fixture':
            self.engineering_ledger['synthetic_optimizer_updates']+=1;self.engineering_ledger['synthetic_backward_calls']+=1
        elif self.engineering_kind=='cuda_engineering':
            self.engineering_ledger['CUDA_engineering_optimizer_updates']+=1;self.engineering_ledger['CUDA_engineering_backward_calls']+=1
            if self.binding['scope']!='synthetic_engineering_only':
                self.engineering_ledger['actual_FIT_optimizer_updates']+=1;self.engineering_ledger['actual_FIT_backward_calls']+=1
        else:
            self.engineering_ledger['research_optimizer_updates']+=1;self.engineering_ledger['research_backward_calls']+=1
            self.engineering_ledger['actual_FIT_optimizer_updates']+=1;self.engineering_ledger['actual_FIT_backward_calls']+=1
        self._assert_fixed()
        validate_adam_state(self.opt.state_dict(),[list(self.head.named_parameters()),list(self.rep.encoder.named_parameters())],
                            [6000+self.step,self.step])
        return {'stage':'supervised_adaptation','engineering_only':self.engineering_kind!='scientific_adaptation',
            'purpose':self.engineering_kind,'step':self.step,
            'loss':float(loss.detach()),'physical_loss':float(risk.detach()),'tether':float(drift.detach()),
            'gradient_norm':float(norm),'batch_indices':idx.clone(),'batch_indices_sha256':tensor_hash(idx),
            'head_optimizer_step':6000+self.step,'encoder_optimizer_step':self.step,
            'active_parameter_count':sum(p.numel() for p in self.parameters)}

    def snapshot(self):
        self._assert_fixed()
        return cpu_tree({'schema':STATE_SCHEMA,
            'binding':self.binding,'arm':self.arm,'lambda_weight':self.lambda_weight,
            'engineering_kind':self.engineering_kind,'engineering_update_limit':self.engineering_update_limit,
            'step':self.step,'backward_calls':self.backward_calls,'engineering_ledger':self.engineering_ledger,
            'parent_provenance':self.parent_provenance,'fit_x_sha256':self.fit_x_sha256,
            'fit_y_sha256':self.fit_y_sha256,'fit_ids':self.fit_ids,
            'head_parameter_names':self.head_parameter_names,'encoder_parameter_names':self.encoder_parameter_names,
            'model':self.rep.state_dict(),'head':self.head.state_dict(),'reference':self.reference.state_dict(),
            'reference_cache':self.reference_cache,'v0':self.v0,'fixed_hashes':self.fixed_hashes,
            'optimizer':self.opt.state_dict(),'row_rng':self.row_rng.get_state(),
            'rng':capture_rng(self.cuda_rng_archive,self.device),
            'parent_cuda_rng_archive':self.cuda_rng_archive,
            'device':self.device,'max_updates':self.max_updates,'admission_sha256':self.admission_sha256,
            'runtime_state':runtime_state({'representation':self.rep,'head':self.head,'reference':self.reference}),
            'runtime_contract':{'device':self.device,'cuda_rng':('archived_bytes_not_restored_to_CUDA' if self.device=='cpu' else 'all_visible_CUDA_RNG_restored'),
                'torch_version':torch.__version__,'numpy_version':np.__version__,'threads':torch.get_num_threads(),
                'interop_threads':torch.get_num_interop_threads(),
                'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
                'CUDA_runtime_version':torch.version.cuda,
                'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
                'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
                'cudnn_benchmark':torch.backends.cudnn.benchmark,
                'cudnn_deterministic':torch.backends.cudnn.deterministic}})

    def restore(self,state):
        require(set(state)==SNAPSHOT_KEYS and state['schema']==STATE_SCHEMA,
                'Closed complete adaptation state')
        for k in ('binding','arm','lambda_weight','engineering_kind','engineering_update_limit',
                  'parent_provenance','fit_x_sha256','fit_y_sha256','fit_ids','head_parameter_names',
                  'encoder_parameter_names','fixed_hashes','device','max_updates','admission_sha256'):
            require(state[k]==getattr(self,k),'Adaptation identity/config/reference changed: '+k)
        require(state['runtime_contract']==self.snapshot()['runtime_contract'],'Same CPU runtime contract required')
        step=state['step']
        require(type(step) is int and 0<=step<=self.max_updates and state['backward_calls']==step,
                'Actual engineering clocks')
        expected={k:0 for k in self.engineering_ledger}
        if self.engineering_kind=='synthetic_fixture':
            expected['synthetic_optimizer_updates']=expected['synthetic_backward_calls']=step
        elif self.engineering_kind=='cuda_engineering':
            expected['CUDA_engineering_optimizer_updates']=expected['CUDA_engineering_backward_calls']=step
            if self.binding['scope']!='synthetic_engineering_only':expected['actual_FIT_optimizer_updates']=expected['actual_FIT_backward_calls']=step
        elif self.engineering_kind=='scientific_adaptation':
            expected['research_optimizer_updates']=expected['research_backward_calls']=step
            expected['actual_FIT_optimizer_updates']=expected['actual_FIT_backward_calls']=step
        require(state['engineering_ledger']==expected,
            'Engineering ledger cannot alias research')
        require(state_hash(state['reference'])==self.fixed_hashes['reference']
                and tensor_hash(state['reference_cache'])==self.fixed_hashes['reference_cache']
                and tensor_hash(state['v0'])==self.fixed_hashes['v0'],'Immutable reference/cache restoration identity')
        require(tree_hash(state['parent_cuda_rng_archive'])==self.fixed_hashes['archived_parent_CUDA_RNG'],
                'Original parent CUDA RNG archive is immutable')
        if self.device=='cpu':require(tree_hash(state['rng']['torch_cuda'])==self.fixed_hashes['archived_parent_CUDA_RNG'],
                'Archived CUDA RNG bytes cannot change in a CPU stage')
        # Saved snapshots are CPU-canonical, so validate against CPU parameter shapes.
        head_cpu=[(k,p.detach().cpu()) for k,p in self.head.named_parameters()]
        encoder_cpu=[(k,p.detach().cpu()) for k,p in self.rep.encoder.named_parameters()]
        validate_adam_state(state['optimizer'],[head_cpu,encoder_cpu],
                            [6000+step,step])
        self.rep.load_state_dict(state['model'],strict=True);self.head.load_state_dict(state['head'],strict=True)
        self.reference.load_state_dict(state['reference'],strict=True)
        self.reference_cache=state['reference_cache'].detach().clone().to(self.device);self.v0=state['v0'].detach().clone().to(self.device)
        self.opt.load_state_dict(copy.deepcopy(state['optimizer']))
        require(tree_hash(self.opt.state_dict())==tree_hash(state['optimizer']),'Full optimizer restoration exact')
        apply_runtime({'representation':self.rep,'head':self.head,'reference':self.reference},state['runtime_state'])
        self.row_rng.set_state(state['row_rng']);self.cuda_rng_archive=copy.deepcopy(state['parent_cuda_rng_archive'])
        self.step=step;self.backward_calls=state['backward_calls'];self.engineering_ledger=copy.deepcopy(state['engineering_ledger'])
        restore_rng(state['rng'],self.device);self._assert_fixed()
        require(tree_hash(self.snapshot())==tree_hash(state),'Complete adaptation snapshot restored exactly')
