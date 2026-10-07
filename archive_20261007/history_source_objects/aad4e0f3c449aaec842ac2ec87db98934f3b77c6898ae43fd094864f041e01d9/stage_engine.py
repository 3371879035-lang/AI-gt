"""Source primitives for two separately admitted FIT-only stages.

No worker/controller/file/data loader or query metric is implemented here.
Pretrainer cannot accept target tensors. Head stage must wait for the fixed
unlabeled endpoint. Cold plain/random controls skip SSL by declared protocol.
"""
from __future__ import annotations
import copy
import hashlib
import random
import numpy as np
import torch
from feature_model import (FeatureRepresentation, PhysicalHead, apply_corruption,
    corruption_plan, physical_loss, scarf_loss, state_hash, tensor_hash)

OPT_CONFIG = {'optimizer':'AdamW','lr':.001,'weight_decay':.0001,
              'clip':5.,'batch_size':128,'foreach':False,'fused':False}
ARMS = ('scratch_mae','random_frozen','identity_ssl_frozen','marginal_ssl_frozen')


def tree_hash(value):
    h = hashlib.sha256()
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


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
        torch_cpu=torch.get_rng_state().clone(),
        torch_cuda=[v.clone() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else [])


def restore_rng(rng):
    random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch_cpu'])
    if rng['torch_cuda']:
        if not torch.cuda.is_initialized(): raise ValueError('CUDA resume environment missing')
        if len(rng['torch_cuda']) != torch.cuda.device_count(): raise ValueError('CUDA RNG device-count mismatch')
        torch.cuda.set_rng_state_all(rng['torch_cuda'])


def check_binding(binding, fit_x, fit_ids):
    if set(binding) != {'freeze_sha256','source_sha256','packet_sha256','scope','ordered_FIT_ids_sha256'}:
        raise ValueError('Exact source/freeze/packet/ID scope binding required')
    for k in ('freeze_sha256','source_sha256','packet_sha256','ordered_FIT_ids_sha256'):
        v = binding[k]
        if not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v):
            raise ValueError('Binding must contain actual SHA256')
    if binding['scope'] not in ('repeat_f0_inner','repeat_f1_inner','repeat_f2_inner','synthetic_engineering_only'):
        raise ValueError('Unadmitted scope')
    if len(fit_ids) != len(fit_x) or len(set(fit_ids)) != len(fit_ids):
        raise ValueError('Unique ordered FIT identities required')
    actual=hashlib.sha256('\n'.join(map(str,fit_ids)).encode('utf-8')).hexdigest()
    if actual != binding['ordered_FIT_ids_sha256']: raise ValueError('Actual ordered FIT ID hash mismatch')
    if binding['scope'] != 'synthetic_engineering_only' and len(fit_ids) != 1468:
        raise ValueError('This proposal only admits the exact 1468 FIT protocol')


def fresh_representation(fit_x, seed):
    torch.manual_seed(int(seed))
    return FeatureRepresentation(fit_x)


def optimizer(parameters):
    return torch.optim.AdamW(parameters,lr=OPT_CONFIG['lr'],weight_decay=OPT_CONFIG['weight_decay'],
                             foreach=False,fused=False)


def update_checked(opt, parameters, loss):
    if not bool(torch.isfinite(loss)): raise ValueError('Nonfinite stage FIT loss')
    loss.backward()
    parameters=list(parameters)
    if not any(p.grad is not None for p in parameters): raise ValueError('No active gradient')
    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in parameters):
        raise ValueError('Nonfinite stage gradient')
    norm = torch.nn.utils.clip_grad_norm_(parameters, OPT_CONFIG['clip'])
    opt.step()
    return float(norm)


class UnlabeledPretrainer:
    def __init__(self, fit_x, fit_ids, binding, arm, seed, declared_ssl_updates=6000):
        check_binding(binding,fit_x,fit_ids)
        if arm not in ('identity_ssl_frozen','marginal_ssl_frozen'): raise ValueError('Declared SSL arm')
        if declared_ssl_updates != 6000 and binding['scope'] != 'synthetic_engineering_only':
            raise ValueError('Scientific SSL endpoint is fixed before inner observation')
        self.binding=dict(binding); self.arm=arm; self.seed=int(seed)
        self.declared_ssl_updates=int(declared_ssl_updates); self.fit_x=fit_x.detach().clone()
        self.fit_ids=tuple(fit_ids); self.fit_x_sha256=tensor_hash(self.fit_x)
        self.net=fresh_representation(self.fit_x,self.seed).to(fit_x.device)
        self.opt=optimizer(self.net.parameters()); self.step=0; self.backward_calls=0
        self.row_rng=torch.Generator(device='cpu').manual_seed(self.seed+100)
        self.corrupt_rng=torch.Generator(device='cpu').manual_seed(self.seed+200)

    def update(self):
        if self.step >= self.declared_ssl_updates: raise ValueError('SSL budget exhausted')
        if tensor_hash(self.fit_x)!=self.fit_x_sha256: raise ValueError('Frozen FIT bank mutated')
        idx=torch.randperm(len(self.fit_x),generator=self.row_rng)[:min(128,len(self.fit_x))]
        pair_ids=[self.fit_ids[int(i)] for i in idx]
        if len(set(pair_ids))!=len(pair_ids): raise ValueError('Repeated anchor ID in InfoNCE batch')
        x=self.fit_x[idx.to(self.fit_x.device)]
        mask,donor=corruption_plan(len(x),len(self.fit_x),self.corrupt_rng)
        # Plans are drawn in both arms to keep CPU corruption RNG accounting paired.
        corrupt=apply_corruption(x,self.fit_x,mask,donor) if self.arm=='marginal_ssl_frozen' else x
        self.net.train();self.opt.zero_grad(set_to_none=True)
        loss=scarf_loss(self.net.project(x),self.net.project(corrupt))
        grad=update_checked(self.opt,self.net.parameters(),loss)
        self.step+=1;self.backward_calls+=1
        return dict(stage='feature_only_SSL',step=self.step,loss=float(loss.detach()),
            gradient_norm=grad,anchor_IDs_sha256=hashlib.sha256('\n'.join(map(str,pair_ids)).encode()).hexdigest(),
            batch_indices_sha256=tensor_hash(idx),corruption_mask_sha256=tensor_hash(mask),
            donor_indices_sha256=tensor_hash(donor),targets_accessed=False,
            selected_mask_fields_each_row=13,
            actually_changed_value_fraction=float((corrupt!=x).double().mean()))

    def snapshot(self):
        return copy.deepcopy(dict(schema='feature_only_SSL_complete_state_v1',binding=self.binding,
            arm=self.arm,seed=self.seed,declared_ssl_updates=self.declared_ssl_updates,
            step=self.step,backward_calls=self.backward_calls,fit_x_sha256=self.fit_x_sha256,
            fit_ids=self.fit_ids,model=self.net.state_dict(),optimizer=self.opt.state_dict(),
            row_rng=self.row_rng.get_state(),corrupt_rng=self.corrupt_rng.get_state(),rng=capture_rng(),
            opt_config=OPT_CONFIG))

    def restore(self, state):
        if state['schema']!='feature_only_SSL_complete_state_v1' or state['binding']!=self.binding:
            raise ValueError('SSL same-freeze/source/scope only')
        for k in ('arm','seed','declared_ssl_updates','fit_x_sha256','fit_ids'):
            if state[k]!=getattr(self,k):raise ValueError('SSL state provenance changed: '+k)
        if state['opt_config']!=OPT_CONFIG or not 0<=state['step']<=self.declared_ssl_updates:
            raise ValueError('SSL config/budget changed')
        if state['backward_calls']!=state['step']:raise ValueError('Actual SSL update ledger mismatch')
        self.net.load_state_dict(state['model']);self.opt.load_state_dict(state['optimizer'])
        self.step=state['step'];self.backward_calls=state['backward_calls']
        self.row_rng.set_state(state['row_rng']);self.corrupt_rng.set_state(state['corrupt_rng']);restore_rng(state['rng'])

    def release_frozen_representation(self):
        if self.step!=self.declared_ssl_updates: raise ValueError('No early SSL checkpoint selection')
        self.net.eval()
        for p in self.net.parameters(): p.requires_grad_(False);p.grad=None
        return copy.deepcopy(self.net),dict(endpoint=self.step,arm=self.arm,binding=self.binding,
            seed=self.seed,fit_x_sha256=self.fit_x_sha256,model_sha256=state_hash(self.net.state_dict()),
            complete_state_sha256=tree_hash(self.snapshot()),labels_used=False,inner_used=False)


class SupervisedSession:
    def __init__(self, fit_x, fit_y, fit_ids, binding, arm, seed, representation=None, ssl_boundary=None,
                 declared_head_ceiling=20000):
        check_binding(binding,fit_x,fit_ids)
        if arm not in ARMS: raise ValueError('Declared head arm')
        if declared_head_ceiling!=20000 and binding['scope']!='synthetic_engineering_only':raise ValueError('Fixed head ceiling')
        self.binding=dict(binding);self.arm=arm;self.seed=int(seed);self.fit_ids=tuple(fit_ids)
        self.fit_x=fit_x.detach().clone();self.fit_y=fit_y.detach().clone()
        if len(fit_y)!=len(fit_x):raise ValueError('Actual FIT target order')
        self.fit_x_sha256=tensor_hash(self.fit_x);self.fit_y_sha256=tensor_hash(self.fit_y)
        self.declared_head_ceiling=int(declared_head_ceiling)
        self.frozen=arm!='scratch_mae';self.ssl_boundary=copy.deepcopy(ssl_boundary)
        if arm in ('identity_ssl_frozen','marginal_ssl_frozen'):
            if representation is None or not ssl_boundary or ssl_boundary['labels_used'] or ssl_boundary['inner_used']:
                raise ValueError('Actual label-free fixed SSL boundary required')
            if (ssl_boundary['arm']!=arm or ssl_boundary['binding']!=self.binding or
                ssl_boundary['seed']!=self.seed or ssl_boundary['fit_x_sha256']!=self.fit_x_sha256):
                raise ValueError('SSL arm/source/scope/seed/FIT bank mismatch')
            expected=6000 if binding['scope']!='synthetic_engineering_only' else ssl_boundary['endpoint']
            if ssl_boundary['endpoint']!=expected or ssl_boundary['model_sha256']!=state_hash(representation.state_dict()):
                raise ValueError('Frozen SSL representation identity')
            self.rep=copy.deepcopy(representation).to(fit_x.device)
        else:
            if representation is not None or ssl_boundary is not None:raise ValueError('Cold control cannot import SSL/legacy state')
            self.rep=fresh_representation(self.fit_x,self.seed).to(fit_x.device)
        for p in self.rep.encoder.parameters(): p.requires_grad_(not self.frozen);p.grad=None
        for p in self.rep.projection.parameters():p.requires_grad_(False);p.grad=None
        self.rep.train(not self.frozen)
        self.frozen_sha256=state_hash(self.rep.state_dict()) if self.frozen else None
        # Explicit stage-specific initialization decouples head setup from SSL RNG consumption.
        torch.manual_seed(self.seed+300)
        self.head=PhysicalHead(fit_y).to(fit_x.device)
        self.parameters=list(self.head.parameters())+(list(self.rep.encoder.parameters()) if not self.frozen else [])
        self.opt=optimizer(self.parameters);self.step=0;self.backward_calls=0
        self.row_rng=torch.Generator(device='cpu').manual_seed(self.seed+400)

    def predict(self, x):
        if self.frozen and (self.rep.training or state_hash(self.rep.state_dict())!=self.frozen_sha256):
            raise ValueError('Frozen representation mode/state changed')
        if self.frozen:
            with torch.no_grad(): features=self.rep.encode(x)
        else:features=self.rep.encode(x)
        return self.head(features)

    def update(self):
        if self.step>=self.declared_head_ceiling:raise ValueError('Head budget exhausted')
        if tensor_hash(self.fit_x)!=self.fit_x_sha256 or tensor_hash(self.fit_y)!=self.fit_y_sha256:
            raise ValueError('Frozen FIT tensors changed')
        idx=torch.randperm(len(self.fit_x),generator=self.row_rng)[:min(128,len(self.fit_x))].to(self.fit_x.device)
        self.head.train();self.rep.train(not self.frozen);self.opt.zero_grad(set_to_none=True)
        loss=physical_loss(self.predict(self.fit_x[idx]),self.fit_y[idx],self.head.units)
        grad=update_checked(self.opt,self.parameters,loss)
        self.step+=1;self.backward_calls+=1
        if self.frozen and any(p.grad is not None for p in self.rep.parameters()):raise ValueError('Label gradient reached frozen representation')
        if self.frozen and state_hash(self.rep.state_dict())!=self.frozen_sha256:raise ValueError('Frozen state moved after head update')
        return dict(stage='physical_FIT_head',step=self.step,loss=float(loss.detach()),gradient_norm=grad,
            batch_indices_sha256=tensor_hash(idx),representation_frozen=self.frozen,
            active_parameter_count=sum(p.numel() for p in self.parameters))

    def snapshot(self):
        return copy.deepcopy(dict(schema='feature_physical_head_complete_state_v1',binding=self.binding,
            arm=self.arm,seed=self.seed,declared_head_ceiling=self.declared_head_ceiling,
            step=self.step,backward_calls=self.backward_calls,fit_x_sha256=self.fit_x_sha256,
            fit_y_sha256=self.fit_y_sha256,fit_ids=self.fit_ids,ssl_boundary=self.ssl_boundary,
            frozen_sha256=self.frozen_sha256,representation=self.rep.state_dict(),head=self.head.state_dict(),
            optimizer=self.opt.state_dict(),row_rng=self.row_rng.get_state(),rng=capture_rng(),opt_config=OPT_CONFIG))

    def restore(self,state):
        if state['schema']!='feature_physical_head_complete_state_v1' or state['binding']!=self.binding:
            raise ValueError('Head same-freeze/source/scope only')
        for k in ('arm','seed','declared_head_ceiling','fit_x_sha256','fit_y_sha256','fit_ids','ssl_boundary','frozen_sha256'):
            if state[k]!=getattr(self,k):raise ValueError('Head state provenance changed: '+k)
        if state['opt_config']!=OPT_CONFIG or not 0<=state['step']<=self.declared_head_ceiling:
            raise ValueError('Head config/budget changed')
        if state['backward_calls']!=state['step']:raise ValueError('Actual head update ledger mismatch')
        self.rep.load_state_dict(state['representation']);self.head.load_state_dict(state['head']);self.opt.load_state_dict(state['optimizer'])
        self.step=state['step'];self.backward_calls=state['backward_calls']
        self.row_rng.set_state(state['row_rng']);restore_rng(state['rng'])
        self.rep.train(not self.frozen)
        if self.frozen and state_hash(self.rep.state_dict())!=self.frozen_sha256:raise ValueError('Restored frozen representation changed')
