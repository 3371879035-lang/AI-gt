"""SOURCE ONLY exact source-bound median-HEAD directional algebra.

No data/checkpoint readers or torch.func.jvp calls. Architecture objects and
state are explicit. Golden directions remain immutable D1 SHA-sign rank32.
"""
import ast
import hashlib
import inspect
import math
import pathlib
import threading
import types
import torch
from torch.func import functional_call

from source_factory_parallel import bound_source

ALLOWED_SOURCES={'canonical_distribution','pool_distribution'}
GOLDEN_VIEW_SHA='7515ce6114b2161cc2d068d764ce07fe4a58fe11db0002cadf17b8d2d203083b'
GOLDEN_LOADER_SHA='d92224a65117b318b5eed12086d2cf91c5e9c3308cc53b8f071e4feadc393d0c'


def frozen_input_class(golden_source):
    path=pathlib.Path(golden_source).parent/'actual_loader.py';raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=GOLDEN_LOADER_SHA:raise ValueError('immutable original input transform source')
    # Compile only this pure class; never import/execute actual_loader/storage.
    node=next(v for v in ast.parse(raw).body if isinstance(v,ast.ClassDef) and v.name=='FrozenInputTransform')
    scope={'torch':torch};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
    return scope['FrozenInputTransform']


def code_identity(code):
    return (code.co_code,code.co_names,code.co_varnames,code.co_freevars,
            tuple(code_identity(v) if isinstance(v,types.CodeType) else v for v in code.co_consts))


def validate_forward(actual,expected):
    a=getattr(actual,'__func__',actual);b=getattr(expected,'__func__',expected)
    if code_identity(a.__code__)!=code_identity(b.__code__):raise TypeError('source-bound forward code mismatch')
    ac=inspect.getclosurevars(a);bc=inspect.getclosurevars(b)
    if set(ac.nonlocals)!=set(bc.nonlocals):raise TypeError('source-bound closure mismatch')
    for n,v in ac.nonlocals.items():
        e=bc.nonlocals[n]
        if isinstance(v,types.ModuleType):
            if v is not e:raise TypeError('source-bound module closure mismatch')
        elif v!=e:raise TypeError('source-bound architecture closure mismatch')
    for n,e in bc.globals.items():
        if isinstance(e,types.ModuleType) and ac.globals.get(n) is not e:raise TypeError('source-bound global module mismatch')


class AnalyticGeometry:
    def __init__(self,view,recipes,source_ids,golden_source,golden_sha=GOLDEN_VIEW_SHA):
        source_bytes=pathlib.Path(golden_source).read_bytes()
        if golden_sha!=GOLDEN_VIEW_SHA or hashlib.sha256(source_bytes).hexdigest()!=golden_sha:raise ValueError('immutable golden HEAD direction source')
        golden=types.ModuleType('_analytic_golden_direction');exec(compile(source_bytes,str(golden_source),'exec'),golden.__dict__)
        self.direction=golden.direction;self.view=view;self.recipes=[[None]*19 for _ in range(3)];self.modules={};self.directions={};self.input_specs={}
        self.member_locks={(b,o):threading.RLock() for b in range(3) for o in range(19)}
        self.round_lock=threading.RLock()
        input_class=frozen_input_class(golden_source)
        all_modules=[];all_parameters=[]
        for b in range(3):
            for o in range(19):
                sid=source_ids[b][o]
                if sid not in ALLOWED_SOURCES:raise TypeError('unknown architecture source ID; no fallback')
                if sid not in self.modules:
                    src,digest=bound_source(sid);m=types.ModuleType('_analytic_bound_'+sid);exec(compile(src,'<analytic-bound-source>','exec'),m.__dict__)
                    self.modules[sid]=(m,digest)
                m,_=self.modules[sid];p=m.validate_recipe(recipes[b][o]);self.recipes[b][o]=p
                if p['target_scope']!='time' or not p['input_features']:raise TypeError('explicit Time-only feature recipe')
                expert=view.experts[b][o]
                dtype=next(expert.parameters()).dtype
                if dtype not in (torch.float32,torch.float64):raise TypeError('float32/float64 original dtype only')
                # Reference factory validates architecture/code only; preserve
                # caller RNG state and never read a checkpoint or target.
                import numpy as np
                rng=torch.random.get_rng_state()
                try:expected=m._model(len(p['input_features']),np.ones((2,2)),[1],p,0).to(dtype=dtype).eval()
                finally:torch.random.set_rng_state(rng)
                if type(expert).__name__!='DistributionNet':raise TypeError('unknown physical architecture')
                if expert.auxiliary!=(p['mode']=='auxiliary_quantiles'):raise TypeError('original median/auxiliary mode')
                am=dict(expert.named_modules());em=dict(expected.named_modules())
                if set(am)!=set(em):raise TypeError('exact recursive module names')
                for name,module in am.items():
                    reference=em[name]
                    if type(module).__name__!=type(reference).__name__ or module.training:raise TypeError('exact eval module type')
                    if type(reference).__module__.startswith('torch.') and type(module) is not type(reference):raise TypeError('exact torch module class')
                    validate_forward(module.forward,reference.forward)
                    if isinstance(reference,torch.nn.GELU) and module.approximate!=reference.approximate:raise TypeError('original GELU approximation')
                validate_forward(expert.forward,expected.forward)
                validate_forward(expert.backbone.forward,expected.backbone.forward)
                validate_forward(expert.median_head.forward,expected.median_head.forward)
                actual_state={**dict(expert.named_parameters()),**dict(expert.named_buffers())}
                expected_state={**dict(expected.named_parameters()),**dict(expected.named_buffers())}
                frozen={**view.frozen[b][o],**view.buffers[b][o]}
                if set(actual_state)!=set(expected_state) or set(frozen)!=set(expected_state):raise TypeError('exact source architecture tensor names')
                if any(actual_state[n].shape!=expected_state[n].shape or frozen[n].shape!=expected_state[n].shape or frozen[n].dtype!=dtype for n in frozen):raise TypeError('exact source architecture shape/dtype')
                if set(view.buffers[b][o])!={'log_center'} or view.buffers[b][o]['log_center'].shape!=(1,):raise TypeError('single original Time center buffer')
                if p['backbone']=='mlp' and type(expert.median_head) is not torch.nn.Linear:raise TypeError('exact Linear median HEAD')
                if p['backbone']=='additive' and type(expert.median_head).__name__!='AdditiveHead':raise TypeError('exact AdditiveHead median HEAD')
                head={n:t for n,t in view.frozen[b][o].items() if n.startswith('median_head.')}
                if set(head)!={'median_head.weight','median_head.bias'}:raise TypeError('HEAD weight and bias whitelist')
                transform=None if view.input_transforms is None else view.input_transforms[b][o]
                if transform is None:self.input_specs[(b,o)]=None
                else:
                    validate_forward(transform.__call__,input_class.__call__)
                    columns=list(transform.columns);center=transform.center.detach().clone();scale=transform.scale.detach().clone()
                    if len(columns)!=len(p['input_features']) or len(set(columns))!=len(columns) or any(type(i) is not int or i<0 for i in columns):raise TypeError('pure input column schema')
                    if transform.dtype!=dtype or center.shape!=(len(columns),) or scale.shape!=center.shape or not torch.isfinite(center).all() or not torch.isfinite(scale).all() or (scale<=0).any():raise TypeError('original pure input tensor schema')
                    self.input_specs[(b,o)]=(columns,center,scale,dtype)
                self.directions[(b,o)]=[{n:self.direction(o,n,t,d) for n,t in head.items()} for d in range(32)]
                all_modules.extend(id(v) for v in expert.modules())
                all_parameters.extend(id(v) for v in expert.parameters())
        if len(all_modules)!=len(set(all_modules)) or len(all_parameters)!=len(set(all_parameters)):raise TypeError('thread members must have exclusive module/parameter ownership')

    def member_geometry(self,theta,x,b,o):
        lock=self.member_locks[(b,o)]
        if not lock.acquire(blocking=False):raise RuntimeError('exclusive analytical member already running')
        try:return self._member_geometry(theta,x,b,o)
        finally:lock.release()

    def _member_geometry(self,theta,x,b,o):
        expert=self.view.experts[b][o];frozen=self.view.frozen[b][o];buffers=self.view.buffers[b][o]
        p={**frozen,**{n:theta[f'{b}/{o}/{n}'] for n in frozen if n.startswith('backbone.')}}
        spec=self.input_specs[(b,o)]
        if x.device.type!='cpu':raise TypeError('CPU source gate only')
        inputs=x if spec is None else ((x[:,spec[0]].to(torch.float64)-spec[1])/spec[2]).to(spec[3])
        body={n[len('backbone.'):]:t for n,t in p.items() if n.startswith('backbone.')}
        body_buffers={n[len('backbone.'):]:t for n,t in buffers.items() if n.startswith('backbone.')}
        h=functional_call(expert.backbone,(body,body_buffers),(inputs,),strict=True)
        head={n[len('median_head.'):]:t for n,t in p.items() if n.startswith('median_head.')}
        log_median=buffers['log_center']+functional_call(expert.median_head,(head,{}),(h,),strict=True)
        value=torch.exp(torch.clamp(log_median,-25.,25.))[:,0]
        # torch clamp forward AD passes the tangent at BOTH exact bounds;
        # comparisons contribute no BODY derivative to the original mixed AD.
        active=((log_median>=-25.) & (log_median<=25.))[:,0]
        recipe=self.recipes[b][o];channels=len(recipe['input_features'])+len(recipe['pair_names'] or [])
        raw=[]
        for direction in self.directions[(b,o)]:
            dw=direction['median_head.weight'];db=direction['median_head.bias']
            if recipe['backbone']=='mlp':
                tangent=(h@dw.T+db)[:,0]
            else:
                tangent=(torch.einsum('bfh,fho->bo',h,dw)/math.sqrt(channels)+db)[:,0]
            tangent=torch.where(active,tangent,torch.zeros_like(tangent))
            raw.append(value*tangent)
        return value.to(torch.float64),torch.stack(raw,1).to(torch.float64)

    def components(self,theta,x):
        if not self.round_lock.acquire(blocking=False):raise RuntimeError('exclusive analytical round already running')
        try:return self._components(theta,x)
        finally:self.round_lock.release()

    def _components(self,theta,x):
        if set(theta)!=set(self.view.body_keys):raise ValueError('mutable BODY whitelist')
        fixed=self.view.fixed_time(x);anchors=[];responses=[]
        for b in range(3):
            anchor=fixed[:,b].to(torch.float64);raw=torch.zeros((len(x),32),dtype=torch.float64,device=x.device)
            for o in range(19):
                value,tangent=self.member_geometry(theta,x,b,o);coefficient=self.view.coefficients[b,o].to(torch.float64)
                anchor=anchor+coefficient*value;raw=raw+coefficient*tangent
            anchors.append(anchor);responses.append(raw)
        return torch.stack(anchors,1),torch.stack(responses,1)

    def view_geometry(self,theta,x):
        norm=self.view.normalization
        if norm is None:raise ValueError('fixed normalization required')
        a,r=self.components(theta,x)
        return a.mean(1),(norm['mean_time']*r/norm['rms']/3).reshape(len(x),96)

    def member_vjp(self,theta,x,b,o,wa,wd):
        lock=self.member_locks[(b,o)]
        if not lock.acquire(blocking=False):raise RuntimeError('exclusive analytical member already running')
        try:return self._member_vjp(theta,x,b,o,wa,wd)
        finally:lock.release()

    def _member_vjp(self,theta,x,b,o,wa,wd):
        if self.view.normalization is None:raise ValueError('fixed normalization required')
        norm=self.view.normalization;value,raw=self.member_geometry(theta,x,b,o);coefficient=self.view.coefficients[b,o].to(torch.float64)
        scalar=(wa*coefficient*value/3).sum()+(wd.reshape(len(x),3,32)[:,b]*norm['mean_time']*coefficient*raw/norm['rms'][b]/3).sum()
        keys=[f'{b}/{o}/{n}' for n in self.view.frozen[b][o] if n.startswith('backbone.')]
        grads=torch.autograd.grad(scalar,[theta[n] for n in keys],allow_unused=True)
        return {n:torch.zeros_like(theta[n]) if g is None else g for n,g in zip(keys,grads)}

    def geometry_vjp(self,theta,x,wa,wd):
        if not self.round_lock.acquire(blocking=False):raise RuntimeError('exclusive analytical round already running')
        try:return self._geometry_vjp(theta,x,wa,wd)
        finally:self.round_lock.release()

    def _geometry_vjp(self,theta,x,wa,wd):
        result={n:torch.zeros_like(t) for n,t in theta.items()}
        for b in range(3):
            for o in range(19):
                for n,g in self.member_vjp(theta,x,b,o,wa,wd).items():result[n]=result[n]+g
        return result
