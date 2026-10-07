"""Matched Product mechanisms: output link or port-conditioned pressure response."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'structural_dream_20260927_r03_confirm/distribution.py'
# Read the recorded exact source digest from the immutable delivery manifest.
MANIFEST=HERE.parent/'structural_dream_20260927_r03_submission/MANIFEST.json'
manifest=json.loads(MANIFEST.read_text(encoding='utf-8'))
MAIN=manifest['recipe']
SOURCE_SHA=manifest['hashes'][str(SOURCE.relative_to(HERE.parents[1]) if not str(SOURCE).startswith(str(HERE.parents[1]/'_stage')) else Path('work')/SOURCE.relative_to(HERE.parents[1]/'_stage'))]

def private_parent():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=SOURCE_SHA:raise ValueError('Parent source changed')
    s=importlib.util.spec_from_file_location('_private_r16_parent',SOURCE)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def validate_recipe(recipe):
    allowed={'family','mechanism','main_recipe','target_scope'}
    if not isinstance(recipe,dict) or set(recipe)-allowed:raise ValueError('Unknown recipe fields')
    p=copy.deepcopy(dict(family='conditional_product',mechanism='control',main_recipe=MAIN,target_scope='time'))
    p.update(copy.deepcopy(recipe))
    if p['family']!='conditional_product' or p['target_scope']!='time':raise ValueError('Time-only conditional Product required')
    if p['mechanism'] not in ('control','softplus','spout_offset','spout_channels'):raise ValueError('Unknown mechanism')
    if p['main_recipe']!=MAIN:raise ValueError('Exact Product recipe required')
    return p

def softplus_link(z,median):
    import torch
    return median*torch.nn.functional.softplus(2*math.log(2)*z.clamp(-25.,25.))/math.log(2)

def group_gate(raw,category,frequency,known_values=(1.,2.)):
    import torch
    known=torch.zeros_like(raw,dtype=torch.bool)
    for value in known_values:known|=(raw-float(value)).abs()<1e-4
    return torch.where(known,((raw-float(category)).abs()<1e-4).to(raw.dtype)-frequency,torch.zeros_like(raw))

def wrap_model(base,mechanism,x,p):
    import torch
    from torch import nn
    if mechanism=='control':return base
    names=p['input_features'];spout=names.index('spout_no');classes=np.unique(x[:,spout]).tolist()
    if not set(classes)<={1.,2.}:raise ValueError('Only observed official spout categories 1/2 supported')
    center=x.mean(0);scale=np.where(x.std(0)>1e-8,x.std(0),1.)
    category=classes[0];frequency=float(np.mean(x[:,spout]==category))
    chosen=[names.index(c) for c in ('total_press_diff','upper_press_diff','lower_press_diff')]
    chosen+=list(range(len(names),len(names)+len(p['pair_names'])))

    class Wrapped(nn.Module):
        def __init__(self):
            super().__init__();self.base=base
            if mechanism=='spout_offset':self.delta_weight=nn.Parameter(torch.zeros(1))
            if mechanism=='spout_channels':self.delta_weight=nn.Parameter(torch.zeros(len(chosen),p['width'],1))
        @property
        def backbone(self):return self.base.backbone
        @property
        def median_head(self):return self.base.median_head
        def forward(self,z):
            if mechanism=='softplus':
                h=self.base.backbone(z);v=self.base.median_head(h)
                return softplus_link(v,self.base.log_center.exp())
            prediction=self.base(z)
            raw=z[:,spout]*float(scale[spout])+float(center[spout])
            gate=group_gate(raw,category,frequency,classes)[:,None]
            if mechanism=='spout_offset':delta=self.delta_weight.expand(len(z),1)
            else:
                h=self.base.backbone(z)[:,chosen]
                delta=torch.einsum('bch,cho->bo',h,self.delta_weight)/math.sqrt(len(names)+len(p['pair_names']))
            return prediction*torch.exp((gate*delta).clamp(-5.,5.))
    return Wrapped()

def fit_predict(recipe,X_train,y_train,X_eval,seed=260927,feature_names=None):
    p=validate_recipe(recipe);parent=private_parent();old_stage=parent._stage;old_model=parent._model;notes=[]
    def stage(x,y,cols,main,seed,**kw):
        def factory(width,y,cols,main,seed):
            base=old_model(width,y,cols,main,seed)
            return wrap_model(base,p['mechanism'],x,main)
        parent._model=factory
        try:
            infer,meta=old_stage(x,y,cols,main,seed,**kw)
            spout=main['input_features'].index('spout_no')
            note=dict(mechanism=p['mechanism'],categories=np.unique(x[:,spout]).tolist(),
                      category_frequency=float(np.mean(x[:,spout]==np.unique(x[:,spout])[0])),
                      train_rows=len(x),training_data_sha256=meta['training_data_sha256'],
                      conditional_parameters=96 if p['mechanism']=='spout_channels' else 1 if p['mechanism']=='spout_offset' else 0)
            meta['mechanism_fit']=note;notes.append(note)
            return infer,meta
        finally:parent._model=old_model
    parent._stage=stage
    pred,meta=parent.fit_predict(p['main_recipe'],X_train,y_train,X_eval,seed=seed,feature_names=feature_names)
    meta.update(recipe=p,structural_change=p['mechanism'],parent_source_sha256=SOURCE_SHA,
        mechanism_stages=notes,gate_statistics_training_only=True,
        output_link='median/log(2)*softplus(2*log(2)*additive_score)' if p['mechanism']=='softplus' else 'exponential',
        historical_difference='Conditional neural channel readout; not the earlier independently fitted per-spout P-splines',
        scope_limit='Shared network refit from scratch, not a frozen-main residual; fitted train metrics are not OOF')
    return pred,meta
