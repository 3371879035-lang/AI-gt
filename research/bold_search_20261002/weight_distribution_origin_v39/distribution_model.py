"""Aligned own-FIT neural parameter states and complete-function integration.

This is a finite SWA/SWAG-inspired adaptation, not a calibrated posterior.
The ordinary V12 optimizer, loss, exposures, and parent restoration are retained.
Only trainable expert parameters enter the bank. Frozen references, feature
statistics, log centers, and Iron never enter parameter moments or sampling.
"""
from __future__ import annotations
import copy
import hashlib
import numpy as np
import torch
from torch import nn
from warm_model import WarmT2, FieldExpert
from honest_model import metric
from moments import Moments


class WeightDistribution(WarmT2):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.decoder = cfg['decoder']
        if self.decoder not in ('parameter_mean', 'function_mean', 'gaussian_integral'):
            raise ValueError('Unknown complete-function decoder')

    def _schema(self):
        self.schema = [(name, tuple(p.shape), p.numel()) for name,p in self.models.named_parameters()]
        if not self.schema or any('log_center' in name for name,_,_ in self.schema):
            raise ValueError('Trainable parameters only')
        self.dimension = sum(n for _,_,n in self.schema)

    def _vector(self):
        return np.concatenate([p.detach().cpu().numpy().reshape(-1) for p in self.models.parameters()]).copy()

    def _assign(self, vector):
        vector=np.asarray(vector)
        if vector.shape!=(self.dimension,) or not np.isfinite(vector).all():
            raise ValueError('Finite aligned parameter vector required')
        start=0
        with torch.no_grad():
            for parameter,(_,shape,count) in zip(self.models.parameters(),self.schema):
                parameter.copy_(torch.as_tensor(vector[start:start+count].reshape(shape),dtype=parameter.dtype))
                start+=count
        if start!=self.dimension:raise ValueError('Schema mismatch')

    def _collect(self, epoch):
        vector=self._vector()
        self.bank.append(vector)
        self.moments.collect(vector)
        self.stages.append(dict(epoch=int(epoch),parameter_vector_sha256=hashlib.sha256(vector.tobytes()).hexdigest(),
            collected_states=self.moments.n,retained_deviations=len(self.moments.deviations),
            endpoint_displacement_RMS=float(np.sqrt(np.mean((vector-self.bank[0])**2))),
            mean_displacement_RMS=float(np.sqrt(np.mean((self.moments.mean-self.bank[0])**2))),
            population_variance_mean=float(self.moments.variance().mean())))

    def _function(self, x, vector):
        before=self._vector()
        try:
            self._assign(vector)
            # Round Product intermediate and restore the actual seven-expert
            # formula inside each function, before averaging decoded outputs.
            return WarmT2._predict(self,x,1)
        finally:
            self._assign(before)
            if not np.array_equal(before,self._vector()):
                raise RuntimeError('Endpoint must restore exactly, including on failure')

    def _predict(self,x,steps):
        x=self._x(x)
        if not steps:return x[:,22:24].copy()
        if self.decoder=='parameter_mean':
            return self._function(x,self.moments.mean)
        vectors=self.bank if self.decoder=='function_mean' else self.moments.draws(seed=39,pairs=4)
        time=sum((self._function(x,vector)[:,1] for vector in vectors),np.zeros(len(x),dtype=np.float64))/len(vectors)
        prediction=x[:,22:24].copy();prediction[:,1]=time
        if not np.isfinite(prediction).all() or np.any(prediction<=0):
            raise FloatingPointError('Invalid integrated full-function prediction')
        return prediction

    def fit(self,x,y,selection=None,fixed=None,seed=0):
        x=self._x(x);y=np.asarray(y,float)
        if y.shape!=(len(x),2) or not np.isfinite(y).all() or np.any(y<=0):raise ValueError('Invalid FIT targets')
        if not hasattr(self,'capsule'):raise ValueError('Approved own-FIT checkpoint binding required')
        maximum=int(self.cfg.get('max_steps',16) if fixed is None else fixed)
        if maximum<0 or maximum>16:raise ValueError('Finite16-epoch budget')
        active=None if fixed is not None else selection
        if active is not None:
            sx,sy=active;sx=self._x(sx);sy=np.asarray(sy,float)
            if sy.shape!=(len(sx),2) or not np.isfinite(sy).all() or np.any(sy<=0):raise ValueError('Invalid selection metric')
        torch.manual_seed(int(seed));torch.use_deterministic_algorithms(True)
        self.models=nn.ModuleList([FieldExpert(c,self.kind) for c in self.capsule['experts']])
        self.references=nn.ModuleList([FieldExpert(c,'continue') for c in self.capsule['experts']])
        for p in self.references.parameters():p.requires_grad_(False)
        self.time_floor=float(y[:,1].mean()*1e-5);self.chosen_steps=0
        encoded=[m.encode(x[:,:22]) for m in self.models]
        with torch.no_grad():initial=self._delta(encoded)
        if float(initial.abs().max())!=0:raise ValueError('Starting function equality failed')
        self._schema();self.bank=[];self.moments=Moments(self.dimension,maximum_rank=8);self.stages=[]
        self._collect(0)
        targets=torch.tensor(y[:,1],dtype=torch.float64);base=torch.tensor(x[:,23],dtype=torch.float64)
        units=float(y[:,1].mean())
        optimizer=torch.optim.AdamW(self.models.parameters(),lr=.0003,weight_decay=.003)
        order_rng=np.random.default_rng(int(seed));curves=[];chosen=maximum;best=-float('inf');saved=None
        def checkpoint(epoch):
            nonlocal best,chosen,saved
            endpoint=WarmT2._predict(self,x,epoch)
            d=self._inference_delta(x)
            ordinary=dict(step=epoch,training=metric(y,endpoint),kind=self.kind,
                new_state_norm=sum(m.new_state_norm() for m in self.models),
                mean_expert_delta_RMS=float(np.sqrt(np.mean(d*d))),
                topology_changes_hidden_representation=self.kind!='continue',
                FIT_base_in_sample_own_FIT_not_OOF=True,
                exact_start_function_preserved=True,old_Iron_unchanged=True)
            prediction=self._predict(x,epoch)
            row=dict(step=epoch,training=metric(y,prediction),kind=self.kind,decoder=self.decoder,
                ordinary_endpoint=ordinary,collected_states=len(self.bank),
                retained_deviations=len(self.moments.deviations),last_state=self.stages[-1],
                decode_function_each_draw_before_mean=True,old_Iron_unchanged=True,
                prediction_floor_fraction=float(np.mean(prediction[:,1]<=self.time_floor)),
                parameter_mean_not_claimed_later_effective_checkpoint=True)
            if active is not None:
                ordinary['selection']=metric(sy,WarmT2._predict(self,sx,epoch))
                ordinary['train_selection_score_gap']=ordinary['training']['score']-ordinary['selection']['score']
                row['selection']=metric(sy,self._predict(sx,epoch))
                row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                if row['selection']['score']>best:
                    best=row['selection']['score'];chosen=epoch
                    saved=(copy.deepcopy(self.models.state_dict()),copy.deepcopy(self.moments),
                           [vector.copy() for vector in self.bank])
            curves.append(row)
        checkpoint(0)
        for epoch in range(1,maximum+1):
            order=order_rng.permutation(len(x))
            for start in range(0,len(x),256):
                ix=order[start:start+256]
                d=self._delta([z[ix] for z in encoded])
                prediction=base[ix]+.25*d[:,6]-.25*d[:,0]+.5*d[:,:6].mean(1)
                loss=torch.mean(torch.abs(prediction-targets[ix]))/units
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.models.parameters(),1.)
                optimizer.step()
            self._collect(epoch)
            if epoch in (2,4,8,12,16) or epoch==maximum:checkpoint(epoch)
        if saved is not None:
            state,self.moments,self.bank=saved;self.models.load_state_dict(state)
        self.chosen_steps=chosen
        if len(self.bank)!=chosen+1 or self.moments.n!=chosen+1:raise RuntimeError('Selected bank contains future states')
        return dict(steps=int(chosen),curves=curves,stages=self.stages,parameters=dict(
            trainable=self.dimension,frozen_reference=sum(p.numel() for p in self.references.parameters()),
            selected_bank_states=len(self.bank),retained_deviations=len(self.moments.deviations),
            parent_identity=self.capsule['parent_identity'],private_states_not_public=True),
            fixed_ignores_selection=fixed is not None,query_truth_in_optimizer=False,
            no_external_weights=True,own_FIT_parent_in_sample_not_OOF=True)


def create(cfg):return WeightDistribution(cfg)


def recommended_configs():
    return [dict(id='W_'+kind+'_'+decoder,method='weight_distribution',kind=kind,decoder=decoder,max_steps=16)
        for kind in ('continue','expand','hidden_block')
        for decoder in ('parameter_mean','function_mean','gaussian_integral')]
