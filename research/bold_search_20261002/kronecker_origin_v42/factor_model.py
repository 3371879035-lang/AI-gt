"""Factorized updates to immutable own-FIT expert hidden matrices."""
import copy
import numpy as np
import torch
from torch import nn
from warm_model import WarmT2,FieldExpert
from honest_model import metric
from primitives import FieldMatrixUpdate

class AdaptedExpert(FieldExpert):
    def __init__(self,checkpoint,mode):
        super().__init__(checkpoint,'continue')
        for p in self.params.parameters():p.requires_grad_(False)
        self.updates=nn.ModuleDict()
        for layer in range(self.depth-1):
            name=f'backbone.weights.{layer}'
            self.updates[str(layer)]=FieldMatrixUpdate(super().par(name),mode=mode,rank=2)
        if not self.updates:raise ValueError('No existing hidden matrix to adapt')
        self.mode=mode
        if mode!='full_delta':
            for update in self.updates.values():update.register_buffer('initial_A',update.A.detach().clone())

    def par(self,name):
        if hasattr(self,'updates') and name.startswith('backbone.weights.'):
            return self.updates[name.rsplit('.',1)[-1]].weight()
        return super().par(name)

    def new_state_norm(self):
        return float(np.sqrt(sum(float(u.update().detach().square().sum()) for u in self.updates.values())))

class FactorWarmT2(WarmT2):
    def __init__(self,cfg):
        super().__init__(cfg);self.mode=cfg['update_mode']
        if self.kind!='continue' or self.mode not in ('full_delta','fixed_factor','learned_factor'):
            raise ValueError('Existing topology and fixed hidden update grammar')

    def statistics(self):
        updates=[u for m in self.models for u in m.updates.values()]
        return dict(mode=self.mode,matrix_count=len(updates),rank2_fixed=self.mode!='full_delta',
            maximum_actual_delta_rank=max(int(torch.linalg.matrix_rank(u.update().detach()).max()) for u in updates),
            matrix_delta_RMS=float(np.sqrt(np.mean([float(u.update().detach().square().mean()) for u in updates]))),
            A_displacement_RMS=0. if self.mode=='full_delta' else float(np.sqrt(np.mean([float((u.A.detach()-u.initial_A).square().mean()) for u in updates]))),
            trainable_parameters=sum(p.numel() for p in self.models.parameters() if p.requires_grad),
            original_parameters_frozen=all(not p.requires_grad for m in self.models for p in m.params.parameters()),
            topology_unchanged=True,only_existing_hidden_matrices=True)

    def gradients(self):
        updates=[u for m in self.models for u in m.updates.values()]
        energy=lambda p:0. if p.grad is None else float(p.grad.detach().square().sum())
        original_absent=all(p.grad is None for m in self.models for p in m.params.parameters())
        if not original_absent:raise ValueError('Original frozen expert entered gradient')
        return dict(mode=self.mode,original_base_gradients_absent=original_absent,
            A_gradient_norm=0. if self.mode=='full_delta' else float(np.sqrt(sum(energy(u.A) for u in updates))),
            B_gradient_norm=0. if self.mode=='full_delta' else float(np.sqrt(sum(energy(u.B) for u in updates))),
            full_delta_gradient_norm=float(np.sqrt(sum(energy(u.delta) for u in updates))) if self.mode=='full_delta' else 0.)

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
        self.models=nn.ModuleList([AdaptedExpert(c,self.mode) for c in self.capsule['experts']])
        self.references=nn.ModuleList([FieldExpert(c,'continue') for c in self.capsule['experts']])
        for p in self.references.parameters():p.requires_grad_(False)
        self.time_floor=float(y[:,1].mean()*1e-5);self.chosen_steps=0;self.events=[]
        encoded=[m.encode(x[:,:22]) for m in self.models]
        with torch.no_grad():initial=self._delta(encoded)
        if float(initial.abs().max())!=0:raise ValueError('New topology failed exact starting function equality')
        targets=torch.tensor(y[:,1],dtype=torch.float64);base=torch.tensor(x[:,23],dtype=torch.float64)
        units=float(y[:,1].mean())
        optimizer=torch.optim.AdamW(self.models.parameters(),lr=.0003,weight_decay=.003)
        order_rng=np.random.default_rng(int(seed));curves=[];chosen=maximum;best=-float('inf');saved=None
        def checkpoint(epoch):
            nonlocal best,chosen,saved
            p=self._predict(x,epoch)
            d=self._inference_delta(x)
            row=dict(step=epoch,training=metric(y,p),kind=self.kind,
                new_state_norm=sum(m.new_state_norm() for m in self.models),
                mean_expert_delta_RMS=float(np.sqrt(np.mean(d*d))),
                topology_changes_hidden_representation=self.kind!='continue',
                FIT_base_in_sample_own_FIT_not_OOF=True,
                exact_start_function_preserved=True,old_Iron_unchanged=True)
            if active is not None:
                row['selection']=metric(sy,self._predict(sx,epoch));row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                if row['selection']['score']>best:
                    best=row['selection']['score'];chosen=epoch;saved=copy.deepcopy(self.models.state_dict())
            row['adaptation']=self.statistics()
            curves.append(row)
        checkpoint(0)
        for epoch in range(1,maximum+1):
            order=order_rng.permutation(len(x))
            for start in range(0,len(x),256):
                ix=order[start:start+256]
                d=self._delta([z[ix] for z in encoded])
                # Differentiable version differs only by round10 (<1e-10).
                prediction=base[ix]+.25*d[:,6]-.25*d[:,0]+.5*d[:,:6].mean(1)
                loss=torch.mean(torch.abs(prediction-targets[ix]))/units
                optimizer.zero_grad();loss.backward()
                event=self.gradients();event.update(epoch=epoch,batch_start=start)
                self.events.append(event)
                torch.nn.utils.clip_grad_norm_(self.models.parameters(),1.)
                optimizer.step()
            if epoch in (2,4,8,12,16) or epoch==maximum:checkpoint(epoch)
        if saved is not None:self.models.load_state_dict(saved)
        self.chosen_steps=chosen
        return dict(steps=int(chosen),curves=curves,stages=self.events,parameters=dict(
              trainable=sum(p.numel() for p in self.models.parameters() if p.requires_grad),
              frozen_reference=sum(p.numel() for p in self.references.parameters()),
              parent_identity=self.capsule['parent_identity'],private_fitted_states_not_public=True),
              fixed_ignores_selection=fixed is not None,query_truth_in_optimizer=False,
              no_external_weights=True,own_FIT_parent_supplied_by_caller=True)

def create(cfg):return FactorWarmT2(cfg)

def recommended_configs():
    return [dict(id='F_'+mode,method='factor_adaptation',kind='continue',update_mode=mode,max_steps=16)
        for mode in ('full_delta','fixed_factor','learned_factor')]
