"""Online correlated matrix-gradient updates for immutable own-FIT expert bases."""
import copy
import numpy as np
import torch
from torch import nn
from factor_model import FactorWarmT2,AdaptedExpert
from warm_model import FieldExpert
from honest_model import metric
from matrix_primitives import MatrixGradientMetric,inverse_fourth_root

class MatrixUpdateOptimizer:
    def __init__(self,parameters,mode):
        self.parameters=list(parameters);self.mode=mode;self.lr=.0003
        self.metrics=[MatrixGradientMetric(tuple(p.shape),mode) for p in self.parameters]
        if not self.parameters or any(not p.requires_grad for p in self.parameters):raise ValueError('Only actual unrestricted hidden deltas')

    def zero_grad(self):
        for p in self.parameters:p.grad=None

    @torch.no_grad()
    def step(self):
        events=[]
        for p,metric_state in zip(self.parameters,self.metrics):
            if p.grad is None:raise ValueError('Unexposed trainable hidden matrix')
            g=p.grad.detach();direction=metric_state.direction(g)
            diagonal=g.double()/(metric_state.diagonal.sqrt()+metric_state.diagonal_eps)
            pre=direction.double();raw=g.double()
            norms=lambda z:z.square().sum((-1,-2)).sqrt()
            dn=norms(diagonal);pn=norms(pre);gn=norms(raw)
            cosine=(raw*pre).sum((-1,-2))/(gn*pn).clamp_min(1e-30)
            positive=gn>0
            if not torch.isfinite(direction).all() or torch.any((raw*pre).sum((-1,-2))<0):raise ValueError('Invalid preconditioned descent direction')
            p.add_(direction,alpha=-self.lr)
            events.append(dict(raw_gradient_norm=float(gn.mean()),direction_norm=float(pn.mean()),
                diagonal_norm=float(dn.mean()),cosine_to_raw=float(cosine[positive].mean()) if bool(positive.any()) else 1.,
                graft_norm_max_relative_error=float(((pn-dn).abs()/dn.clamp_min(1e-30))[positive].max()) if bool(positive.any()) else 0.))
        return dict(optimizer_mode=self.mode,metric_steps=self.metrics[0].steps,
            mean_raw_gradient_norm=float(np.mean([e['raw_gradient_norm'] for e in events])),
            mean_direction_norm=float(np.mean([e['direction_norm'] for e in events])),
            mean_diagonal_control_norm=float(np.mean([e['diagonal_norm'] for e in events])),
            mean_cosine_to_raw=float(np.mean([e['cosine_to_raw'] for e in events])),
            max_graft_norm_relative_error=max(e['graft_norm_max_relative_error'] for e in events),
            no_query_statistics=True,no_momentum_EMA_or_added_decay=True)

    def state_dict(self):return [m.state_dict() for m in self.metrics]

    def load_state_dict(self,state):
        if len(state)!=len(self.metrics):raise ValueError('Optimizer-state count differs')
        for m,s in zip(self.metrics,state):m.load_state_dict(s)

    def statistics(self):
        residuals=[];offdiag=[]
        for m in self.metrics:
            for a in (m.left,m.right):
                b=inverse_fourth_root(a)
                residuals.append(float((b@b@b@b@a-torch.eye(a.shape[-1],dtype=a.dtype)).abs().max()))
                diagonal=torch.diag_embed(a.diagonal(dim1=-2,dim2=-1))
                offdiag.append(float((a-diagonal).square().sum().sqrt()/a.square().sum().sqrt().clamp_min(1e-30)))
        steps=[m.steps for m in self.metrics]
        if len(set(steps))!=1:raise ValueError('Metrics have unequal FIT exposure')
        if not np.isfinite(residuals).all() or max(residuals)>1e-5:raise ValueError('Spectral root residual excessive')
        return dict(mode=self.mode,metric_steps=steps[0],metric_blocks=len(self.metrics),
            spectral_root_max_residual=max(residuals),mean_offdiagonal_second_moment_fraction=float(np.mean(offdiag)),
            eta=self.lr,matrix_epsilon=1e-12,diagonal_epsilon=1e-8,per_field_separate_2D=True,
            metric_uses_FIT_gradients_only=True,not_Hessian_or_Fisher=True)

class KroneckerWarmT2(FactorWarmT2):
    def __init__(self,cfg):
        super().__init__(dict(cfg,kind='continue',update_mode='full_delta'))
        self.optimizer_mode=cfg['optimizer_mode']
        if self.optimizer_mode not in ('diagonal','matrix','grafted'):raise ValueError('Finite fixed optimizer grammar')

    def statistics(self):
        out=super().statistics();out['gradient_metric']=self.matrix_optimizer.statistics();return out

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
        self.matrix_optimizer=MatrixUpdateOptimizer([u.delta for m in self.models for u in m.updates.values()],self.optimizer_mode)
        optimizer=self.matrix_optimizer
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
                    best=row['selection']['score'];chosen=epoch;saved=(copy.deepcopy(self.models.state_dict()),copy.deepcopy(optimizer.state_dict()))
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
                torch.nn.utils.clip_grad_norm_(self.models.parameters(),1.)
                event['matrix_update']=optimizer.step()
                self.events.append(event)
            if epoch in (2,4,8,12,16) or epoch==maximum:checkpoint(epoch)
        if saved is not None:
            self.models.load_state_dict(saved[0]);optimizer.load_state_dict(saved[1])
        self.chosen_steps=chosen
        return dict(steps=int(chosen),curves=curves,stages=self.events,parameters=dict(
              trainable=sum(p.numel() for p in self.models.parameters() if p.requires_grad),
              frozen_reference=sum(p.numel() for p in self.references.parameters()),
              optimizer_mode=self.optimizer_mode,optimizer_metrics_saved=True,
              parent_identity=self.capsule['parent_identity'],private_fitted_states_not_public=True),
              fixed_ignores_selection=fixed is not None,query_truth_in_optimizer=False,
              no_external_weights=True,own_FIT_parent_supplied_by_caller=True)

def create(cfg):return KroneckerWarmT2(cfg)

def recommended_configs():
    return [dict(id='K_'+mode,method='kronecker_gradient',kind='continue',update_mode='full_delta',optimizer_mode=mode,max_steps=16)
        for mode in ('diagonal','matrix','grafted')]
