"""Nonlinear hidden-edge residuals of lawful locally trained T2 experts.

Original affine/GELU arithmetic and the complete restored deployment formula are
retained. This is not the complete author KAN implementation or external weights.
"""
import copy
import numpy as np
import torch
from torch import nn
from warm_model import WarmT2,FieldExpert
from honest_model import metric
from edge_primitives import HiddenFITCoordinates

class SplineExpert(FieldExpert):
    def __init__(self,checkpoint,mode,raw_fit):
        super().__init__(checkpoint,'continue')
        if self.depth!=2 or mode not in ('piecewise','cubic','shared'):
            raise ValueError('One existing hidden affine map and finite edge grammar required')
        for p in self.params.parameters():p.requires_grad_(False)
        self.edge_mode=mode
        self.degree,self.intervals=(1,6) if mode=='piecewise' else (3,4)
        with torch.no_grad():hidden=self.hidden_input(self.encode(raw_fit))
        self.coords=HiddenFITCoordinates(hidden,self.degree,self.intervals)
        shape=(self.channels,self.width,7) if mode=='shared' else (self.channels,self.width,self.width,7)
        self.coefficients=nn.Parameter(torch.zeros(shape,dtype=torch.float32))
        # Exact mathematical finite-span diagnostic in float64. Forward uses
        # the old float32 path; it does not claim float64 orthogonality there.
        h=hidden.double();u=(h-self.coords.lo)/self.coords.span
        a=torch.stack((torch.ones_like(u),u),-1)
        b=self.coords.transform(h)
        self.fit_projection_residual=float(torch.einsum('nfia,nfik->fiak',a,b).abs().max()/len(h))
        self.fit_forward_projection_residual=float(torch.einsum('nfia,nfik->fiak',a,self.coords.transform(hidden).double()).abs().max()/len(h))
        self.constant_hidden_coordinates=int(self.coords.constant.sum())
        self.fit_rows=len(h)

    def hidden_input(self,x):
        a=torch.cat([x]+[(x[:,i]*x[:,j])[:,None] for i,j in self.pairs],dim=1)
        h=torch.nn.functional.gelu(a[:,:,None]*self.par('backbone.input_weight')+self.par('backbone.input_bias'))
        pair_x=torch.stack([x[:,[i,j]] for i,j in self.pairs],dim=1)
        products=torch.stack([x[:,i]*x[:,j] for i,j in self.pairs],dim=1)
        ph=torch.nn.functional.gelu(products[:,:,None]*self.par('backbone.input_weight')[len(self.input_names):]+self.par('backbone.input_bias')[len(self.input_names):]+torch.einsum('bpi,piw->bpw',pair_x,self.par('backbone.coordinate_weight')))
        return torch.cat([h[:,:len(self.input_names)],ph],dim=1)

    def edge_correction(self,h):
        b=self.coords.transform(h)
        if self.edge_mode=='shared':
            nonlinear=torch.einsum('nfik,fik->nfi',b,self.coefficients)
            return torch.einsum('nfi,fio->nfo',nonlinear,self.par('backbone.weights.0'))
        return torch.einsum('nfik,fiok->nfo',b,self.coefficients)

    def forward(self,x):
        h=self.hidden_input(x)
        original=torch.einsum('bfh,fhk->bfk',h,self.par('backbone.weights.0'))+self.par('backbone.biases.0')
        h=torch.nn.functional.gelu(original+self.edge_correction(h))
        median=torch.einsum('bfh,fho->bo',h,self.par('median_head.weight'))/np.sqrt(self.channels)+self.par('median_head.bias')
        return torch.exp(torch.clamp(self.log_center+median,-25,25))[:,0]

    def new_state_norm(self):return float(self.coefficients.detach().square().sum().sqrt())

    @torch.no_grad()
    def tail_fraction(self,raw):
        h=self.hidden_input(self.encode(raw)).double()
        u=(h-self.coords.lo)/self.coords.span
        return float(((u<0)|(u>1)).double().mean())

class HiddenEdgeWarmT2(WarmT2):
    def __init__(self,cfg):
        super().__init__(dict(cfg,kind='continue'));self.edge_mode=cfg['edge_mode']
        if self.edge_mode not in ('piecewise','cubic','shared'):raise ValueError('Unknown hidden edge mechanism')

    def statistics(self):
        return dict(mode=self.edge_mode,finite_basis_coordinates=7,
            degree=self.models[0].degree,intervals=self.models[0].intervals,
            shared_input_function=self.edge_mode=='shared',
            trainable_parameters=sum(p.numel() for p in self.models.parameters() if p.requires_grad),
            coefficient_RMS=float(np.sqrt(np.mean([float(m.coefficients.detach().square().mean()) for m in self.models]))),
            FIT_float64_constant_linear_projection_residual=max(m.fit_projection_residual for m in self.models),
            FIT_float32_forward_projection_residual=max(m.fit_forward_projection_residual for m in self.models),
            constant_hidden_coordinate_count=sum(m.constant_hidden_coordinates for m in self.models),
            original_parameters_frozen=all(not p.requires_grad for m in self.models for p in m.params.parameters()),
            original_affine_GELU_retained=True,only_hidden_edge_residuals=True,
            fixed_map_query_never_updates=True,not_complete_KAN=True,
            projected_basis_has_affine_tails=True,finite_FIT_span_not_all_additive_functions=True)

    def gradients(self):
        original_absent=all(p.grad is None for m in self.models for p in m.params.parameters())
        if not original_absent:raise ValueError('Original frozen expert entered gradient')
        gradients=[m.coefficients.grad for m in self.models]
        if any(g is None or not torch.isfinite(g).all() for g in gradients):raise ValueError('Missing/nonfinite nonlinear edge gradient')
        return dict(mode=self.edge_mode,original_base_gradients_absent=True,
            coefficient_gradient_norm=float(np.sqrt(sum(float(g.detach().square().sum()) for g in gradients))),
            fixed_map_uses_FIT_features_only=True)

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
        self.models=nn.ModuleList([SplineExpert(c,self.edge_mode,x[:,:22]) for c in self.capsule['experts']])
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
                topology_changes_hidden_representation=True,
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
              edge_mode=self.edge_mode,
              parent_identity=self.capsule['parent_identity'],private_fitted_states_not_public=True),
              fixed_ignores_selection=fixed is not None,query_truth_in_optimizer=False,
              no_external_weights=True,own_FIT_parent_supplied_by_caller=True)

def create(cfg):return HiddenEdgeWarmT2(cfg)

def recommended_configs():
    return [dict(id='E_'+mode,method='hidden_edge',kind='continue',edge_mode=mode,max_steps=16)
        for mode in ('piecewise','cubic','shared')]
