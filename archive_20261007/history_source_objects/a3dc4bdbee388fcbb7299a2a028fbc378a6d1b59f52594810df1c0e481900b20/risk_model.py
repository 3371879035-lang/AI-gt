"""FIT-only input-Jacobian risk of an inherited Time correction.

The penalty differentiates learned-minus-frozen functions with respect to21
continuous coordinates. Frozen reference parameters keep their input graph.
Original Product round10 deployment and oldIron are unchanged. No query truth.
"""
import copy
import numpy as np
import torch
from torch import nn
from warm_model import WarmT2,FieldExpert
from factor_model import AdaptedExpert,FactorWarmT2
from edge_model import SplineExpert,HiddenEdgeWarmT2
from honest_model import metric
from risk_primitives import correction_penalty

class CorrectionRisk(WarmT2):
    def __init__(self,cfg):
        super().__init__(dict(cfg,kind='continue'))
        self.parameter_class=cfg['parameter_class'];self.mode='full_delta';self.edge_mode=self.parameter_class
        if self.parameter_class not in ('affine','cubic','shared') or cfg.get('risk_weight',1.)!=1.:
            raise ValueError('Fixed finite risk grammar and lambda1 required')

    def expert(self,checkpoint,raw):
        return AdaptedExpert(checkpoint,'full_delta') if self.parameter_class=='affine' else SplineExpert(checkpoint,self.parameter_class,raw)

    def statistics(self):
        result=FactorWarmT2.statistics(self) if self.parameter_class=='affine' else HiddenEdgeWarmT2.statistics(self)
        return dict(**result,correction_Jacobian_risk=True,risk_weight=1.,continuous_coordinates=21,
            risk_coordinate_statistics_from_FIT_only=True,reference_input_graph_preserved=True,
            not_full_rounded_predictor_derivative=True,not_global_Lipschitz_guarantee=True)

    def gradients(self):
        return FactorWarmT2.gradients(self) if self.parameter_class=='affine' else HiddenEdgeWarmT2.gradients(self)

    def input_graph(self,raw):
        raw=torch.tensor(np.asarray(raw,float),dtype=torch.float64)
        z=((raw[:,:21]-self.FIT_center)/self.FIT_scale).requires_grad_(True)
        # An exact local affine coordinate chart: value equals the original
        # raw point bit-for-bit; derivative d(raw)/d(z)=the frozen FIT scale.
        # This avoids a raw->standard->raw rounding drift in the inherited path.
        continuous=raw[:,:21]+(z-z.detach())*self.FIT_scale
        differentiable_raw=torch.cat((continuous,raw[:,21:22]),1)
        encoded=[]
        for net in self.models:
            center=torch.tensor(net.center,dtype=torch.float64)
            scale=torch.tensor(net.scale,dtype=torch.float64)
            encoded.append(((differentiable_raw[:,net.columns]-center)/scale).to(torch.float32))
        return z,encoded

    def penalty(self,raw):
        z,encoded=self.input_graph(raw)
        learned=torch.stack([m(v) for m,v in zip(self.models,encoded)],1).double()
        # Parameters are frozen, but no no_grad here: input derivative is vital.
        reference=torch.stack([m(v) for m,v in zip(self.references,encoded)],1).double()
        d=learned-reference
        correction=.25*d[:,6]-.25*d[:,0]+.5*d[:,:6].mean(1)
        return correction_penalty(z,correction,self.unit)

    def jacobian_summary(self,raw):
        energy=0.;squares=0.;maximum=0.
        for start in range(0,len(raw),256):
            part=raw[start:start+256]
            with torch.enable_grad():e,j=self.penalty(part)
            energy+=float(e.detach())*len(part)
            squares+=float(j.detach().square().sum());maximum=max(maximum,float(j.detach().abs().max()))
        return dict(mean_half_squared_norm=energy/len(raw),RMS=float(np.sqrt(squares/(len(raw)*21))),
            max_abs=maximum,FIT_only=True,parameter_gradient_not_accumulated=True)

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
        self.models=nn.ModuleList([self.expert(c,x[:,:22]) for c in self.capsule['experts']])
        self.references=nn.ModuleList([FieldExpert(c,'continue') for c in self.capsule['experts']])
        for p in self.references.parameters():p.requires_grad_(False)
        self.time_floor=float(y[:,1].mean()*1e-5);self.chosen_steps=0;self.events=[]
        encoded=[m.encode(x[:,:22]) for m in self.models]
        with torch.no_grad():initial=self._delta(encoded)
        if float(initial.abs().max())!=0:raise ValueError('New topology failed exact starting function equality')
        targets=torch.tensor(y[:,1],dtype=torch.float64);base=torch.tensor(x[:,23],dtype=torch.float64)
        units=float(y[:,1].mean());self.unit=units
        self.FIT_center=torch.tensor(x[:,:21].mean(0),dtype=torch.float64)
        self.FIT_scale=torch.tensor(np.maximum(x[:,:21].std(0),1e-12),dtype=torch.float64)
        optimizer=torch.optim.AdamW(self.models.parameters(),lr=.0003,weight_decay=.003)
        order_rng=np.random.default_rng(int(seed));curves=[];chosen=maximum;best=-float('inf');saved=None
        def checkpoint(epoch):
            nonlocal best,chosen,saved
            p=self._predict(x,epoch)
            d=self._inference_delta(x)
            row=dict(step=epoch,training=metric(y,p),kind=self.kind,
                new_state_norm=sum(m.new_state_norm() for m in self.models),
                mean_expert_delta_RMS=float(np.sqrt(np.mean(d*d))),
                topology_changes_hidden_representation=self.parameter_class!='affine',
                FIT_base_in_sample_own_FIT_not_OOF=True,
                exact_start_function_preserved=True,old_Iron_unchanged=True)
            if active is not None:
                row['selection']=metric(sy,self._predict(sx,epoch));row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                if row['selection']['score']>best:
                    best=row['selection']['score'];chosen=epoch;saved=copy.deepcopy(self.models.state_dict())
            row['adaptation']=self.statistics()
            row['FIT_correction_Jacobian']=self.jacobian_summary(x[:,:22])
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
                optimizer.zero_grad()
                penalty,jacobian=self.penalty(x[ix,:22])
                bare_loss=loss
                loss=loss+penalty
                loss.backward()
                event=self.gradients();event.update(epoch=epoch,batch_start=start,
                    bare_original_unit_MAE=float(bare_loss.detach()),correction_Jacobian_energy=float(penalty.detach()),
                    correction_Jacobian_RMS=float(jacobian.detach().square().mean().sqrt()),
                    category_derivative_excluded=True,reference_input_derivative_preserved=True,
                    second_backward_into_learned_updates=True,extra_label_free_FIT_forward=True)
                self.events.append(event)
                torch.nn.utils.clip_grad_norm_(self.models.parameters(),1.)
                optimizer.step()
            if epoch in (2,4,8,12,16) or epoch==maximum:checkpoint(epoch)
        if saved is not None:self.models.load_state_dict(saved)
        self.chosen_steps=chosen
        return dict(steps=int(chosen),curves=curves,stages=self.events,parameters=dict(
              trainable=sum(p.numel() for p in self.models.parameters() if p.requires_grad),
              frozen_reference=sum(p.numel() for p in self.references.parameters()),
              parameter_class=self.parameter_class,risk_weight=1.,
              parent_identity=self.capsule['parent_identity'],private_fitted_states_not_public=True),
              fixed_ignores_selection=fixed is not None,query_truth_in_optimizer=False,
              no_external_weights=True,own_FIT_parent_supplied_by_caller=True)

def create(cfg):
    if cfg.get('risk_weight',1.)==0:
        if cfg['parameter_class']=='affine':
            from factor_model import create as factory
            return factory(dict(cfg,kind='continue',update_mode='full_delta'))
        from edge_model import create as factory
        return factory(dict(cfg,kind='continue',edge_mode=cfg['parameter_class']))
    return CorrectionRisk(cfg)

def recommended_configs():
    return [dict(id='J_'+mode,method='correction_risk',kind='continue',parameter_class=mode,risk_weight=1.,max_steps=16)
        for mode in ('affine','cubic','shared')]
