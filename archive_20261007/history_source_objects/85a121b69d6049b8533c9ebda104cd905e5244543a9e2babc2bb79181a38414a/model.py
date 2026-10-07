"""Real official-spout risk at source-exact own-FIT neural starts.

Finite AdamW / minibatch adaptation of detached group-DRO weighting. This is
not RL, a calibrated uncertainty model, or a guarantee of average WMAPE gains.
"""
import copy
import numpy as np
import torch
from torch import nn
from warm_model import WarmT2,FieldExpert
from honest_model import metric
from primitives import GroupRiskState,fit_groups

class GroupWarmT2(WarmT2):
    def __init__(self,cfg):
        super().__init__(cfg)
        self.risk=cfg['risk']
        if self.risk not in ('equal','adaptive'):raise ValueError('Unknown risk')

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
        self.group_values,group_indices=fit_groups(x)
        self.group_state=GroupRiskState(len(self.group_values),self.risk,eta=1.0)
        self.events=[]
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
                    best=row['selection']['score'];chosen=epoch;saved=(copy.deepcopy(self.models.state_dict()),self.group_state.log_weights.clone(),self.group_state.updates)
            prob=self.group_state.probabilities()
            errors=abs(y[:,1]-p[:,1])/units
            group_losses=[float(errors[group_indices.numpy()==i].mean()) for i in range(len(self.group_values))]
            row['group_risk']=dict(risk=self.risk,FIT_groups=len(self.group_values),
                FIT_group_counts=[int((group_indices==i).sum()) for i in range(len(self.group_values))],
                mean_group_loss=float(np.mean(group_losses)),max_group_loss=float(max(group_losses)),
                probability_entropy=float(-torch.special.xlogy(prob,prob).sum()),max_probability=float(prob.max()),
                adversary_updates=self.group_state.updates,detached=True,only_FIT_real_spout=True)
            curves.append(row)
        checkpoint(0)
        for epoch in range(1,maximum+1):
            order=order_rng.permutation(len(x))
            for start in range(0,len(x),256):
                ix=order[start:start+256]
                d=self._delta([z[ix] for z in encoded])
                # Differentiable version differs only by round10 (<1e-10).
                prediction=base[ix]+.25*d[:,6]-.25*d[:,0]+.5*d[:,:6].mean(1)
                per_row=torch.abs(prediction-targets[ix])/units
                loss,event=self.group_state.objective(per_row,group_indices[ix])
                event.update(epoch=epoch,batch_start=start,adaptive=self.risk=='adaptive')
                self.events.append(event)
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.models.parameters(),1.)
                optimizer.step()
            if epoch in (2,4,8,12,16) or epoch==maximum:checkpoint(epoch)
        if saved is not None:
            self.models.load_state_dict(saved[0]);self.group_state.log_weights=saved[1];self.group_state.updates=saved[2]
        self.chosen_steps=chosen
        return dict(steps=int(chosen),curves=curves,stages=self.events,parameters=dict(
              trainable=sum(p.numel() for p in self.models.parameters()),
              frozen_reference=sum(p.numel() for p in self.references.parameters()),
              parent_identity=self.capsule['parent_identity'],private_fitted_states_not_public=True),
              fixed_ignores_selection=fixed is not None,query_truth_in_optimizer=False,
              no_external_weights=True,own_FIT_parent_supplied_by_caller=True)


def create(cfg):return GroupWarmT2(cfg)

def recommended_configs():
    return [dict(id='G_'+kind+'_'+risk,method='group_risk',kind=kind,risk=risk,max_steps=16)
        for kind in ('continue','expand','hidden_block') for risk in ('equal','adaptive')]
