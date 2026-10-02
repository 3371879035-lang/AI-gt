"""Same CP graph, warm-head budget and physical LAD profiled body updates.

Every fit starts from random initialization on the current partition. No old
checkpoint is used. The copied E250 graph is existing architecture. The new
intervention is eliminating its readout under a fixed warm-head L1 budget,
then accepting body proposals only after resolving the exact same objective.
"""
import copy
import math
import numpy as np
import torch
from tensor_anova import TensorANOVANet, TIME_FIELDS, DEFAULTS as OLD_DEFAULTS
from model_common import Preprocessor
from bounded_lad import solve_bounded_lad

DEFAULTS = dict(arm='profile_body', warm_epochs=40, max_profile_steps=8,
               max_body_radius=.1, backtracks=5, lp_time_limit=45.,
               n_bins=8, field_hidden=16, rank=8, interaction_order=3,
               target_schema='time_recipe', target_mode='direct',
               lr=.003, weight_decay=.0003, batch_size=128)


def time_design(net, tx):
    """Original main/CP functions; fixed field/order/rank, differentiable body."""
    rows = []
    for start in range(0, len(tx), 128):
        q = net.packets(tx[start:start+128])
        a = net.packets(net.anchor[None])[0]
        h = torch.nn.functional.gelu(torch.einsum('bfd,fdh->bfh', q, net.field_w[1])+net.field_b[1])
        ha = torch.nn.functional.gelu(torch.einsum('fd,fdh->fh', a, net.field_w[1])+net.field_b[1])
        main = (h-ha)*net.mask[1][None,:,None]/net.mask[1].sum().sqrt().clamp_min(1)
        terms = []
        count = int(net.mask[1].sum())
        for j,k in enumerate((2,3)):
            f = torch.tanh(torch.einsum('bfd,fdr->bfr',q,net.factor_w[j,1])+net.factor_b[j,1])
            fa = torch.tanh(torch.einsum('fd,fdr->fr',a,net.factor_w[j,1])+net.factor_b[j,1])
            f = (f-fa)*net.mask[1][None,:,None]
            s1 = f.sum(1); s2 = f.square().sum(1)
            v = (s1.square()-s2)/2 if k==2 else (s1.pow(3)-3*s1*s2+2*f.pow(3).sum(1))/6
            terms.append(v/math.sqrt(net.rank)/math.sqrt(max(math.comb(count,k),1)))
        rows.append(torch.cat((torch.ones((len(q),1)),main.flatten(1),*terms),1).to(torch.float64))
    return torch.cat(rows)


def native_head(net):
    return np.r_[net.bias[1].detach().numpy().reshape(1),
                 net.main_w[1].detach().numpy().ravel(),
                 net.factor_coeff[:,1].detach().numpy().ravel()].astype(float)


class ProfiledCPModel:
    def __init__(self, net, config, prep, yc, ys, head=None):
        self.net=net; self.config=config; self.prep=prep; self.yc=yc; self.ys=ys; self.head=head

    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2):
            raise ValueError('Matching lawful parent required to retain Iron')
        self.net.eval(); tx=torch.from_numpy(self.prep.transform(x))
        with torch.no_grad():
            if self.head is None:
                values=[]
                for start in range(0,len(tx),128):
                    members,_=self.net(tx[start:start+128]); values.append(members[:,0,1].numpy())
                value=np.concatenate(values)
            else:
                value=time_design(self.net,tx).numpy()@self.head
        p=np.asarray(parent,float).copy(); p[:,1]=self.yc[1]+self.ys[1]*value
        return p

    def save(self,path):
        torch.save(dict(state=self.net.state_dict(),config=self.config,prep=self.prep.__dict__,
                        yc=self.yc,ys=self.ys,head=self.head),path)

    @classmethod
    def load(cls,path):
        torch.set_num_threads(1)
        value=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor); prep.__dict__.update(value.pop('prep'))
        net=TensorANOVANet(prep.output_dim,value['config']); net.load_state_dict(value.pop('state'))
        return cls(net,prep=prep,**value)


def warm_model(c,x,y,names,seed,callback):
    torch.manual_seed(int(seed)); rng=np.random.default_rng(seed)
    prep=Preprocessor(x,names,8)
    fields=[names[i] for i in prep.num_indices]+['spout_no']
    mask=np.ones((2,22)); mask[1]=[float(n in TIME_FIELDS) for n in fields]
    c={**c, 'fit_anchor':prep.transform(x).mean(0).tolist(),'target_field_mask':mask.tolist()}
    net=TensorANOVANet(prep.output_dim,c)
    yc=np.median(y,0); ys=np.maximum(y.std(0),1e-3)
    model=ProfiledCPModel(net,c,prep,yc,ys)
    tx=torch.from_numpy(prep.transform(x)); target=torch.from_numpy(((y-yc)/ys).astype('float32'))
    weights=ys/np.maximum(abs(y).mean(0),1e-6); weights/=weights.mean()
    weights=torch.tensor(weights,dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    warm=[]
    for epoch in range(1,int(c['warm_epochs'])+1):
        if callback:callback()
        order=rng.permutation(len(x)); losses=[]
        net.train()
        for start in range(0,len(x),c['batch_size']):
            ix=order[start:start+c['batch_size']]; opt.zero_grad()
            p,_=net(tx[ix],training_graph=True)
            loss=((p[:,0]-target[ix]).abs()*weights).mean(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.); opt.step(); losses.append(float(loss.detach()))
        warm.append(dict(warm_epoch=epoch,original_joint_training_objective=float(np.mean(losses))))
    return model,tx,warm


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):
        raise ValueError('Internal selection or fixed refit settings required')
    c={**DEFAULTS,**config}; x=np.asarray(x,float); y=np.asarray(y,float)
    if c['arm'] not in ('native','profile_head','profile_body') or y.shape!=(len(x),2):
        raise ValueError('Unknown arm or fit target shape')
    if selected_settings is not None:
        for key in DEFAULTS:
            if key in selected_settings:c[key]=selected_settings[key]
    for key in ('n_bins','field_hidden','rank','interaction_order','target_schema','target_mode'):
        if c[key]!=DEFAULTS[key]:raise ValueError('Frozen original CP architecture changed: '+key)
    if not np.isfinite(y).all() or np.any(y<=0):
        raise ValueError('Finite positive physical fit labels required')
    if not 1<=int(c['warm_epochs'])<=40 or not 0<=int(c['max_profile_steps'])<=8:
        raise ValueError('Budget outside frozen pilot bounds')
    if selection_y is not None and np.asarray(selection_y).shape!=(len(query_x),2):
        raise ValueError('Bad internal selection labels')
    desired=None if selected_settings is None else int(selected_settings['epochs'])
    if desired is not None:
        limit=0 if c['arm']=='profile_head' else int(c['max_profile_steps'])
        if desired < -1 or desired > limit or (c['arm']=='native' and desired!=-1):
            raise ValueError('Selected profile budget outside frozen arm bounds')
    model,tx,warm=warm_model(c,x,y,names,seed,callback)
    yhat=(y[:,1]-model.yc[1])/model.ys[1]
    weight=float(model.ys[1]/abs(y[:,1]).mean())
    head=native_head(model.net); budget=float(abs(head).sum())
    curves=[]; best=float('inf'); best_state=None; best_head=None; best_epoch=-1

    def observe(epoch,diagnostics):
        nonlocal best,best_state,best_head,best_epoch
        fit_pred=model.predict(x,parent)
        row=dict(epoch=epoch,fit_time_mae=float(abs(fit_pred[:,1]-y[:,1]).mean()),
                 fit_time_wmape=float(abs(fit_pred[:,1]-y[:,1]).sum()/abs(y[:,1]).sum()),
                 **diagnostics)
        if selection_y is not None:
            pred=model.predict(query_x,query_parent)
            risk=float(abs(pred[:,1]-selection_y[:,1]).sum()/abs(selection_y[:,1]).sum())
            row['selection_time_wmape']=risk
            if risk<best-1e-8:
                best=risk; best_epoch=epoch; best_state=copy.deepcopy(model.net.state_dict())
                best_head=None if model.head is None else model.head.copy()
        curves.append(row)

    observe(-1,dict(stage='native_warm_end',warm_head_L1_budget=budget))
    steps=c['max_profile_steps'] if desired is None else max(0,desired)
    if c['arm']!='native' and desired!=-1:
        with torch.no_grad(): d=time_design(model.net,tx).numpy()
        linear_error=float(np.max(abs(model.yc[1]+model.ys[1]*(d@head)-model.predict(x,parent)[:,1])))
        if linear_error>1e-3:raise ValueError('Native CP expansion differs')
        solved=solve_bounded_lad(d,yhat,budget,weight=weight,time_limit=c['lp_time_limit'])
        native_same_design_risk=float(weight*np.mean(abs(d@head-yhat)))
        if abs(head).sum()>budget+1e-9 or solved['objective']>native_same_design_risk+1e-7:
            raise AssertionError('Bounded head loses feasible same-design native warm head')
        model.head=solved['beta'].copy()
        observe(0,dict(stage='bounded_exact_head',certificate=solved['certificate'],native_expansion_max=linear_error,
                      same_design_native_head_wmape=native_same_design_risk,
                      native_head_dominance_gap=native_same_design_risk-float(solved['objective'])))
        if c['arm']=='profile_body':
            parameters=[model.net.field_w,model.net.field_b,model.net.factor_w,model.net.factor_b]
            for epoch in range(1,int(steps)+1):
                if callback:callback()
                old=copy.deepcopy(model.net.state_dict()); old_head=model.head.copy(); old_objective=float(solved['objective'])
                for p in parameters:p.grad=None
                features=time_design(model.net,tx)
                sensitivity=torch.from_numpy(solved['residual_sensitivity'])
                beta=torch.from_numpy(model.head)
                torch.sum((features@beta)*sensitivity).backward()
                grad_norm=math.sqrt(sum(float(p.grad.square().sum()) for p in parameters))
                accepted=False; proposal=None; radius=float(c['max_body_radius'])
                for attempt in range(int(c['backtracks'])):
                    model.net.load_state_dict(old)
                    if grad_norm<=1e-12:break
                    with torch.no_grad():
                        for p in parameters:p.add_(p.grad,alpha=-radius/grad_norm)
                        proposed_design=time_design(model.net,tx).numpy()
                    proposal=solve_bounded_lad(proposed_design,yhat,budget,weight=weight,time_limit=c['lp_time_limit'])
                    if proposal['objective']<old_objective-1e-8:
                        model.head=proposal['beta'].copy(); solved=proposal; accepted=True; break
                    radius/=2
                if not accepted:
                    model.net.load_state_dict(old); model.head=old_head
                observe(epoch,dict(stage='bounded_profile_body',accepted=accepted,raw_profile_before=old_objective,
                    raw_profile_after=float(solved['objective']),actual_body_radius=radius if accepted else 0.,
                    body_gradient_L2=grad_norm,certificate=solved['certificate']))
                if not accepted:break
    if best_state is not None:
        model.net.load_state_dict(best_state); model.head=best_head
    elif desired is not None:best_epoch=desired
    settings={k:c[k] for k in DEFAULTS}
    settings.update(epochs=best_epoch if selection_y is not None else desired,
        target_order=['Iron','Time'],parent_Iron_retained=True,parent_Time_used=False,
        current_partition_random_init=True,old_checkpoint_used=False,
        epoch_selection='Internal Time WMAPE only; matching parent Iron fixed',
        profile_head_objective='Physical LAD with fixed warm-head raw-coordinate L1 budget',
        epoch_semantics='Selected profile-step budget; refit may stop earlier using only fit-objective stagnation',
        not_new_CP_architecture=True,full_Dream_RSI_reproduction=False)
    return dict(prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
        model=model,selected_settings=settings,curves=curves,
        diagnostics=dict(warm=warm,warm_head_L1_budget=budget,coefficients=369,
                         current_fit_only_preprocessing=True,query_labels_for_profile_solve=False,
                         selected_profile_budget=settings['epochs'],
                         actual_profile_steps_attempted=sum(row['epoch']>0 for row in curves),
                         actual_profile_steps_accepted=sum(bool(row.get('accepted')) for row in curves),
                         fit_only_stagnation_stop=any(row.get('stage')=='bounded_profile_body' and not row['accepted'] for row in curves)))
