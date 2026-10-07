"""Complementary fit-half head transfer objective on the existing CP body.

Warm training/body initialization sees ALL current-fit labels. This is a legal
fit objective, never an OOF teacher, new holdout or strict sample exclusion.
Stopped-head gradient is a proposal heuristic, NOT full implicit/envelope math.
Every body proposal re-solves both heads and must lower actual transfer risk.
"""
import copy,hashlib,math
import numpy as np
import torch
from bounded_lad import solve_bounded_lad
from profiled_cp_lad import warm_model,time_design,native_head,ProfiledCPModel,DEFAULTS as BASE

DEFAULTS={**BASE,'arm':'cross_body','backtracks':3}
def split_fit(n,seed):
    if n<4:raise ValueError('At least four fit rows required')
    order=np.random.default_rng(int(seed)^0x43524f53).permutation(n)
    return np.sort(order[:n//2]),np.sort(order[n//2:])

def aggregate(certificates):
    return {'count':len(certificates),'all_success':all(c['success'] for c in certificates),
            'max_checks':{k:max(float(c['checks'][k]) for c in certificates) for k in certificates[0]['checks']},
            'certificates':certificates,'row_arrays_saved':False}

def transfer_solve(D,target,budget,weight,split,solver=solve_bounded_lad,time_limit=45.):
    """Only target[A] enters A solve; only target[B] enters B solve."""
    D=np.asarray(D,float); target=np.asarray(target,float); A,B=split
    if len(np.intersect1d(A,B)) or not np.array_equal(np.sort(np.r_[A,B]),np.arange(len(D))):
        raise ValueError('Split must be a complementary partition of fit rows')
    a=solver(D[A],target[A],budget,weight=weight,time_limit=time_limit)
    b=solver(D[B],target[B],budget,weight=weight,time_limit=time_limit)
    risk=float(weight*(abs(D[B]@a['beta']-target[B]).sum()+abs(D[A]@b['beta']-target[A]).sum())/len(D))
    return {'beta_A':a['beta'],'beta_B':b['beta'],'objective':risk,
            'certificates':aggregate([a['certificate'],b['certificate']])}

def stopped_head_gradient(D,target,heads,weight,split):
    """Cross errors differentiate body only; fitted heads are held constant."""
    A,B=split; ba=torch.as_tensor(heads['beta_A'],dtype=torch.float64); bb=torch.as_tensor(heads['beta_B'],dtype=torch.float64)
    y=torch.as_tensor(target,dtype=torch.float64)
    return weight*((D[B]@ba-y[B]).abs().sum()+(D[A]@bb-y[A]).abs().sum())/len(D)

def attempt_step(model,tx,target,budget,weight,split,heads,*,proposal_sign=-1.,accept_margin=1e-8):
    old=copy.deepcopy(model.net.state_dict()); old_head=None if model.head is None else model.head.copy()
    params=[model.net.field_w,model.net.field_b,model.net.factor_w,model.net.factor_b]
    for p in params:p.grad=None
    stopped_head_gradient(time_design(model.net,tx),target,heads,weight,split).backward()
    gradients=[p.grad.detach().clone() for p in params]
    norm=math.sqrt(sum(float(g.square().sum()) for g in gradients)); before=heads['objective']
    accepted=False; attempts=[]; radius=.1
    for i in range(3):
        model.net.load_state_dict(old)
        if norm<=1e-12:break
        with torch.no_grad():
            for p,g in zip(params,gradients):p.add_(g,alpha=proposal_sign*radius/norm)
            D=time_design(model.net,tx).numpy()
        try:proposed=transfer_solve(D,target,budget,weight,split,time_limit=model.config['lp_time_limit'])
        except BaseException:
            model.net.load_state_dict(old); model.head=old_head; raise
        attempts.append({'trial':i+1,'radius':radius,'cross_transfer_objective':proposed['objective'],'certificates':proposed['certificates']})
        if proposed['objective']<before-accept_margin:
            heads=proposed; accepted=True; break
        radius/=2.
    if not accepted:model.net.load_state_dict(old); model.head=old_head
    else:
        with torch.no_grad():D=time_design(model.net,tx).numpy()
        try:full=solve_bounded_lad(D,target,budget,weight=weight,time_limit=model.config['lp_time_limit'])
        except BaseException:
            model.net.load_state_dict(old); model.head=old_head; raise
        model.head=full['beta'].copy()
    return heads,{'accepted':accepted,'cross_transfer_before':before,'cross_transfer_after':heads['objective'],
                  'body_gradient_L2':norm,'actual_radius':radius if accepted else 0.,'proposal_trials':attempts,
                  'full_head_certificate':full['certificate'] if accepted else None,
                  'gradient_is_stopped_head_proposal_not_complete_implicit_derivative':True}

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Internal selection OR frozen refit required')
    if set(config)-set(DEFAULTS):raise ValueError('Undeclared config')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('cross_fixed','cross_body'):raise ValueError('Unknown arm')
    if selected_settings is not None:
        for k in DEFAULTS:
            if k in selected_settings and selected_settings[k]!=c[k]:raise ValueError('Frozen refit config mismatch '+k)
    for k in DEFAULTS:
        if k!='arm' and c[k]!=DEFAULTS[k]:raise ValueError('Fixed protocol changed '+k)
    x=np.asarray(x,float); y=np.asarray(y,float)
    query_x=np.asarray(query_x,float); parent=np.asarray(parent,float); query_parent=np.asarray(query_parent,float)
    if x.ndim!=2 or x.shape[1]!=22 or query_x.ndim!=2 or query_x.shape[1]!=22:
        raise ValueError('Exactly 22 fit/query fields required')
    if parent.shape!=(len(x),2) or query_parent.shape!=(len(query_x),2) or not np.isfinite(parent).all() or not np.isfinite(query_parent).all():
        raise ValueError('Matching lawful finite parent predictions required')
    if y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Finite positive fit targets required')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Invalid internal selection labels')
    desired=None if selected_settings is None else int(selected_settings['epochs'])
    limit=8 if c['arm']=='cross_body' else 0
    if desired is not None and not -1<=desired<=limit:raise ValueError('Refit step budget outside fixed arm')
    model,tx,warm=warm_model(c,x,y,names,seed,callback)
    native=native_head(model.net); budget=float(abs(native).sum())
    target=(y[:,1]-model.yc[1])/model.ys[1]; weight=float(model.ys[1]/y[:,1].mean())
    split=split_fit(len(x),seed); curves=[]; best=float('inf'); selected=-1; beststate=None; besthead=None
    def observe(epoch,diagnostics):
        nonlocal best,selected,beststate,besthead
        p=model.predict(x,parent); row={'epoch':epoch,'fit_time_wmape':float(abs(p[:,1]-y[:,1]).sum()/y[:,1].sum()),**diagnostics}
        if selection_y is not None:
            q=model.predict(query_x,query_parent); value=float(abs(q[:,1]-selection_y[:,1]).sum()/selection_y[:,1].sum()); row['selection_time_wmape']=value
            if value<best-1e-8:best=value; selected=epoch; beststate=copy.deepcopy(model.net.state_dict()); besthead=None if model.head is None else model.head.copy()
        curves.append(row)
    observe(-1,{'stage':'native_warm_end','warm_head_L1_budget':budget})
    if desired!=-1:
        with torch.no_grad():D=time_design(model.net,tx).numpy()
        expansion_error=float(abs(model.yc[1]+model.ys[1]*(D@native)-model.predict(x,parent)[:,1]).max())
        if expansion_error>1e-3:raise AssertionError('Original native CP head expansion differs')
        full=solve_bounded_lad(D,target,budget,weight=weight,time_limit=c['lp_time_limit'])
        if full['objective']>weight*np.mean(abs(D@native-target))+1e-7:raise AssertionError('Full head loses feasible warm head')
        model.head=full['beta'].copy(); heads=transfer_solve(D,target,budget,weight,split,time_limit=c['lp_time_limit'])
        observe(0,{'stage':'cross_fixed_full_head','cross_transfer_objective':heads['objective'],'full_head_certificate':full['certificate'],'split_head_certificates':heads['certificates'],'native_expansion_max':expansion_error})
        steps=limit if desired is None else max(0,desired)
        for epoch in range(1,steps+1):
            if callback:callback()
            heads,diag=attempt_step(model,tx,target,budget,weight,split,heads)
            observe(epoch,{'stage':'cross_body',**diag})
            if not diag['accepted']:break
    attempted=sum(r['epoch']>0 for r in curves); accepted=sum(bool(r.get('accepted')) for r in curves)
    if beststate is not None:model.net.load_state_dict(beststate); model.head=besthead
    settings={**c,'epochs':selected if selection_y is not None else desired,'target_order':['Iron','Time'],
              'parent_Iron_retained':True,'current_partition_random_init':True,'old_checkpoint_used':False,
              'budget_semantics':'selected step budget; refit can stop earlier on actual cross fit stagnation',
              'warm_and_body_see_all_fit_labels':True,'not_OOF_teacher_or_new_holdout_or_strict_sample_exclusion':True,
              'query_labels_only_internal_checkpoint_selection':True,'not_complete_implicit_gradient':True}
    diagnostics={'warm':warm,'warm_head_L1_budget':budget,'actual_steps_attempted':attempted,'actual_steps_accepted':accepted,
                 'requested_step_budget':settings['epochs'],'fit_only_stagnation_stop':any(r.get('accepted') is False for r in curves),
                 'split_counts':[len(v) for v in split],'split_ordered_ids_sha256':[hashlib.sha256(v.astype('<i8').tobytes()).hexdigest() for v in split],
                 'row_arrays_saved':False,'new_candidate':False}
    return {'model':model,'prediction':model.predict(query_x,query_parent),'train_prediction':model.predict(x,parent),
            'curves':curves,'selected_settings':settings,'diagnostics':diagnostics}
