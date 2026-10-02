"""Fit-bound frozen expert bases with anchored physical-risk output adaptation.

Current-fit supervised checkpoints only. This is a convex readout experiment,
not a frozen full W07 parent, label-independent representation, PC or RL.
"""
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve
from threadpoolctl import threadpool_limits
from expert_residual_gp import FitFeatures
DEFAULTS=dict(risk='lad',origin='member',aggregation='median',penalty=.01,max_iterations=200)

def design(group,center,scale):
    z=np.clip((group-center)/scale,-8,8)/np.sqrt(group.shape[1])
    return np.c_[np.ones(len(z)),z]

def solve_head(z,target,risk='lad',penalty=.01,max_iterations=200,callback=None):
    z=np.asarray(z,float);target=np.asarray(target,float);n,p=z.shape
    if target.shape!=(n,) or not np.isfinite(z).all() or not np.isfinite(target).all():raise ValueError('Invalid readout input')
    if risk not in ('lad','ridge','frozen') or penalty!=.01 or not 1<=int(max_iterations)<=200:raise ValueError('Declared risk/penalty/budget only')
    diag=np.ones(p);diag[0]=1e-4
    w=np.zeros(p);trace=[]
    def report(iteration,e=None,u=None,dual=None,converged=False):
        r=z@w-target
        row=dict(iteration=iteration,objective=float((np.abs(r).mean() if risk=='lad' else .5*np.mean(r*r))+.5*penalty*np.dot(diag*w,w)),physical_residual_normalized_mae=float(abs(r).mean()),coefficient_norm=float(np.linalg.norm(w)),fit_rows=n)
        if e is not None:
            primal=r+e
            stationarity=penalty*diag*w+z.T@u/n
            row.update(primal_residual=float(np.linalg.norm(primal)),dual_residual=float(dual),stationarity=float(np.linalg.norm(stationarity)),converged=bool(converged))
        trace.append(row)
    report(0)
    if callback:callback()
    if risk=='frozen':return w,trace
    chol=cho_factor(z.T@z+n*penalty*np.diag(diag),lower=True,check_finite=False)
    if risk=='ridge':
        w=cho_solve(chol,z.T@target,check_finite=False);report(1);trace[-1]['normal_equation_residual']=float(np.linalg.norm(z.T@(z@w-target)/n+penalty*diag*w));return w,trace
    # Scaled ADMM for min sum|e| + n*lambda/2 * w'Dw, Zw+e=target.
    # rho=1; dual variable u, no query truth enters any step.
    e=target.copy();u=np.zeros(n)
    for i in range(1,int(max_iterations)+1):
        if callback:callback()
        w=cho_solve(chol,z.T@(target-e-u),check_finite=False)
        zw=z@w;old=e.copy();r=target-zw-u
        e=np.sign(r)*np.maximum(abs(r)-1.,0.);u+=zw+e-target
        primal=float(np.linalg.norm(zw+e-target));dual=float(np.linalg.norm(z.T@(e-old)))
        pt=1e-5*(np.sqrt(n)+max(np.linalg.norm(zw),np.linalg.norm(e),np.linalg.norm(target)))
        dt=1e-5*(np.sqrt(p)+np.linalg.norm(z.T@u))
        done=primal<=pt and dual<=dt;report(i,e,u,dual,done)
        if done:break
    return w,trace

class ConvexReadoutModel:
    def __init__(self,config,features,coefficients,target_scale):
        self.config=config;self.features=features;self.coefficients=coefficients;self.target_scale=target_scale
    def member_values(self,x):
        groups=self.features.raw_groups(x);out=[]
        for g,c,s,w in zip(groups,self.features.centers,self.features.scales,self.coefficients):
            delta=design(g,c,s)@w*self.target_scale
            out.append(g[:,-1]+delta if self.config['origin']=='member' else delta)
        return np.column_stack(out)
    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():raise ValueError('Matching finite Nx2 parent required')
        with threadpool_limits(limits=1):
            members=self.member_values(x);p=np.median(members,axis=1) if self.config['aggregation']=='median' else members.mean(1)
            out=np.asarray(parent,float).copy();out[:,1]=p if self.config['origin']=='member' else parent[:,1]+p
            return out
    def save(self,path):
        torch.save(dict(config=self.config,features=self.features.export(),coefficients=self.coefficients,target_scale=self.target_scale),path)
    @classmethod
    def load(cls,path):
        state=torch.load(path,map_location='cpu',weights_only=False);state['features']=FitFeatures.restore(state['features']);return cls(**state)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection OR frozen refit')
    c={**DEFAULTS,**config}
    if selected_settings is not None:
        for k in DEFAULTS:c[k]=selected_settings.get(k,c[k])
    allowed=set(DEFAULTS)|{'warm_entries','fit_idx','query_idx'}
    if set(c)-allowed or c['origin'] not in ('member','residual') or c['aggregation'] not in ('median','mean') or c['risk'] not in ('lad','ridge','frozen') or c['penalty']!=.01 or not 1<=int(c['max_iterations'])<=200:raise ValueError('Unknown/fixed configuration')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2) or not all(np.isfinite(v).all() for v in (y,parent,query_parent)) or (y[:,1]<=0).any():raise ValueError('Invalid fit/query scope')
    features=FitFeatures({**config,'representation':'warm'},x,query_x,names,seed)
    scale=max(float(y[:,1].std()),1e-4);coeff=[];traces=[]
    with threadpool_limits(limits=1):
        for i,(g,center,s) in enumerate(zip(features.raw_groups(x),features.centers,features.scales)):
            z=design(g,center,s);base=g[:,-1] if c['origin']=='member' else parent[:,1]
            w,t=solve_head(z,(y[:,1]-base)/scale,c['risk'],c['penalty'],c['max_iterations'],callback)
            coeff.append(w);traces.append(dict(expert=i,features=g.shape[1],trace=t))
    clean={k:c[k] for k in DEFAULTS};model=ConvexReadoutModel(clean,features,coeff,scale)
    pred=model.predict(query_x,query_parent);train=model.predict(x,parent)
    settings={**clean,'epochs':1,'target_order':['Iron','Time'],'warm_expert_count':len(coeff),'all_encoder_parameters_frozen':True,'physical_Time_risk':True,'optimizer_iteration_not_training_epoch':True,'selection_labels_used_for_learning_or_checkpoint':False,'query_labels_used_for_refit':False,'not_full_W07_subset':True,'no_PC_in_this_branch':True,'full_Dream_RSI_RRSI':False}
    curve=dict(epoch=1,fit_Time_mae=float(abs(train[:,1]-y[:,1]).mean()),fit_target_scale=scale,fit_rows=len(x),member_optimizer_traces=traces,query_labels_used_for_training=False)
    return dict(model=model,prediction=pred,train_prediction=train,selected_settings=settings,curves=[curve])
