"""Sparse absolute-risk expert readouts with native LP certificates.

New L1 coefficient support selection, not an exact repair of old quadratic LAD.
Only current-fit supervised bases and labels. Query truth never fits the LP.
"""
import warnings
import numpy as np
import torch
from scipy import sparse
from scipy.optimize import linprog,OptimizeWarning
from threadpoolctl import threadpool_limits
from expert_residual_gp import FitFeatures
from warm_convex_readout import design
DEFAULTS=dict(representation='warm',basis='hidden',origin='member',penalty='sparse')

def fit_lp(z,target,penalty='sparse',callback=None):
    z=np.asarray(z,float);target=np.asarray(target,float);n,p=z.shape;d=p-1
    if n<2 or target.shape!=(n,) or not np.isfinite(z).all() or not np.isfinite(target).all() or penalty not in ('sparse','none'):raise ValueError('Invalid sparse readout scope')
    if callback:callback()
    slope_penalty=.01 if penalty=='sparse' else 0.
    Z=sparse.csr_matrix(z);I=sparse.eye(n,format='csr');empty=sparse.csr_matrix((n,d))
    row1=sparse.hstack([Z,-I,empty],format='csr');row2=sparse.hstack([-Z,-I,empty],format='csr')
    D=sparse.hstack([sparse.csr_matrix((d,1)),sparse.eye(d,format='csr')],format='csr')
    ez=sparse.csr_matrix((d,n));ed=sparse.eye(d,format='csr')
    A=sparse.vstack([row1,row2,sparse.hstack([D,ez,-ed]),sparse.hstack([-D,ez,-ed])],format='csr')
    rhs=np.r_[target,-target,np.zeros(2*d)];cost=np.r_[np.zeros(p),np.full(n,1/n),np.full(d,slope_penalty)]
    # Native HiGHS is already supplied by scipy. No downloads or external weights.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
        result=linprog(cost,A_ub=A,b_ub=rhs,bounds=[(None,None)]*p+[(0,None)]*(n+d),method='highs',options=dict(threads=1,maxiter=10000,time_limit=60.,primal_feasibility_tolerance=1e-7,dual_feasibility_tolerance=1e-7))
    if callback:callback()
    if not result.success:raise RuntimeError('Readout LP nonoptimal: '+result.message)
    solution=result.x;w=solution[:p];slack=rhs-A@solution;violation=max(0.,float((-slack).max()))
    physical_objective=float(abs(z@w-target).mean()+slope_penalty*abs(w[1:]).sum())
    dual=float(rhs@result.ineqlin.marginals);gap=float(result.fun-dual)
    stationarity=cost-A.T@result.ineqlin.marginals-result.lower.marginals-result.upper.marginals
    kkt=float(np.max(abs(stationarity)));complementarity=float(np.max(abs(slack*result.ineqlin.marginals)))
    if violation>1e-6 or abs(physical_objective-result.fun)>1e-6 or abs(gap)>1e-6 or kkt>1e-6 or complementarity>1e-6:raise RuntimeError('Readout LP certificate mismatch')
    return w,dict(solver='scipy-native HiGHS',success=True,status=int(result.status),iterations=int(result.nit),time_limit_seconds=60.,max_iterations=10000,threads=1,objective=float(result.fun),primal_objective=physical_objective,dual_objective=dual,duality_gap=gap,max_constraint_violation=violation,stationarity_max=kkt,complementarity_max=complementarity,nonzero_slopes=int(np.count_nonzero(abs(w[1:])>1e-8)),slopes=d,coefficient_norm=float(np.linalg.norm(w)),fit_rows=n,penalty_kind=penalty,intercept_unpenalized=True)

class SparseReadoutModel:
    def __init__(self,config,features,centers,scales,coefficients,target_scale,raw_anchor):
        self.config=config;self.features=features;self.centers=centers;self.scales=scales;self.coefficients=coefficients;self.target_scale=target_scale;self.raw_anchor=raw_anchor
    def groups(self,x):
        g=self.features.raw_groups(x)
        return [a[:,-1:] for a in g] if self.config['basis']=='prediction' else g
    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():raise ValueError('Matching finite parent required')
        original=self.features.raw_groups(x);groups=self.groups(x);members=[]
        with threadpool_limits(limits=1):
            for i,(g,c,s,w) in enumerate(zip(groups,self.centers,self.scales,self.coefficients)):
                delta=design(g,c,s)@w*self.target_scale
                if self.config['origin']=='member':delta+=original[i][:,-1] if self.config['representation']=='warm' else self.raw_anchor
                members.append(delta)
            value=np.median(np.column_stack(members),axis=1);out=np.asarray(parent,float).copy()
            out[:,1]=value if self.config['origin']=='member' else parent[:,1]+value
            return out
    def save(self,path):
        state={**self.__dict__,'features':self.features.export()};torch.save(state,path)
    @classmethod
    def load(cls,path):
        state=torch.load(path,map_location='cpu',weights_only=False);state['features']=FitFeatures.restore(state['features']);return cls(**state)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection OR frozen refit')
    c={**DEFAULTS,**config}
    if selected_settings is not None:
        for key in DEFAULTS:c[key]=selected_settings.get(key,c[key])
    if set(c)-(set(DEFAULTS)|{'warm_entries','fit_idx','query_idx'}) or c['representation'] not in ('warm','raw') or c['basis'] not in ('hidden','prediction') or c['origin'] not in ('member','residual') or c['penalty'] not in ('sparse','none') or (c['representation']=='raw' and c['basis']!='hidden'):raise ValueError('Unknown fixed recipe')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2) or not all(np.isfinite(v).all() for v in (y,parent,query_parent)) or (y[:,1]<=0).any():raise ValueError('Invalid fit/query scope')
    features=FitFeatures({**config,'representation':c['representation']},x,query_x,names,seed);original=features.raw_groups(x)
    groups=[g[:,-1:] for g in original] if c['basis']=='prediction' else original
    centers=[g.mean(0) for g in groups];scales=[np.maximum(g.std(0),1e-4) for g in groups]
    target_scale=max(float(y[:,1].std()),1e-4);raw_anchor=float(np.median(y[:,1]));coeff=[];status=[]
    with threadpool_limits(limits=1):
        for i,(g,center,s) in enumerate(zip(groups,centers,scales)):
            base=(original[i][:,-1] if c['representation']=='warm' else raw_anchor) if c['origin']=='member' else parent[:,1]
            w,st=fit_lp(design(g,center,s),(y[:,1]-base)/target_scale,c['penalty'],callback);coeff.append(w);status.append(dict(expert=i,features=g.shape[1],**st))
    clean={k:c[k] for k in DEFAULTS};model=SparseReadoutModel(clean,features,centers,scales,coeff,target_scale,raw_anchor)
    train=model.predict(x,parent);pred=model.predict(query_x,query_parent)
    settings={**clean,'epochs':1,'target_order':['Iron','Time'],'warm_experts':len(features.checkpoints),'all_network_parameters_frozen':True,'selection_labels_used_for_optimizer_or_model_choice':False,'query_labels_used_for_refit':False,'not_exact_old_quadratic_risk':True,'no_PC_in_this_branch':True,'full_Dream_RSI_RRSI':False}
    curve=dict(epoch=1,fit_Time_mae=float(abs(train[:,1]-y[:,1]).mean()),target_scale=target_scale,fit_rows=len(x),head_LP_certificates=status,query_labels_used_for_training=False)
    return dict(model=model,prediction=pred,train_prediction=train,selected_settings=settings,curves=[curve])
