"""Independent-origin, convex smooth regression in fixed spline coordinates.

The name is the runner's historical plug-in interface; this is NOT a neural net.
Only training rows fit knots, categorical vocabulary, scaling, and smoothing.
"""
import hashlib
import math
import time
import numpy as np
from scipy.linalg import block_diag, solve as linear_solve
from scipy.optimize import minimize
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits

FEATURES = ['total_press_diff','upper_press_diff','lower_press_diff',
    'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
    'air_press_ratio','spout_no','coke_rate']
PAIRS = [('coal_rate','all_quality'),('lower_press_diff','coke_rate'),
         ('upper_press_diff','coke_rate')]
DEFAULTS = dict(target_scope='time', loss='smooth_absolute', representation='product',
    input_features=FEATURES, n_knots=4, degree=3, epsilon=.0001,
    alphas=[.000001,.00001,.0001,.001,.01,.1], inner_fraction=.2,
    maxiter=4000, gtol=1e-7, ridge=1e-8, log_weighting='uniform')

def validate_recipe(recipe):
    if set(recipe)-set(DEFAULTS): raise ValueError('Unknown fields')
    p={**DEFAULTS,**recipe}
    if p['target_scope']!='time' or p['input_features']!=FEATURES: raise ValueError('Frozen Time features required')
    if p['loss'] not in ('squared','smooth_absolute'): raise ValueError('Unknown loss')
    if p['log_weighting'] not in ('uniform','target'): raise ValueError('Unknown training log weights')
    if p['representation'] not in ('product','tensor'): raise ValueError('Unknown representation')
    for key in ('n_knots','degree','maxiter'):
        if isinstance(p[key],bool) or not isinstance(p[key],int) or p[key]<1: raise ValueError(key)
    if p['n_knots']<2: raise ValueError('Need at least two knots')
    for key in ('epsilon','inner_fraction','gtol','ridge'):
        if not np.isfinite(p[key]) or p[key]<=0: raise ValueError(key)
    if p['inner_fraction']>=.5: raise ValueError('Invalid inner fraction')
    if not p['alphas'] or any(not np.isfinite(v) or v<=0 for v in p['alphas']): raise ValueError('Invalid smoothing grid')
    if p['alphas']!=sorted(set(p['alphas'])): raise ValueError('Grid must be unique and sorted')
    return p

def digest(*arrays):
    h=hashlib.sha256()
    for v in arrays:
        a=np.ascontiguousarray(v); h.update(str((a.shape,a.dtype.str)).encode()); h.update(a.tobytes())
    return h.hexdigest()

class Basis:
    def __init__(self,p): self.p=p
    def fit(self,x):
        self.center=x.mean(0); self.scale=np.maximum(x.std(0),1e-8)
        z=(x-self.center)/self.scale
        self.blocks=[]; self.penalties=[]; self.dimensions=[]
        def spline(values,desc):
            sp=SplineTransformer(n_knots=self.p['n_knots'],degree=self.p['degree'],
                include_bias=True,knots='quantile',extrapolation='linear').fit(values[:,None])
            # Last coefficient fixed at zero removes the partition-of-unity null direction.
            b=sp.transform(values[:,None])[:,:-1]; mean=b.mean(0)
            k=b.shape[1]; d=np.diff(np.eye(k+1),n=2,axis=0)[:,:k]
            return (sp,mean), b-mean, d
        self.marginal={}
        for i,name in enumerate(FEATURES):
            if name=='spout_no':
                levels=np.unique(x[:,i]); b=(x[:,i,None]==levels[None,1:]).astype(float)
                mean=b.mean(0); self.blocks.append(('category',i,levels,mean))
                self.dimensions.append(b.shape[1]); self.penalties.append(np.zeros((0,b.shape[1])))
            else:
                obj,b,d=spline(z[:,i],name); self.marginal[i]=obj
                self.blocks.append(('spline',i,obj)); self.dimensions.append(b.shape[1]);self.penalties.append(d)
        for na,nb in PAIRS:
            i,j=FEATURES.index(na),FEATURES.index(nb)
            if self.p['representation']=='product':
                obj,b,d=spline(z[:,i]*z[:,j],na+'*'+nb)
                self.blocks.append(('product',i,j,obj))
            else:
                sa,ma=self.marginal[i]; sb,mb=self.marginal[j]
                a=sa.transform(z[:,i,None])[:,:-1]-ma; c=sb.transform(z[:,j,None])[:,:-1]-mb
                ka,kb=a.shape[1],c.shape[1]; b=(a[:,:,None]*c[:,None,:]).reshape(len(x),-1)
                da=np.diff(np.eye(ka+1),n=2,axis=0)[:,:ka]
                db=np.diff(np.eye(kb+1),n=2,axis=0)[:,:kb]
                d=np.vstack([np.kron(da,np.eye(kb)),np.kron(np.eye(ka),db)])
                self.blocks.append(('tensor',i,j))
            self.dimensions.append(b.shape[1]);self.penalties.append(d)
        raw=self.raw(x); self.output_mean=raw.mean(0); self.output_scale=np.maximum(raw.std(0),1e-8)
        penalty=block_diag(*self.penalties)
        self.penalty=np.c_[np.zeros(len(penalty)),penalty/self.output_scale]
        return self
    def raw(self,x):
        z=(x-self.center)/self.scale; parts=[]
        for block in self.blocks:
            kind=block[0]
            if kind=='category':
                _,i,levels,mean=block
                if not np.isin(x[:,i],levels).all(): raise ValueError('Unseen category; do not infer vocabulary from evaluation')
                b=(x[:,i,None]==levels[None,1:]).astype(float)-mean
            elif kind in ('spline','product'):
                if kind=='spline': _,i,(sp,m)=block; v=z[:,i]
                else: _,i,j,(sp,m)=block;v=z[:,i]*z[:,j]
                b=sp.transform(v[:,None])[:,:-1]-m
            else:
                _,i,j=block;sa,ma=self.marginal[i];sb,mb=self.marginal[j]
                a=sa.transform(z[:,i,None])[:,:-1]-ma;c=sb.transform(z[:,j,None])[:,:-1]-mb
                b=(a[:,:,None]*c[:,None,:]).reshape(len(x),-1)
            parts.append(b)
        return np.concatenate(parts,axis=1)
    def transform(self,x):
        b=self.raw(x)
        return np.c_[np.ones(len(x)),(b-self.output_mean)/self.output_scale]

def objective(beta,A,t,P,alpha,p):
    error=A@beta-t
    weights=p.get('_train_weights',np.ones(len(t)))
    if p['loss']=='squared': value=.5*np.mean(weights*error**2); derivative=weights*error
    else:
        length=np.sqrt(error**2+p['epsilon']**2)
        value=np.mean(weights*(length-p['epsilon'])); derivative=weights*error/length
    d=P@beta
    value+=.5*alpha*np.dot(d,d)+.5*p['ridge']*np.dot(beta[1:],beta[1:])
    grad=A.T@derivative/len(t)+alpha*P.T@d
    grad[1:]+=p['ridge']*beta[1:]
    return float(value),grad

def solve(A,t,P,alpha,p):
    start=np.zeros(A.shape[1]);start[0]=np.median(t)
    regularizer=alpha*P.T@P+np.diag([0.]+[p['ridge']]*(A.shape[1]-1))
    def hessian(beta,*unused):
        error=A@beta-t
        curvature=np.ones(len(t)) if p['loss']=='squared' else p['epsilon']**2/(error**2+p['epsilon']**2)**1.5
        curvature=curvature*p.get('_train_weights',np.ones(len(t)))
        return A.T@(curvature[:,None]*A)/len(t)+regularizer
    result=minimize(objective,start,args=(A,t,P,alpha,p),method='trust-exact',jac=True,hess=hessian,
        options=dict(maxiter=p['maxiter'],gtol=p['gtol']))
    val,grad=objective(result.x,A,t,P,alpha,p)
    polish=[]
    # Trust-region actual/predicted reduction can round to zero near the optimum.
    # Refine the stationarity equation without relaxing its tolerance or loss.
    for iteration in range(20):
        if np.max(np.abs(grad))<=p['gtol']:break
        step=linear_solve(hessian(result.x),-grad,assume_a='pos')
        accepted=False
        for factor in (1.,.5,.25,.125,.0625):
            trial=result.x+factor*step;tv,tg=objective(trial,A,t,P,alpha,p)
            if tv<=val+1e-14 and np.max(np.abs(tg))<np.max(np.abs(grad)):
                result.x=trial;val,grad=tv,tg;accepted=True
                polish.append(dict(iteration=iteration+1,factor=factor,objective=tv,gradient_inf=float(np.max(np.abs(tg)))))
                break
        if not accepted:break
    # Small objective change alone is insufficient: report and enforce stationarity.
    stationarity=float(np.max(np.abs(grad)))
    if stationarity>p['gtol']*2 or not np.isfinite(result.x).all():
        raise RuntimeError(f'Convex solver incomplete: {result.message}; gradient={stationarity}')
    return result.x,dict(success=stationarity<=p['gtol']*2,trust_success=bool(result.success),
        message=str(result.message),iterations=int(result.nit),polish=polish,
        objective=val,gradient_inf=stationarity,alpha=alpha,parameters=len(result.x))

def fit_predict(recipe,X_train,y_train,X_eval,seed=260927,feature_names=None):
    started=time.perf_counter();p=validate_recipe(recipe)
    x,y,xe=[np.asarray(a,float) for a in (X_train,y_train,X_eval)]
    if x.ndim!=2 or xe.ndim!=2 or x.shape[1]!=xe.shape[1] or y.shape!=(len(x),2): raise ValueError('Shape mismatch')
    if len(x)<30 or not len(xe) or not all(np.isfinite(a).all() for a in (x,y,xe)) or (y<=0).any(): raise ValueError('Invalid data')
    if feature_names is None or len(feature_names)!=x.shape[1] or len(set(feature_names))!=len(feature_names): raise ValueError('Names required')
    ids=[feature_names.index(n) for n in FEATURES]; x=x[:,ids];xe=xe[:,ids]
    order=np.random.default_rng(seed).permutation(len(x));nstop=math.ceil(len(x)*p['inner_fraction'])
    stop,train=order[:nstop],order[nstop:]
    with threadpool_limits(limits=1):
        basis=Basis(p).fit(x[train]);A=basis.transform(x[train]);S=basis.transform(x[stop]);scale=y[train,1].mean()
        path=[]
        opt={**p,'_train_weights':y[train,1]/scale if p['log_weighting']=='target' else np.ones(len(train))}
        for alpha in p['alphas']:
            beta,m=solve(A,np.log(y[train,1]/scale),basis.penalty,alpha,opt)
            m.update(train_normalized_mae=float(np.mean(abs(np.exp(A@beta)-y[train,1]/scale))),
                inner_stop_normalized_mae=float(np.mean(abs(np.exp(S@beta)-y[stop,1]/scale))))
            path.append(m)
        # Tie-break stronger smoothing; fixed grid evaluated only inside training.
        chosen=min(path,key=lambda r:(r['inner_stop_normalized_mae'],-r['alpha']))
        final=Basis(p).fit(x);A=final.transform(x);scale=y[:,1].mean()
        opt={**p,'_train_weights':y[:,1]/scale if p['log_weighting']=='target' else np.ones(len(y))}
        beta,m=solve(A,np.log(y[:,1]/scale),final.penalty,chosen['alpha'],opt)
        pv=np.exp(final.transform(xe)@beta)*scale;pt=np.exp(A@beta)*scale
    if not np.isfinite(pv).all() or (pv<=0).any() or (pt<=0).any(): raise ValueError('Invalid raw-scale predictions; no silent clipping')
    pred=np.tile(np.median(y,axis=0),(len(xe),1));pred[:,1]=pv
    fitted=np.tile(np.median(y,axis=0),(len(x),1));fitted[:,1]=pt
    return pred,dict(recipe=p,seed=seed,train_predictions=fitted,inner_path=path,
        selected_alpha=chosen['alpha'],inner_train_indices=train.tolist(),inner_stop_indices=stop.tolist(),
        fitted_state_sha256=digest(beta,final.center,final.scale,final.output_mean,final.output_scale),
        preprocessing_sha256=digest(final.transform(x)),basis_dimensions=final.dimensions,
        fit_count=len(path)+1,solver=m,evaluation_labels_used=False,evaluation_features_used_for_fitting=False,
        algorithm='Positive multiplicative main/pair model via convex regression of log target in spline coordinates',
        training_weight_semantics='Training label / training mean; fixed weights, first-order raw MAE approximation only' if p['log_weighting']=='target' else 'Uniform log loss; not raw WMAPE optimization',
        smooth_absolute_log_error_bound=p['epsilon'],output_scale=scale,
        main_pair_fit='joint',runtime_seconds=time.perf_counter()-started)
