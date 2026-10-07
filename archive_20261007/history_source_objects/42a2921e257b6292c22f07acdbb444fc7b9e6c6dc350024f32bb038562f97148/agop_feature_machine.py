"""Fit-local global Laplace RFM, inspired by the author's xRFM algorithm.

Alternates exact kernel ridge solves and numerical-field gradient outer-product
metrics. This has no tree partition, adaptive bandwidth, pretrained artifact,
predictive coding or claim to implement full xRFM / Dream-RSI.
"""
import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

DEFAULTS=dict(metric='full',link='log',origin='direct',max_iterations=6,ridge=.01)


class FitEncoding:
    def __init__(self,x,names):
        if len(names)!=22 or len(set(names))!=22 or 'spout_no' not in names:
            raise ValueError('Expected official fields including nominal spout')
        self.names=list(names);self.cat_index=names.index('spout_no')
        self.num_indices=[i for i in range(22) if i!=self.cat_index]
        x=np.asarray(x,float)
        self.center=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0)
        self.center=np.where(np.isfinite(self.center),self.center,0.)
        filled=np.where(np.isfinite(x),x,self.center)
        q=np.quantile(filled[:,self.num_indices],[.25,.75],axis=0)
        self.scale=np.maximum(q[1]-q[0],1e-6)
        self.levels=np.unique(filled[:,self.cat_index]).tolist()
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=22:raise ValueError('Expected Nx22 fields')
        filled=np.where(np.isfinite(x),x,self.center)
        z=np.clip((filled[:,self.num_indices]-self.center[self.num_indices])/self.scale,-8,8)
        cat=np.zeros((len(x),len(self.levels)+1),dtype=float)
        lookup={v:i for i,v in enumerate(self.levels)}
        for i,v in enumerate(filled[:,self.cat_index]):cat[i,lookup.get(v,len(self.levels))]=1.
        return np.c_[z,cat]


def distance_squared(q,z,M):
    qm=q@M;zm=z@M
    qnorm=np.sum(qm*q,1)[:,None];znorm=np.sum(zm*z,1)[None,:]
    distance=np.maximum(qnorm+znorm-2*qm@z.T,0.)
    # Dot products can turn an identical support point into a tiny positive
    # distance. Resolve only floating-point cancellation, so the self-kernel
    # derivative uses its declared zero subgradient consistently.
    resolution=64*np.finfo(float).eps*np.maximum(qnorm+znorm,1.)
    return np.where(distance<=resolution,0.,distance)


def kernel(q,z,M,bandwidth):
    if not np.isfinite(bandwidth) or bandwidth<=0:raise ValueError('Positive bandwidth required')
    return np.exp(-np.sqrt(distance_squared(q,z,M))/bandwidth)


def kernel_gradient(q,z,M,bandwidth,coefficient):
    """Analytic derivative of K(q,z)@alpha in encoded continuous coordinates.

    Zero-distance terms use the declared zero subgradient of the Laplace cusp,
    including self kernels. This is not a derivative with respect to raw
    clipped inputs, nor a claim to differentiate nominal category identities.
    """
    distance=np.sqrt(distance_squared(q,z,M));K=np.exp(-distance/bandwidth)
    weights=np.zeros_like(distance)
    np.divide(K*coefficient[None,:],distance,out=weights,where=distance>1e-10)
    return ((weights@z)-weights.sum(1)[:,None]*q)@M/bandwidth


def agop_metric(z,M,bandwidth,coefficient,mode,callback=None):
    if mode not in ('full','diagonal','identity'):raise ValueError('Unknown metric mechanism')
    if mode=='identity':return np.eye(z.shape[1]),dict(metric_updated=False,reason='fixed identity control')
    G=np.zeros((21,21))
    for start in range(0,len(z),128):
        if callback:callback()
        gradients=kernel_gradient(z[start:start+128],z,M,bandwidth,coefficient)[:,:21]
        G+=gradients.T@gradients/len(z)
    G=(G+G.T)/2
    amplitude=float(np.diag(G).max())
    if not np.isfinite(G).all():raise FloatingPointError('Nonfinite AGOP')
    if amplitude<=1e-14:return M.copy(),dict(metric_updated=False,reason='zero numerical-field gradient',agop_max_diagonal=amplitude)
    numeric=G/amplitude
    if mode=='diagonal':numeric=np.diag(np.diag(numeric))
    # G is PSD by construction. Fail on material violations instead of hiding
    # them; only roundoff-negative eigenvalues are projected to zero.
    eigenvalues,U=np.linalg.eigh(numeric)
    if eigenvalues.min() < -1e-8:raise FloatingPointError('AGOP lost PSD')
    if eigenvalues.min()<0:numeric=(U*np.maximum(eigenvalues,0))@U.T
    updated=np.eye(z.shape[1]);updated[:21,:21]=numeric
    return updated,dict(metric_updated=True,agop_max_diagonal=amplitude,
        numerical_metric_eigenvalues=np.maximum(eigenvalues,0).tolist(),
        metric_offdiagonal_frobenius=float(np.linalg.norm(numeric-np.diag(np.diag(numeric)))),
        metric_movement=float(np.linalg.norm(updated-M)),nominal_metric_fixed=True)


def solve_predictor(z,target,M,bandwidth,ridge):
    K=kernel(z,z,M,bandwidth)
    # Exact diagonal is k(x,x)=1 even if dot products round to a tiny distance.
    np.fill_diagonal(K,1.)
    A=K+ridge*np.eye(len(z));factor=cho_factor(A,lower=True,check_finite=True)
    coefficient=cho_solve(factor,target,check_finite=True)
    error=float(np.linalg.norm(A@coefficient-target)/(np.linalg.norm(target)+1e-12))
    if error>1e-7 or not np.isfinite(coefficient).all():raise FloatingPointError('Kernel solve failed residual contract')
    return coefficient,dict(linear_solve_relative_residual=error,ridge_diagonal=ridge)


class FeatureMachine:
    def __init__(self,config,prep,z,M,bandwidth,coefficient,center,scale,iteration):
        self.config=config;self.prep=prep;self.z=z;self.M=M;self.bandwidth=bandwidth
        self.coefficient=coefficient;self.center=center;self.scale=scale;self.iteration=iteration
    def predict(self,x,parent=None):
        parent=np.asarray(parent,float)
        if parent.shape!=(len(x),2) or not np.isfinite(parent).all():raise ValueError('Finite matched Nx2 parent required')
        with threadpool_limits(limits=1):
            encoded=self.prep.transform(x);parts=[]
            for start in range(0,len(encoded),128):
                parts.append(kernel(encoded[start:start+128],self.z,self.M,self.bandwidth)@self.coefficient)
            coordinate=self.center+self.scale*(np.concatenate(parts) if parts else np.empty(0))
            time=np.exp(np.clip(coordinate,-10,12)) if self.config['link']=='log' else coordinate
            if self.config['origin']=='residual':time=time+parent[:,1]
            out=parent.copy();out[:,1]=time;return out
    def save(self,path):torch.save({**self.__dict__,'prep':self.prep.__dict__},path)
    @classmethod
    def load(cls,path):
        value=torch.load(path,map_location='cpu',weights_only=False)
        prep=FitEncoding.__new__(FitEncoding);prep.__dict__.update(value.pop('prep'))
        return cls(prep=prep,**value)


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection OR fixed refit, never both')
    c={**DEFAULTS,**config}
    if c['metric'] not in ('full','diagonal','identity') or c['link'] not in ('log','physical') or c['origin'] not in ('direct','residual'):
        raise ValueError('Unknown RFM mechanism')
    if c['origin']=='residual' and c['link']!='physical':raise ValueError('Physical residual cannot be logged')
    if not 1<=int(c['max_iterations'])<=6 or c['ridge']!=.01:raise ValueError('No undeclared iteration/penalty grid')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<4 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2) or not all(np.isfinite(v).all() for v in (y,parent,query_parent)) or (y<=0).any():
        raise ValueError('Invalid positive fit data or parent')
    if selected_settings is not None:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Fixed refit changed recipe')
        iterations=int(selected_settings['epochs'])
        if not 0<=iterations<=c['max_iterations']:raise ValueError('Invalid chosen iteration')
    else:
        iterations=int(c['max_iterations']);selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Invalid inner labels')
    with threadpool_limits(limits=1):
        prep=FitEncoding(x,names);z=prep.transform(x);M=np.eye(z.shape[1])
        d=np.sqrt(distance_squared(z,z,M));pairs=d[np.triu_indices(len(z),1)];positive=pairs[pairs>1e-10]
        bandwidth=float(np.median(positive)) if len(positive) else 1.
        target=y[:,1]-parent[:,1] if c['origin']=='residual' else y[:,1]
        coordinate=np.log(target) if c['link']=='log' else target
        center=0. if c['origin']=='residual' else float(np.median(coordinate))
        scale=max(float(coordinate.std()),1e-4);normalized=(coordinate-center)/scale
        curves=[];best=float('inf');best_epoch=0;chosen=None;next_trace={}
        for epoch in range(iterations+1):
            if callback:callback()
            coefficient=np.zeros(len(z));solve_trace={}
            if epoch:coefficient,solve_trace=solve_predictor(z,normalized,M,bandwidth,c['ridge'])
            model=FeatureMachine(c,prep,z,M.copy(),bandwidth,coefficient,center,scale,epoch)
            fit=model.predict(x,parent);row=dict(epoch=epoch,fit_time_mae=float(np.abs(fit[:,1]-y[:,1]).mean()),
                fit_rows=len(x),bandwidth=bandwidth,metric_trace=float(np.trace(M)),
                nominal_metric_fixed=True,query_labels_used_for_fit=False)
            row.update(solve_trace);row.update(next_trace)
            if selection_y is not None:
                mae=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae']=mae
                if mae<best-1e-7:best=mae;best_epoch=epoch;chosen=model
            curves.append(row)
            if epoch and epoch<iterations:M,next_trace=agop_metric(z,M,bandwidth,coefficient,c['metric'],callback)
        if chosen is not None:model=chosen
        settings={**c,'epochs':best_epoch if selection_y is not None else iterations,
            'target_order':['Iron','Time'],'Iron_unchanged':True,'current_fit_metric_and_support_rebuilt':True,
            'AGOP_samples_are_fit_only':True,'linear_solver_exact':True,'constant_bandwidth_fit_only':True,
            'full_xRFM_or_Dream_RSI':False,'no_PC':True,'seed_unused_deterministic_method':True}
        return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
            selected_settings=settings,curves=curves)
