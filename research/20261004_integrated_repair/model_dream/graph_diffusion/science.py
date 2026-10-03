"""Independent raw-Time screened graph regression and exact one-hop control.

No parent, selection label, query feature, test data, external weight or network
is accepted by fit(). Numeric imports occur only when explicitly invoked.
"""
import math

FIXED={'neighbors':16,'screening':1.,'solve_relative_residual_max':1e-9,
       'objective':'degree_weighted_squared_raw_Time_plus_graph_energy',
       'preprocess':'fit_median_IQR_tanh_and_nominal_spout',
       'query_extension':'onehop_frozen_graph_support_no_query_fit'}


def backend():
    import numpy as np
    from scipy.spatial.distance import cdist
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    return np,cdist,sparse,spsolve


class Prep:
    def __init__(self,x,names):
        np,_,_,_=backend()
        if len(names)!=22 or len(set(names))!=22 or names.count('spout_no')!=1:
            raise ValueError('Exact named22 including nominalspout')
        self.names=list(names);self.cat=names.index('spout_no')
        self.num=[i for i in range(22) if i!=self.cat]
        if not np.isfinite(x[:,self.cat]).all():raise ValueError('Finite nominal category')
        self.levels=np.unique(x[:,self.cat])
        z=np.where(np.isfinite(x[:,self.num]),x[:,self.num],np.nan)
        self.center=np.nanmedian(z,axis=0)
        self.center=np.where(np.isfinite(self.center),self.center,0.)
        z=np.where(np.isfinite(z),z,self.center)
        self.scale=np.maximum(np.quantile(z,.75,axis=0)-np.quantile(z,.25,axis=0),1e-6)
    def transform(self,x):
        np,_,_,_=backend();x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=22:raise ValueError('Raw22 schema')
        z=x[:,self.num];z=np.where(np.isfinite(z),z,self.center)
        numeric=np.tanh((z-self.center)/(2*self.scale))
        cat=x[:,self.cat,None]==self.levels[None,:]
        return np.c_[numeric,cat,~cat.any(1)].astype(float)


def build_graph(z):
    np,cdist,sparse,_=backend();n=len(z);k=FIXED['neighbors']
    if n<=k:raise ValueError('More than16 currentfit rows')
    d=cdist(z,z,'sqeuclidean');np.fill_diagonal(d,np.inf)
    radius=np.partition(d,k-1,axis=1)[:,k-1]
    bandwidth=np.maximum(np.sqrt(radius),1e-6)
    # Include all tied kth neighbors; no row-index tiebreak information path.
    support=d<=radius[:,None]+1e-12
    support=support|support.T;np.fill_diagonal(support,False)
    rows,cols=np.nonzero(support)
    weights=np.exp(-d[rows,cols]/(bandwidth[rows]*bandwidth[cols]))
    w=sparse.csr_matrix((weights,(rows,cols)),shape=(n,n))
    degree=np.asarray(w.sum(axis=1)).ravel()
    if not np.isfinite(degree).all() or (degree<=0).any():raise ValueError('Positive graphdegree')
    p=sparse.diags(1/degree)@w
    return p,degree,bandwidth


class Model:
    def __init__(self,prep,z,bandwidth,values,fit_ids,arm,certificate):
        self.prep=prep;self.z=z;self.bandwidth=bandwidth;self.values=values
        self.fit_ids=tuple(fit_ids);self.arm=arm;self.certificate=certificate
    def predict(self,query_x,query_ids,*,allow_training_self_eval=False):
        np,cdist,_,_=backend();ids=list(query_ids)
        x=np.asarray(query_x,float)
        if not ids or len(ids)!=len(x) or len(set(ids))!=len(ids):raise ValueError('Exact nonempty queryrow ids')
        overlap=set(ids)&set(self.fit_ids)
        if overlap and not allow_training_self_eval:
            raise ValueError('Internal/outer/query rows exclude ALL currentfit labels')
        z=self.prep.transform(x);d=cdist(z,self.z,'sqeuclidean')
        radius=np.partition(d,FIXED['neighbors']-1,axis=1)[:,FIXED['neighbors']-1]
        sigma=np.maximum(np.sqrt(radius),1e-6)
        support=d<=radius[:,None]+1e-12
        logw=np.where(support,-d/(sigma[:,None]*self.bandwidth[None,:]),-np.inf)
        logw=logw-np.max(logw,axis=1,keepdims=True)
        w=np.exp(logw)
        w=w/w.sum(axis=1,keepdims=True)
        # Row-local reduction avoids BLAS batch/order changing summation path.
        out=(w*self.values[None,:]).sum(axis=1)
        if not np.isfinite(out).all() or (out<=0).any():raise ValueError('Positive finite Time')
        return out
    def state(self):
        return dict(schema='screened_raw_Time_graph_v1',fixed=dict(FIXED),arm=self.arm,
                    fit_ids=list(self.fit_ids),names=self.prep.names,cat=self.prep.cat,
                    num=self.prep.num,levels=self.prep.levels.tolist(),center=self.prep.center.tolist(),
                    scale=self.prep.scale.tolist(),z=self.z.tolist(),bandwidth=self.bandwidth.tolist(),
                    values=self.values.tolist(),certificate=dict(self.certificate))
    @classmethod
    def restore(cls,state):
        np,_,_,_=backend()
        if state['schema']!='screened_raw_Time_graph_v1' or state['fixed']!=FIXED:
            raise ValueError('Exact source-boundgraph schema')
        p=Prep.__new__(Prep)
        for name in ('names','cat','num'):setattr(p,name,state[name])
        for name in ('levels','center','scale'):setattr(p,name,np.asarray(state[name]))
        z=np.asarray(state['z']);band=np.asarray(state['bandwidth']);values=np.asarray(state['values']);n=len(state['fit_ids'])
        if (n<=16 or len(set(state['fit_ids']))!=n or len(p.names)!=22 or len(set(p.names))!=22
                or p.names.count('spout_no')!=1 or p.cat!=p.names.index('spout_no')
                or p.num!=[i for i in range(22) if i!=p.cat] or p.center.shape!=(21,) or p.scale.shape!=(21,)
                or p.levels.ndim!=1 or len(p.levels)==0 or len(np.unique(p.levels))!=len(p.levels)
                or z.shape!=(n,22+len(p.levels)) or band.shape!=(n,) or values.shape!=(n,)
                or state['arm'] not in ('onehop_raw_labels','screened_multihop_labels')):
            raise ValueError('Exact persistedfitgraph/prep dimensions')
        if any(not np.isfinite(v).all() for v in (p.center,p.scale,p.levels,z,band,values)) or (p.scale<=0).any() or (band<=0).any() or (values<=0).any():
            raise ValueError('Finite positive persistedfitgraph state')
        return cls(p,z,band,values,
                   state['fit_ids'],state['arm'],state['certificate'])


def fit(*,fit_x,fit_time,names,fit_ids,arm):
    np,_,sparse,spsolve=backend()
    if arm not in ('onehop_raw_labels','screened_multihop_labels'):raise ValueError('Fixed structuralarms')
    x=np.asarray(fit_x,float);y=np.asarray(fit_time,float);ids=list(fit_ids)
    if x.ndim!=2 or x.shape[1]!=22 or y.shape!=(len(x),) or len(ids)!=len(x) or len(set(ids))!=len(ids):
        raise ValueError('Aligned unique currentfit only')
    if not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive native-minute raw labels')
    prep=Prep(x,names);z=prep.transform(x);p,degree,bandwidth=build_graph(z)
    if arm=='onehop_raw_labels':f=y.copy();residual=0.;solves=0
    else:
        # Resolvent = .5 sum_{m>=0}(.5P)^m. Positive label propagation
        # with unit screening; constants preserved, no learned parent residual.
        matrix=2*sparse.eye(len(y),format='csr')-p
        f=spsolve(matrix,y)
        residual=float(np.linalg.norm(matrix@f-y)/max(1.,np.linalg.norm(y)))
        solves=1
        if not math.isfinite(residual) or residual>FIXED['solve_relative_residual_max']:
            raise ArithmeticError('Originalscreened system residual gate')
        tol=1e-9*max(1.,float(abs(y).max()))
        if (f<y.min()-tol).any() or (f>y.max()+tol).any():raise ArithmeticError('Positive convexlabelrange')
    lap_y=y-p@y;lap_f=f-p@f
    c=dict(rows=len(y),arm=arm,graph_edges=int(p.nnz),solve_calls=solves,epochs=0,optimizer_updates=0,
           system_relative_residual=residual,memory_time_change_meanabs_min=float(abs(f-y).mean()),
           raw_memory_graph_energy=float(np.dot(degree*y,lap_y)),
           fitted_memory_graph_energy=float(np.dot(degree*f,lap_f)),
           graph_fit_rows_only=True,query_rows_or_labels_in_graph=False,parent_used_in_fit=False,
           fit_self_risk_is_honest_LOO=False,all_targets_from_currentfit=True,
           output_cannot_extrapolate_beyond_fit_label_range=True)
    return Model(prep,z,bandwidth,f,ids,arm,c)
