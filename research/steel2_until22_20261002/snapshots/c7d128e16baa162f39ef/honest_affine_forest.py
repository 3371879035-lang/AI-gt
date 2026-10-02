"""Disjoint region/leaf label fitting with local affine absolute-loss leaves.

This borrows honest-tree estimation separation, not full theoretical GRF/M5
guarantees. Average leaf medians are not an exact mixture-distribution median.
Every region, normalization, LP and ensemble count is rebuilt in current fit.
"""
import copy
import warnings
import numpy as np
import torch
from scipy.optimize import linprog,OptimizeWarning
from scipy import sparse
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from model_common import Preprocessor

TIME_FIELDS=('total_press_diff','upper_press_diff','lower_press_diff',
 'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
 'air_press_ratio','spout_no','coke_rate')
DEFAULTS=dict(origin='direct',estimation='disjoint',leaf='affine',
              max_trees=24,max_depth=3,min_structure_leaf=64,slope_penalty=.01)

def leaf_fit(x,y,affine=True):
    """Exact min mean|y-a-xb| + .01 sum|b|; intercept unpenalized."""
    n,d=x.shape
    if n==0:raise ValueError('Empty estimation leaf')
    if not affine:return np.r_[float(np.median(y)),np.zeros(d)],dict(rows=n,solver='sample median')
    # Free coefficients(a,b), nonnegative residual magnitudes and slope mags.
    design=np.c_[np.ones(n),x];pd=d+1
    I=sparse.eye(n,format='csr');Z=sparse.csr_matrix((n,d))
    one=sparse.hstack([sparse.csr_matrix(design),-I,Z],format='csr')
    two=sparse.hstack([-sparse.csr_matrix(design),-I,Z],format='csr')
    slopes=np.c_[np.zeros(d),np.eye(d)]
    z=sparse.csr_matrix((d,n));di=sparse.eye(d,format='csr')
    three=sparse.hstack([sparse.csr_matrix(slopes),z,-di],format='csr')
    four=sparse.hstack([-sparse.csr_matrix(slopes),z,-di],format='csr')
    cost=np.r_[np.zeros(pd),np.full(n,1/n),np.full(d,.01)]
    A=sparse.vstack([one,two,three,four],format='csr');rhs=np.r_[y,-y,np.zeros(2*d)]
    # scipy forwards threads to HiGHS. Only its known forwarding warning is
    # silenced; infeasibility/nonoptimal statuses fail closed.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
        result=linprog(cost,A_ub=A,b_ub=rhs,bounds=[(None,None)]*pd+[(0,None)]*(n+d),
            method='highs',options={'threads':1})
    if not result.success:raise RuntimeError('Leaf LP failed: '+result.message)
    beta=result.x[:pd];violation=float(np.max(A@result.x-rhs))
    if violation>1e-6:raise RuntimeError('Leaf LP constraint violation')
    return beta,dict(rows=n,solver='HiGHS exact penalized LAD',success=True,objective=float(result.fun),
                     iterations=int(result.nit),max_constraint_violation=max(0.,violation))

def fit_member(features,target,seed,estimation,leaf):
    rng=np.random.default_rng(seed);order=rng.permutation(len(features));mid=len(order)//2
    region=order[:mid];estimate=order[mid:] if estimation=='disjoint' else region
    tree=DecisionTreeRegressor(max_depth=3,min_samples_leaf=64,random_state=seed)
    tree.fit(features[region],target[region]);routes=tree.apply(features[estimate]);coefficients={};traces=[]
    fallback=np.r_[float(np.median(target[estimate])),np.zeros(features.shape[1])]
    for node in np.unique(routes):
        mask=routes==node;beta,status=leaf_fit(features[estimate][mask],target[estimate][mask],leaf=='affine')
        coefficients[int(node)]=beta;traces.append(dict(node=int(node),**status))
    return dict(tree=tree,coefficients=coefficients,fallback=fallback,
                structure_idx=region,estimation_idx=estimate),traces

def member_predict(member,features):
    leaves=member['tree'].apply(features);out=np.empty(len(features))
    for node in np.unique(leaves):
        mask=leaves==node;beta=member['coefficients'].get(int(node),member['fallback'])
        out[mask]=beta[0]+features[mask]@beta[1:]
    return out

class HonestAffineModel:
    def __init__(self,config,prep,indices,center,scale,members=None):
        self.config=config;self.prep=prep;self.indices=indices;self.center=center;self.scale=scale
        self.members=members or []

    def features(self,x):return self.prep.transform(x)[:,self.indices].astype(float)

    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():
            raise ValueError('Matching parent Nx2 required for Iron')
        with threadpool_limits(limits=1):
            features=self.features(x)
            t=np.mean([member_predict(m,features) for m in self.members],axis=0) if self.members else np.full(len(x),self.center)
            out=np.asarray(parent,float).copy()
            out[:,1]=t+parent[:,1] if self.config['origin']=='residual' else t
            return out

    def save(self,path):torch.save({**self.__dict__,'prep':self.prep.__dict__},path)
    @classmethod
    def load(cls,path):
        state=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(state['prep']);state['prep']=prep
        return cls(**state)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection OR frozen refit')
    c={**DEFAULTS,**config}
    if c['origin'] not in ('direct','residual') or c['estimation'] not in ('disjoint','reuse') or c['leaf'] not in ('affine','constant'):
        raise ValueError('Invalid mechanism')
    if (int(c['max_trees']),int(c['max_depth']),int(c['min_structure_leaf']),float(c['slope_penalty']))!=(24,3,64,.01):
        raise ValueError('Fixed declared budget only')
    rounds=24
    if selected_settings is not None:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Refit mechanism changed')
        rounds=int(selected_settings['epochs'])
        if not 0<=rounds<=24:raise ValueError('Invalid chosen count')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<4 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):
        raise ValueError('Invalid current fit/query shapes')
    if not all(np.isfinite(v).all() for v in (y,parent,query_parent)):raise ValueError('Nonfinite target/parent')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Invalid inner selection')
    prep=Preprocessor(x,names,0);num=[names[i] for i in prep.num_indices]
    indices=[i for i,n in enumerate(num) if n in TIME_FIELDS]+list(range(21,prep.output_dim))
    target=y[:,1]-parent[:,1] if c['origin']=='residual' else y[:,1]
    center=float(np.median(target));scale=max(float(np.mean(np.abs(target-center))),1e-4)
    # CART sees raw labels of its own region half; no fit-all target moment is
    # passed into split selection or leaf estimation. This also avoids a hidden
    # normalization dependency between the two nominally disjoint label sets.
    model=HonestAffineModel(c,prep,indices,center,scale)
    features=model.features(x);curves=[];best=copy.deepcopy(model);best_mae=np.inf;best_epoch=0
    with threadpool_limits(limits=1):
        for epoch in range(rounds+1):
            if callback:callback()
            traces=[]
            if epoch:
                member,traces=fit_member(features,target,int(seed)+epoch,c['estimation'],c['leaf'])
                if c['estimation']=='disjoint' and np.intersect1d(member['structure_idx'],member['estimation_idx']).size:
                    raise ValueError('Region/leaf label partitions overlap')
                model.members.append(member)
            row=dict(epoch=epoch,fit_time_mae=float(np.mean(np.abs(y[:,1]-model.predict(x,parent)[:,1]))),
                leaf_optimization=traces,structure_rows=len(x)//2 if epoch else 0,
                estimation_rows=(len(x)-len(x)//2 if c['estimation']=='disjoint' else len(x)//2) if epoch else 0,
                region_leaf_label_overlap=c['estimation']=='reuse',
                objective_units='physical target LAD plus slope penalty; constant leaf is exact sample median',
                query_labels_used_for_regions_or_leaf_coefficients=False)
            if selection_y is not None:
                metric=float(np.mean(np.abs(selection_y[:,1]-model.predict(query_x,query_parent)[:,1])))
                row['selection_time_mae']=metric
                if metric<best_mae-1e-12:best_mae=metric;best_epoch=epoch;best=copy.deepcopy(model)
            curves.append(row)
        if selection_y is not None:model=best
        else:best_epoch=rounds
        settings={**c,'epochs':best_epoch,'parent_used':True,'Iron_unchanged':True,
            'target_order':['Iron','Time'],'inner_selection_is_physical_Time_MAE':True,
            'query_labels_used_for_fit_or_refit':False,
            'honesty_definition':'disjoint current-fit labels for CART regions and leaf coefficients; no theoretical independence or coverage claim'}
        return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
                    selected_settings=settings,curves=curves)
