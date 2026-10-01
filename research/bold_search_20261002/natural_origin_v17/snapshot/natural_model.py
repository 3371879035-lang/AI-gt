"""Finite FIT-only natural-gradient distribution boosting, from scratch.

Duan et al., ICML 2020, equations 7-9 and Algorithm 1. Independent
regression trees per location/log-scale coordinate; bounded FIT backtracking
is an approximate line search, not an exact author implementation.
"""
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import copy
import math
import numpy as np
from sklearn.tree import DecisionTreeRegressor


def metric(y,p):
    error=np.abs(np.asarray(y)-np.asarray(p)).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(error[0]),wmape_time=float(error[1]),score=float(100-50*error.sum()))


def validate(x,residual):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=24 or not np.isfinite(x[:,:22]).all():raise ValueError('Finite raw22 plus two parent slots')
    if residual and (not np.isfinite(x[:,22:]).all() or (x[:,22:]<=0).any()):raise ValueError('Audited positive parent required')
    return x


def score(theta,target,distribution):
    mu,logs=theta[...,0],theta[...,1]
    if not np.isfinite(theta).all() or (np.abs(logs)>20).any():
        return np.full(target.shape,np.inf)
    scale=np.exp(logs);error=(mu-target)/scale
    if distribution=='gaussian':return .5*error**2+logs+.5*math.log(2*math.pi)
    if distribution=='laplace':return np.abs(error)+logs+math.log(2)
    raise ValueError('Unknown distribution')


def gradient_and_fisher(theta,target,distribution):
    mu,logs=theta[...,0],theta[...,1]
    scale=np.exp(logs);error=mu-target
    if distribution=='gaussian':
        g=np.stack((error/scale**2,1-(error/scale)**2),-1)
        fisher=np.stack((1/scale**2,np.full_like(scale,2)),-1)
    elif distribution=='laplace':
        g=np.stack((np.sign(error)/scale,1-np.abs(error)/scale),-1)
        fisher=np.stack((1/scale**2,np.ones_like(scale)),-1)
    else:raise ValueError('Unknown distribution')
    return g,fisher


def fit_backtrack(theta,direction,target,distribution):
    """Only FIT score; reject rather than clipping distribution parameters."""
    before=float(score(theta,target,distribution).mean())
    for trial in range(20):
        alpha=2.**(-trial)
        update=.1*alpha*direction
        candidate=theta-update
        after=float(score(candidate,target,distribution).mean())
        if np.isfinite(after) and after<before:
            return candidate,alpha,dict(before=before,after=after,trials=trial+1,accepted=True)
    return theta.copy(),0.,dict(before=before,after=before,trials=20,accepted=False)


class NaturalDistributionRegressor:
    def __init__(self,cfg):
        self.cfg=dict(cfg);self.residual=cfg['origin']=='residual'
        self.distribution=cfg['distribution'];self.natural=cfg['gradient']=='natural'

    def _features(self,x):return (x[:,:22]-self.feature_mean)/self.feature_scale

    def _theta(self,z):
        theta=np.broadcast_to(self.initial,(len(z),*self.initial.shape)).copy()
        for trees,alpha in self.stages:
            direction=np.stack([tree.predict(z) for tree in trees],1).reshape(theta.shape)
            theta-=.1*alpha*direction
        if not np.isfinite(theta).all() or (np.abs(theta[...,1])>20).any():raise FloatingPointError('Invalid distribution parameters')
        return theta

    def _prediction(self,theta,x):
        location=theta[...,0]
        if self.residual:
            return np.column_stack((x[:,22],np.maximum(x[:,23]+self.units[1]*location[:,0],1e-6)))
        return np.maximum(location*self.units,1e-6)

    def _target(self,y,x):
        return ((y[:,1]-x[:,23])/self.units[1])[:,None] if self.residual else y/self.units

    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x,y=validate(x,self.residual),np.asarray(y,float)
        if y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive finite FIT targets')
        steps=int(self.cfg.get('max_steps',64) if fixed is None else fixed)
        if not 0<=steps<=64:raise ValueError('Finite 64-stage ceiling')
        active=selection if fixed is None else None
        self.feature_mean=x[:,:22].mean(0);self.feature_scale=x[:,:22].std(0)
        self.feature_scale[self.feature_scale<1e-12]=1
        z=self._features(x);self.units=y.mean(0);target=self._target(y,x)
        location=np.zeros(target.shape[1]) if self.residual else np.median(target,axis=0)
        scale=np.sqrt(np.mean((target-location)**2,axis=0)) if self.distribution=='gaussian' else np.mean(np.abs(target-location),axis=0)
        scale=np.maximum(scale,.005)
        self.initial=np.stack((location,np.log(scale)),-1);self.stages=[]
        theta=np.broadcast_to(self.initial,(len(x),*self.initial.shape)).copy()
        if active is not None:
            sx,sy=active;sx,sy=validate(sx,self.residual),np.asarray(sy,float)
            if sy.shape!=(len(sx),2) or not np.isfinite(sy).all() or (sy<=0).any():raise ValueError('Selection target schema')
            sz=self._features(sx);st=self._target(sy,sx)
        best=-float('inf');chosen=steps;saved=None;curves=[];events=[]

        def checkpoint(step):
            nonlocal best,chosen,saved
            prediction=self._prediction(theta,x)
            diag=dict(minimum_scale=float(np.exp(theta[...,1]).min()),mean_scale=float(np.exp(theta[...,1]).mean()),
                location_RMS=float(np.sqrt(np.mean(theta[...,0]**2))),accepted_stage_count=len(self.stages),
                fitted_tree_count=sum(len(t) for t,_ in self.stages),
                natural_gradient=self.natural,latest_stage=events[-1] if events else None,
                logscale_safety_bound=20,logscale_safety_bound_clipping=False)
            row=dict(step=step,training=metric(y,prediction),fit_NLL_original_unit=float((score(theta,target,self.distribution)+np.log(self.units[1:2] if self.residual else self.units)).mean()),
                diagnostics=diag,origin=self.cfg['origin'],distribution=self.distribution,gradient=self.cfg['gradient'],
                original_Iron_exact=bool(np.array_equal(prediction[:,0],x[:,22])) if self.residual else None,
                FIT_floor_fraction=float((prediction<=1e-6).mean()),preprocessing_FIT_only=True)
            if active is not None:
                stheta=self._theta(sz);sp=self._prediction(stheta,sx)
                row['selection']=metric(sy,sp)
                row['selection_NLL_original_unit']=float((score(stheta,st,self.distribution)+np.log(self.units[1:2] if self.residual else self.units)).mean())
                row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                if row['selection']['score']>best:
                    best,chosen,saved=row['selection']['score'],step,copy.deepcopy(self.stages)
            curves.append(row)

        checkpoint(0)
        for stage in range(1,steps+1):
            grad,fisher=gradient_and_fisher(theta,target,self.distribution)
            field=grad/fisher if self.natural else grad
            if not np.isfinite(field).all():raise FloatingPointError('Gradient field invalid')
            columns=field.reshape(len(x),-1)
            trees=[]
            for column in range(columns.shape[1]):
                tree=DecisionTreeRegressor(max_depth=3,min_samples_leaf=32,random_state=int(seed)+17017+stage*7+column)
                tree.fit(z,columns[:,column]);trees.append(tree)
            direction=np.stack([t.predict(z) for t in trees],1).reshape(theta.shape)
            next_theta,alpha,event=fit_backtrack(theta,direction,target,self.distribution)
            event.update(stage=stage,ordinary_gradient_RMS=float(np.sqrt(np.mean(grad**2))),
                applied_gradient_RMS=float(np.sqrt(np.mean(field**2))),
                location_update_RMS=float(np.sqrt(np.mean((next_theta[...,0]-theta[...,0])**2))),
                scale_update_RMS=float(np.sqrt(np.mean((next_theta[...,1]-theta[...,1])**2))),
                fitted_direction_RMS=float(np.sqrt(np.mean(direction**2))),alpha=alpha,
                actual_tree_nodes=sum(t.tree_.node_count for t in trees),
                used_feature_count=len(set(int(f) for t in trees for f in t.tree_.feature if f>=0)))
            events.append(event)
            if alpha>0:self.stages.append((trees,alpha))
            theta=next_theta
            if stage in (4,8,16,32,64) or stage==steps:checkpoint(stage)
        if saved is not None:self.stages=saved
        self.chosen=chosen
        return dict(steps=chosen,curves=curves,stage_events=events,
            parameters=sum(t.tree_.value.size+t.tree_.node_count for ts,_ in self.stages for t in ts),
            selection_labels_in_optimizer=False,fixed_ignores_selection=fixed is not None,
            external_weights_used=False,direct_origin_reads_baseline_slots=False,
            supplied_baseline_requires_row_excluded_FIT=self.residual,
            query_baseline_must_use_FIT_only_teacher=self.residual,
            no_teacher_or_data_files_read=True,one_cpu_thread=True,
            source='FIT-only analytic Fisher distribution-coordinate tree boosting',
            complete_author_NGBoost_reproduction=False,bounded_backtracking_not_exact_line_search=True)

    def predict(self,x):
        x=validate(x,self.residual)
        if self.residual and self.chosen==0:return x[:,22:].copy()
        return self._prediction(self._theta(self._features(x)),x)


def create(cfg):return NaturalDistributionRegressor(cfg)


def recommended_configs():
    common=dict(method='natural_distribution_boost',max_steps=64)
    return [dict(common,id='N_gaussian_natural_time',origin='residual',distribution='gaussian',gradient='natural'),
            dict(common,id='N_gaussian_ordinary_time',origin='residual',distribution='gaussian',gradient='ordinary'),
            dict(common,id='N_laplace_natural_time',origin='residual',distribution='laplace',gradient='natural'),
            dict(common,id='N_gaussian_natural_direct',origin='direct',distribution='gaussian',gradient='natural'),
            dict(common,id='N_laplace_natural_direct',origin='direct',distribution='laplace',gradient='natural')]
