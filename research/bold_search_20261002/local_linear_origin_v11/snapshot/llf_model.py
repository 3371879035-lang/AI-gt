"""Self-trained honest forest kernels followed by query-centered local fits.

Only caller-provided FIT arrays are learned. Frozen FIT memory is part of this
model, not a public evidence artifact. No GRF asymptotic inference is claimed.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import numpy as np
from honest_model import grow_tree, metric


def local_solve(z, value, weights, query, linear=True, loss='l2', ridge=.1,
                epsilon=.01, passes=4):
    """Minimize a declared weighted local objective, with no intercept penalty.

    smooth_l1 uses a finite IRLS trajectory for sqrt(error**2+epsilon**2).
    It is neither exact L1 nor a convergence claim. Kernel mass is normalized
    once; robust reweighting must NOT be renormalized (that would change ridge).
    """
    z,value,weights,query=map(lambda a:np.asarray(a,float),(z,value,weights,query))
    support=weights>0
    a=weights[support].copy()
    if not len(a) or not np.isfinite(a).all() or np.any(a<0):
        raise ValueError('Nonempty finite nonnegative kernel required')
    a/=a.sum(); v=value[support]
    if loss not in ('l2','smooth_l1') or ridge<=0 or epsilon<=0:
        raise ValueError('Invalid local equation')
    if not linear:
        if loss!='l2':raise ValueError('Constant control is the weighted L2 mean')
        return float(a@v),dict(support=len(a),effective_support=float(1/(a@a)),
                              slope_norm=0.,stationarity=0.,objective=float(.5*(a@(v-a@v)**2)),
                              objective_nonincrease=True)
    d=np.column_stack((np.ones(len(a)),z[support]-query))
    penalty=np.diag([0.]+[ridge]*z.shape[1])
    def solve(w):return np.linalg.solve(d.T@(w[:,None]*d)+penalty,d.T@(w*v))
    coefficient=solve(a)
    def objective(c):
        residual=v-d@c
        error=.5*residual**2 if loss=='l2' else np.sqrt(residual**2+epsilon**2)
        return float(a@error+.5*c@penalty@c)
    objectives=[objective(coefficient)]
    if loss=='smooth_l1':
        for _ in range(passes):
            residual=v-d@coefficient
            coefficient=solve(a/np.sqrt(residual**2+epsilon**2))
            objectives.append(objective(coefficient))
    residual=d@coefficient-v
    gradient=d.T@(a*residual if loss=='l2' else a*residual/np.sqrt(residual**2+epsilon**2))+penalty@coefficient
    return float(coefficient[0]),dict(support=len(a),effective_support=float(1/(a@a)),
          slope_norm=float(np.linalg.norm(coefficient[1:])),stationarity=float(np.max(np.abs(gradient))),
          objective=objectives[-1],objective_nonincrease=bool(np.all(np.diff(objectives)<=1e-10)))


class LocalLinearForest:
    def __init__(self,cfg):
        self.cfg=dict(cfg)
        self.origin=cfg.get('origin','residual')
        self.scope=cfg.get('target_scope','time')
        self.linear=cfg.get('estimator','linear')=='linear'
        self.loss=cfg.get('loss','l2')
        if self.origin not in ('direct','residual') or self.scope not in ('time','both'):
            raise ValueError('Invalid origin/scope')
        if cfg.get('estimator','linear') not in ('linear','constant'):
            raise ValueError('Invalid estimator')
        if self.origin=='direct' and self.scope!='both':raise ValueError('Direct must predict both physical targets')
        if self.loss not in ('l2','smooth_l1') or (not self.linear and self.loss!='l2'):
            raise ValueError('Invalid loss/control')

    def _x(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1] not in ((22,24) if self.origin=='direct' else (24,)):
            raise ValueError('Expected official22 fields, with lawful T2 only for residual')
        if not np.isfinite(x[:,:22]).all():raise ValueError('Official fields must be finite')
        if self.origin=='residual' and (not np.isfinite(x[:,22:]).all() or np.any(x[:,22:]<=0)):
            raise ValueError('Residual requires positive actual T2')
        return x

    def _condition(self,x):
        x=self._x(x)
        if self.origin=='direct':return x[:,:22]
        return np.column_stack((x[:,:22],np.log(x[:,22:]/self.units)))

    def _standard(self,x):return np.clip((self._condition(x)-self.center)/self.scale,-20,20)

    def _base(self,x):
        x=self._x(x)
        return np.tile(self.units,(len(x),1)) if self.origin=='direct' else x[:,22:].copy()

    def kernel(self,z,target,count):
        """Only each tree's disjoint estimation supports receive kernel mass."""
        forest=self.forests[target][:count]
        if not forest:raise ValueError('Positive tree count required')
        weights=np.zeros((len(z),self.fit_rows))
        for entry in forest:
            nodes=entry.effective_leaf[entry.tree.apply(z)]
            for row,node in enumerate(nodes):
                support=entry.samples_by_node[int(node)]
                weights[row,support]+=1./(len(forest)*len(support))
        if not np.allclose(weights.sum(1),1,atol=1e-13,rtol=0):
            raise FloatingPointError('Forest kernel mass changed')
        return weights

    def _predict_count(self,x,count,diagnostics=False):
        x=self._x(x);prediction=self._base(x)
        summaries=[]
        if count:
            z=self._standard(x)
            for target in self.targets:
                weights=self.kernel(z,target,count);outputs=[];stats=[]
                for row in range(len(z)):
                    out,info=local_solve(self.fit_z,self.response[target],weights[row],z[row],
                         linear=self.linear,loss=self.loss,ridge=.1,epsilon=.01,passes=4)
                    outputs.append(out);stats.append(info)
                prediction[:,target]+=np.asarray(outputs)*self.units[target]
                if diagnostics:
                    summaries.append(dict(target=target,mean_support=float(np.mean([s['support'] for s in stats])),
                         mean_effective_support=float(np.mean([s['effective_support'] for s in stats])),
                         mean_slope_norm=float(np.mean([s['slope_norm'] for s in stats])),
                         max_stationarity=float(max(s['stationarity'] for s in stats)),
                         all_objective_nonincrease=all(s['objective_nonincrease'] for s in stats)))
        clip_fraction=float(np.mean(prediction<self.floor))
        prediction=np.maximum(prediction,self.floor)
        if not np.isfinite(prediction).all() or np.any(prediction<=0):raise FloatingPointError('Invalid local prediction')
        return (prediction,dict(floor_fraction=clip_fraction,local_fits=summaries)) if diagnostics else prediction

    def fit(self,x,y,selection=None,fixed=None,seed=0):
        x=self._x(x);y=np.asarray(y,float)
        if y.shape!=(len(x),2) or len(x)<8 or not np.isfinite(y).all() or np.any(y<=0):
            raise ValueError('Finite positive FIT targets required')
        maximum=int(self.cfg.get('max_steps',16) if fixed is None else fixed)
        if maximum<0 or maximum>16:raise ValueError('Fixed finite16-tree budget')
        active=None if fixed is not None else selection
        self.fit_rows=len(x);self.units=y.mean(0);self.floor=self.units*1e-5
        self.targets=[1] if self.scope=='time' else [0,1]
        condition=self._condition(x);self.center=condition.mean(0);self.scale=np.maximum(condition.std(0),1e-8)
        self.fit_z=self._standard(x).copy()
        base=self._base(x)
        self.response={target:((y[:,target]-base[:,target])/self.units[target]).copy() for target in self.targets}
        self.forests={target:[] for target in self.targets}
        if active is not None:
            sx,sy=active;sx=self._x(sx);sy=np.asarray(sy,float)
            if sy.shape!=(len(sx),2) or not np.isfinite(sy).all() or np.any(sy<=0):raise ValueError('Selection metric invalid')
        curves=[];best=-float('inf');chosen=maximum
        def checkpoint(count):
            nonlocal best,chosen
            p,info=self._predict_count(x,count,True)
            row=dict(step=count,training=metric(y,p),fit_diagnostics=info,
                     origin=self.origin,estimator='linear' if self.linear else 'constant',loss=self.loss,
                     forest_count=count,query_centered=True,intercept_unpenalized=True,
                     FIT_prediction_in_sample_diagnostic=True)
            if active is not None:
                sp,si=self._predict_count(sx,count,True);row['selection']=metric(sy,sp);row['selection_diagnostics']=si
                row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                if row['selection']['score']>best:best,chosen=row['selection']['score'],count
            curves.append(row)
        checkpoint(0)
        rng={t:np.random.default_rng(int(seed)+17319+t*100003) for t in self.targets}
        min_leaf=max(10,round(.04*int(.4*len(x))))
        for count in range(1,maximum+1):
            for target in self.targets:
                self.forests[target].append(grow_tree(self.fit_z,self.response[target],rng[target],min_leaf))
            if count%4==0 or count==maximum:checkpoint(count)
        self.chosen_count=chosen
        for target in self.targets:self.forests[target]=self.forests[target][:chosen]
        return dict(steps=int(chosen),curves=curves,parameters=dict(
             tree_nodes=sum(e.tree.tree_.node_count for f in self.forests.values() for e in f),
             retained_FIT_rows=self.fit_rows,FIT_memory_is_private=True,
             ridge=.1,smooth_l1_epsilon=.01,finite_IRLS_passes=4,
             local_slopes_recomputed_from_frozen_FIT_memory=True),
             fixed_ignores_selection=fixed is not None,selection_only_selects_completed_tree_count=True,
             direct_physically_ignores_T2=self.origin=='direct',
             honesty_is_conditional_not_end_to_end_inference_theorem=True)

    def predict(self,x):return self._predict_count(x,self.chosen_count)


def create(cfg):return LocalLinearForest(cfg)


def recommended_configs():
    common=dict(method='local_linear_forest',max_steps=16)
    return [dict(common,id='L_direct_L2',origin='direct',target_scope='both',estimator='linear',loss='l2'),
            dict(common,id='L_time_mean',origin='residual',target_scope='time',estimator='constant',loss='l2'),
            dict(common,id='L_time_linear_L2',origin='residual',target_scope='time',estimator='linear',loss='l2'),
            dict(common,id='L_time_smooth',origin='residual',target_scope='time',estimator='linear',loss='smooth_l1'),
            dict(common,id='L_dual_smooth',origin='residual',target_scope='both',estimator='linear',loss='smooth_l1')]
