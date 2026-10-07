"""Independent local estimation, honest trees and sparse symbolic construction.

Only the worker owns partitions. Parent-conditioned estimators receive honest
OOF parent predictions at fit. Query paths never receive true targets.
"""
import copy
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import QuantileRegressor
from threadpoolctl import threadpool_limits

FAMILIES={'local_residual','honest_forest','sparse_symbolic','projection_residual'}
PHYSICAL=['total_press_diff','upper_press_diff','lower_press_diff','hot_air_temp',
          'coal_rate','all_quality','coke_rate','air_volume','spout_no']


def metric(y,p,index):return float(np.abs(y[:,index]-p[:,index]).sum()/np.abs(y[:,index]).sum())


class ResidualEstimator:
    def __init__(self,config,names,seed):
        self.config=dict(config);self.names=list(names);self.seed=seed
        self.index=int(config.get('target_index',1));self.enabled=True
        self.indices=[self.names.index(n) for n in PHYSICAL]

    def values(self,x,parent):
        if not np.isfinite(parent).all() or (parent<=0).any():raise ValueError('Positive predicted parents required')
        context=np.column_stack([np.log(parent[:,0]),np.log(parent[:,1]),np.log(parent[:,0]/parent[:,1])])
        if self.config.get('view')=='context':return np.column_stack([context,x[:,self.names.index('spout_no')]])
        return np.column_stack([context,x[:,self.indices]])

    def predict(self,x,parent):
        out=np.asarray(parent,float).copy()
        if self.enabled:
            v=self.scaler.transform(self.values(x,parent));out[:,self.index]+=self.correction(v)
        if not np.isfinite(out).all() or (out<=0).any():raise FloatingPointError('Invalid structural correction')
        return out

    def transform_manifest(self):
        return {'config':self.config,'seed':self.seed,'input_features':self.names,
                'scaler_fit_scope':'Fit rows plus independent OOF predictions only',
                'query_boundary':'Observed inputs and predicted parent only; no labels',
                'enabled_by_internal_selection':self.enabled,'target_index':self.index,
                'source_feature_indices':self.indices,'feature_mean':self.scaler.mean_.tolist(),
                'feature_scale':self.scaler.scale_.tolist()}


class LocalResidual(ResidualEstimator):
    def fit(self,x,y,parent,callback):
        self.scaler=StandardScaler().fit(self.values(x,parent))
        self.v=self.scaler.transform(self.values(x,parent))
        self.r=y[:,self.index]-parent[:,self.index]
        self.k=min(len(x),max(24,int(2*np.sqrt(len(x)))))
        callback();return self

    def correction(self,v):
        out=[]
        for start in range(0,len(v),256):
            distance=cdist(v[start:start+256],self.v,'sqeuclidean')
            ix=np.argpartition(distance,self.k-1,axis=1)[:,:self.k]
            d=np.take_along_axis(distance,ix,axis=1)
            bandwidth=np.maximum(np.median(d,axis=1,keepdims=True),1e-8)
            w=np.exp(-d/(2*bandwidth));r=self.r[ix]
            order=np.argsort(r,axis=1,kind='stable')
            rr=np.take_along_axis(r,order,axis=1);ww=np.take_along_axis(w,order,axis=1)
            crossing=np.argmax(np.cumsum(ww,axis=1)>=ww.sum(1,keepdims=True)/2,axis=1)
            out.append(rr[np.arange(len(rr)),crossing])
        return np.concatenate(out)

    def transform_manifest(self):
        return {**super().transform_manifest(),'neighbors':self.k,
                'estimator':'Distance-weighted local median of honest OOF residuals',
                'seed_role':'deterministic estimator; duplicate seeds are not independent evidence'}


class HonestForest(ResidualEstimator):
    def fit(self,x,y,parent,callback):
        self.scaler=StandardScaler().fit(self.values(x,parent))
        v=self.scaler.transform(self.values(x,parent));r=y[:,self.index]-parent[:,self.index]
        rng=np.random.default_rng(self.seed);self.trees=[];self.partition_audit=[]
        for number in range(64):
            callback();order=rng.permutation(len(x));structure,estimate=np.array_split(order,2)
            tree=DecisionTreeRegressor(max_depth=4,min_samples_leaf=24,random_state=self.seed+number)
            tree.fit(v[structure],r[structure]);leaves=tree.apply(v[estimate])
            values={int(leaf):float(np.median(r[estimate][leaves==leaf])) for leaf in np.unique(leaves)}
            fallback=float(np.median(r[estimate]))
            self.trees.append((tree,values,fallback))
            self.partition_audit.append({'structure_indices':structure,'estimate_indices':estimate})
        return self

    def correction(self,v):
        return np.mean([[values.get(int(leaf),fallback) for leaf in tree.apply(v)]
                        for tree,values,fallback in self.trees],axis=0)

    def transform_manifest(self):
        return {**super().transform_manifest(),'trees':64,'max_depth':4,'min_structure_leaf':24,
                'honesty':'Every tree has disjoint structure-label and leaf-estimation samples',
                'target':'OOF-parent error; leaf estimate is median on estimation rows only'}


class ProjectionResidual(ResidualEstimator):
    def fit(self,x,y,parent,callback):
        from projection import ResidualProjectionView
        target=np.log(y[:,self.index]/parent[:,self.index])
        self.view=ResidualProjectionView(self.config).fit(x,target)
        self.spline=SplineTransformer(n_knots=5,degree=3,include_bias=False,knots='quantile').fit(self.view.transform(x))
        d=self.spline.transform(self.view.transform(x));self.output_scaler=StandardScaler().fit(d)
        callback()
        self.regressor=QuantileRegressor(quantile=.5,alpha=.001,solver='highs').fit(self.output_scaler.transform(d),target)
        return self

    def predict(self,x,parent):
        out=np.asarray(parent,float).copy()
        if self.enabled:
            d=self.output_scaler.transform(self.spline.transform(self.view.transform(x)))
            out[:,self.index]*=np.exp(self.regressor.predict(d))
        if not np.isfinite(out).all() or (out<=0).any():raise FloatingPointError('Invalid projected log-residual prediction')
        return out

    def transform_manifest(self):
        return {'config':self.config,'target_index':self.index,'view':self.view.manifest(),
                'target':'log target / independently OOF predicted parent',
                'spline_knots':5,'quantile':.5,'alpha':.001,'enabled_by_internal_selection':self.enabled,
                'seed_role':'Deterministic estimator, no independent duplicate seed claim'}


class SparseSymbolic:
    def __init__(self,config,names,seed):
        self.config=dict(config);self.names=list(names);self.index=int(config.get('target_index',1))
        self.indices=[self.names.index(n) for n in PHYSICAL if n!='spout_no']
        self.raw_names=[self.names[i] for i in self.indices]

    def design(self,x,fit=False):
        raw=np.asarray(x,float)[:,self.indices]
        if fit:self.scaler=StandardScaler().fit(raw)
        z=self.scaler.transform(raw)
        names=self.raw_names
        columns=[z,z*z/(1+z*z),np.tanh(z)]
        self.terms=['z('+n+')' for n in names]+['z2/(1+z2)('+n+')' for n in names]+['tanh(z('+n+'))' for n in names]
        pairs=[('coal_rate','all_quality'),('upper_press_diff','coke_rate'),
               ('lower_press_diff','coke_rate'),('total_press_diff','air_volume')]
        for a,b in pairs:
            p=z[:,names.index(a)]*z[:,names.index(b)]
            columns.append((p/(1+np.abs(p)))[:,None]);self.terms.append('bounded_product('+a+','+b+')')
        d=np.column_stack(columns)
        if fit:
            self.feature_mean=d.mean(0);self.feature_scale=np.maximum(d.std(0),1e-8)
        return (d-self.feature_mean)/self.feature_scale

    def fit_path(self,x,y,parent,callback,steps=10):
        d=self.design(x,fit=True);target=y[:,self.index]
        self.selected=[];self.intercept=float(np.median(target));self.coef=np.empty(0)
        for step in range(steps+1):
            callback();yield step,self.predict(x,parent)
            if step==steps:break
            residual=target-(self.intercept+(d[:,self.selected]@self.coef if self.selected else 0))
            score=np.abs(d.T@np.sign(residual));score[self.selected]=-np.inf
            self.selected.append(int(np.argmax(score)))
            with threadpool_limits(limits=1):
                fit=QuantileRegressor(quantile=.5,alpha=0.,solver='highs').fit(d[:,self.selected],target)
            self.coef=fit.coef_.copy();self.intercept=float(fit.intercept_)

    def predict(self,x,parent):
        d=self.design(x);out=np.asarray(parent,float).copy()
        out[:,self.index]=self.intercept+(d[:,self.selected]@self.coef if self.selected else 0)
        if not np.isfinite(out).all() or (out<=0).any():raise FloatingPointError('Invalid direct symbolic prediction')
        return out

    def transform_manifest(self):
        return {'config':self.config,'target_index':self.index,'training_target':'Raw target absolute error',
                'selected_terms':[self.terms[i] for i in self.selected],
                'coefficients':self.coef.tolist(),'intercept':self.intercept,
                'fit_scope':'Formula selection and all transforms from current fit rows only; sparse depth chosen on internal selection',
                'parent_used_for_target':False,'seed_role':'Deterministic sparse construction; no duplicate-seed independence claim'}


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    family=config['family'];index=int(config.get('target_index',1));curve=[]
    if family not in FAMILIES or index not in (0,1):raise ValueError('Unknown structural family or target')
    if selected_settings is None and selection_y is None:raise ValueError('Internal selection labels required')
    if family=='sparse_symbolic':
        model=SparseSymbolic(config,names,seed)
        limit=10 if selected_settings is None else selected_settings['steps']
        best=float('inf');chosen=0;best_model=None
        for step,trp in model.fit_path(x,y,parent,callback,limit):
            row={'step':step,'train_wmape':metric(y,trp,index)}
            if selected_settings is None:
                spp=model.predict(qx,qparent);obj=metric(selection_y,spp,index)
                row['selection_wmape']=obj
                if obj<best:best=obj;chosen=step;best_model=copy.deepcopy(model)
            else:row['stage']='fixed_depth_refit_no_validation'
            curve.append(row)
        if selected_settings is None:model=best_model
        settings={'steps':chosen if selected_settings is None else limit}
    else:
        model={'local_residual':LocalResidual,'honest_forest':HonestForest,'projection_residual':ProjectionResidual}[family](config,names,seed).fit(x,y,parent,callback)
        model.enabled=True;trial=model.predict(qx,qparent)
        if selected_settings is None:
            before=metric(selection_y,qparent,index);after=metric(selection_y,trial,index)
            model.enabled=after<before
            curve=[{'stage':'internal_correction_decision','selection_parent_wmape':before,
                    'selection_correction_wmape':after,'enabled':model.enabled}]
        else:
            model.enabled=selected_settings['enabled'];curve=[{'stage':'fixed_decision_refit_no_validation','enabled':model.enabled}]
        settings={'enabled':model.enabled}
    return {'model':model,'prediction':model.predict(qx,qparent),'train_prediction':model.predict(x,parent),
            'curves':curve,'selected_settings':settings,'selected_iterations':settings.get('steps',int(settings.get('enabled',True)))}
