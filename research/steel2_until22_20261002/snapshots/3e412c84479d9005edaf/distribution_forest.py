"""Fit-only distributional partitions and mixture CDF median, from scratch.

This is QRF-inspired, with an additional discretized CDF split criterion. It
does not inherit a paper's consistency/coverage proof. Training estimation
excludes each row's own memory label; split structure still saw fit labels.
"""
import copy
import numpy as np
import torch
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from model_common import Preprocessor

DEFAULTS=dict(origin='direct',split_objective='cdf',output_statistic='median',
              max_trees=32,min_leaf=12,sample_fraction=.8,cdf_intervals=32)

def cdf_targets(target):
    edges=np.quantile(target,np.linspace(0,1,33));thresholds=edges[1:-1]
    integration_edges=np.r_[edges[0],(thresholds[:-1]+thresholds[1:])/2,edges[-1]]
    widths=np.maximum(np.diff(integration_edges),0)
    weights=np.sqrt(widths/max(float(widths.sum()),1e-8))
    return (target[:,None]<=thresholds[None])*weights,thresholds,widths

def tree_weights(member,features,n_fit,exclude=None):
    leaves=member['tree'].apply(features);weights=np.zeros((len(features),n_fit))
    for node in np.unique(leaves):
        rows=np.flatnonzero(leaves==node);bank=member['leaf_rows'][int(node)]
        weights[np.ix_(rows,bank)]=1.
    if exclude is not None:
        exclude=np.asarray(exclude,int)
        if exclude.shape!=(len(features),) or np.any((exclude<0)|(exclude>=n_fit)):
            raise ValueError('Invalid fit-row exclusion')
        weights[np.arange(len(features)),exclude]=0
    totals=weights.sum(1)
    if np.any(totals<=0):raise ValueError('No estimation labels after exclusion')
    return weights/totals[:,None]

def readout(weights,target,statistic):
    if statistic=='mean':return (weights@target)/weights.sum(1)
    if statistic!='median':raise ValueError('Unknown statistic')
    order=np.argsort(target,kind='stable');w=weights[:,order];cdf=np.cumsum(w,axis=1)
    index=(cdf<.5*weights.sum(1)[:,None]).sum(1)
    return target[order[np.minimum(index,len(order)-1)]]

class DistributionForestModel:
    def __init__(self,config,prep,indices,target,members=None):
        self.config=config;self.prep=prep;self.indices=indices;self.target=target;self.members=members or []

    def features(self,x):return self.prep.transform(x)[:,self.indices].astype(float)

    def time_prediction(self,x,exclude=None):
        features=self.features(x)
        if not self.members:return np.full(len(x),float(np.median(self.target)))
        values=[]
        for start in range(0,len(x),128):
            q=features[start:start+128];ex=None if exclude is None else exclude[start:start+128]
            w=sum(tree_weights(m,q,len(self.target),ex) for m in self.members)/len(self.members)
            values.append(readout(w,self.target,self.config['output_statistic']))
        return np.concatenate(values) if values else np.empty(0)

    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():
            raise ValueError('Matching Nx2 parent required')
        with threadpool_limits(limits=1):
            out=np.asarray(parent,float).copy();t=self.time_prediction(x)
            out[:,1]=t+out[:,1] if self.config['origin']=='residual' else t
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
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection OR fixed refit')
    c={**DEFAULTS,**config}
    if c['origin'] not in ('direct','residual') or c['split_objective'] not in ('cdf','point') or c['output_statistic'] not in ('median','mean'):
        raise ValueError('Undeclared mechanism')
    if any(c[k]!=DEFAULTS[k] for k in ('max_trees','min_leaf','sample_fraction','cdf_intervals')):
        raise ValueError('No undeclared budget rotation')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<4 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2) or not all(np.isfinite(a).all() for a in (y,parent,query_parent)):
        raise ValueError('Invalid fit/parent shapes or values')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Invalid inner labels')
        count=c['max_trees']
    else:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Refit mechanism changed')
        count=int(selected_settings['epochs'])
        if not 0<=count<=32:raise ValueError('Invalid frozen prefix')
    with threadpool_limits(limits=1):
        prep=Preprocessor(x,names,1)
        indices=np.r_[np.arange(0,42,2),np.arange(42,prep.output_dim)]
        target=(y[:,1]-parent[:,1]) if c['origin']=='residual' else y[:,1].copy()
        encoded,thresholds,widths=cdf_targets(target)
        split_target=encoded if c['split_objective']=='cdf' else target
        model=DistributionForestModel(c,prep,indices,target)
        fx=model.features(x);fq=model.features(query_x)
        rng=np.random.default_rng(seed);qw=np.zeros((len(query_x),len(x)));fw=np.zeros((len(x),len(x)))
        curves=[];best=float('inf');best_count=0
        for epoch in range(count+1):
            if callback:callback()
            if epoch:
                sample=rng.choice(len(x),max(3,int(.8*len(x))),replace=False)
                tree=DecisionTreeRegressor(criterion='squared_error',min_samples_leaf=12,
                    max_features='sqrt',random_state=int(rng.integers(2**31-1)))
                tree.fit(fx[sample],split_target[sample]);leaves=tree.apply(fx[sample])
                member=dict(tree=tree,sample=sample,leaf_rows={int(node):sample[leaves==node] for node in np.unique(leaves)})
                model.members.append(member);qw+=tree_weights(member,fq,len(x));fw+=tree_weights(member,fx,len(x),np.arange(len(x)))
                qp=readout(qw,target,c['output_statistic']);fp=readout(fw,target,c['output_statistic'])
            else:qp=np.full(len(query_x),float(np.median(target)));fp=np.full(len(x),float(np.median(target)))
            if c['origin']=='residual':qp+=query_parent[:,1];fp+=parent[:,1]
            row=dict(epoch=epoch,fit_time_mae_with_estimation_self_exclusion=float(np.abs(fp-y[:,1]).mean()),
                leaf_count=0 if not epoch else len(member['leaf_rows']),fit_rows=len(x),
                split_objective=c['split_objective'],output_statistic=c['output_statistic'],
                memory_fit_only=True,estimation_self_excluded=True,split_labels_not_independent_of_estimation=True)
            if selection_y is not None:
                mae=float(np.abs(qp-selection_y[:,1]).mean());row['selection_time_mae']=mae
                if mae<best-1e-10:best=mae;best_count=epoch
            curves.append(row)
        if selection_y is not None:model.members=model.members[:best_count]
        train=parent.copy();t=model.time_prediction(x,np.arange(len(x)))
        train[:,1]=t+parent[:,1] if c['origin']=='residual' else t
        settings={**c,'epochs':len(model.members),'target_order':['Iron','Time'],
            'Iron_unchanged':True,'prefix_selected_only_on_internal_Time_MAE':True,
            'full_official_row_fields':True,'query_labels_used_for_fit_or_memory':False,
            'fit_only_support_quantiles':thresholds.tolist(),'fit_only_integration_widths':widths.tolist()}
        return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=train,
                    selected_settings=settings,curves=curves)
