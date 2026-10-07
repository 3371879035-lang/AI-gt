"""Fit-only ordinal distributions of honest parent error, with frozen decoding.

Training uses official fit labels and independently OOF parent predictions.
Deployment accepts observed features and parent predictions only. A categorical
distribution supplies a monotone CDF; its interpolated median minimizes the
conditional absolute-error decision objective. This is a hypothesis, not proof
that proper distribution training will improve the competition metric.
"""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import models


def wmape(y,p,index):
    return float(np.abs(y[:,index]-p[:,index]).sum()/np.abs(y[:,index]).sum())


class OrdinalGrid:
    def fit(self,residual):
        r=np.asarray(residual,float)
        if r.ndim!=1 or not np.isfinite(r).all():raise ValueError('Finite fit residuals required')
        self.cuts=np.unique(np.quantile(r,[.1,.2,.35,.5,.65,.8,.9]))
        if len(self.cuts)<2:self.cuts=np.array([-.01,0.,.01])
        self.endpoints=np.r_[min(r.min(),self.cuts[0]-.001),self.cuts,max(r.max(),self.cuts[-1]+.001)]
        bins=self.encode(r)
        count=np.bincount(bins,minlength=len(self.cuts)+1).astype(float)+.5
        self.initial_prob=count/count.sum()
        return self

    def encode(self,residual):return np.searchsorted(self.cuts,residual,side='left').astype(np.int64)

    def median(self,probability):
        p=np.asarray(probability,float)
        if p.ndim!=2 or p.shape[1]!=len(self.cuts)+1 or not np.isfinite(p).all() or (p<0).any():
            raise ValueError('Invalid ordinal probabilities')
        if not np.allclose(p.sum(1),1.,atol=1e-6):raise ValueError('Probability mass must sum to one')
        cdf=np.column_stack([np.zeros(len(p)),p.cumsum(1)[:,:-1],np.ones(len(p))])
        upper=np.maximum(1,(cdf<.5).sum(1));lower=upper-1;rows=np.arange(len(p))
        weight=(.5-cdf[rows,lower])/np.maximum(cdf[rows,upper]-cdf[rows,lower],1e-12)
        return self.endpoints[lower]+weight*(self.endpoints[upper]-self.endpoints[lower])


def ordinal_loss(logits,bins,objective):
    if objective=='categorical':return F.cross_entropy(logits,bins)
    if objective!='cdf_rps':raise ValueError('Unknown distribution objective')
    cdf=logits.softmax(-1).cumsum(-1)[:,:-1]
    observed=(bins[:,None]<=torch.arange(cdf.shape[1],device=bins.device)[None,:]).to(cdf.dtype)
    return (cdf-observed).square().mean()


class OrdinalNetwork(nn.Module):
    def __init__(self,config,n_features,initial_prob):
        super().__init__();self.config=dict(config);self.bins=len(initial_prob)
        family=config.get('body_family','predictive_coding')
        if family=='mlp':
            self.body=nn.Sequential(nn.Linear(n_features,16),nn.SiLU(),nn.Linear(16,self.bins))
            last=self.body[-1]
            nn.init.zeros_(last.weight);last.bias.data.copy_(torch.tensor(np.log(initial_prob),dtype=last.bias.dtype))
        else:
            cfg={**config,'family':family,'raw_skip':False,'hidden':0,
                 'group_attention':family=='group_attention_pc'}
            self.body=models.make_model(cfg,n_features)
            for index,head in enumerate(self.body.task_heads):
                if not isinstance(head,nn.Linear):raise ValueError('Ordinal body needs linear task heads')
                new=nn.Linear(head.in_features,self.bins)
                nn.init.zeros_(new.weight);new.bias.data.copy_(torch.tensor(np.log(initial_prob),dtype=new.bias.dtype))
                self.body.task_heads[index]=new

    def forward(self,x,steps=None):
        if self.config.get('body_family')=='mlp':return self.body(x)
        out=self.body(x) if steps is None else self.body.forward_with_steps(x,int(steps))
        index=int(self.config.get('target_index',1))
        return out[:,index*self.bins:(index+1)*self.bins]


class OrdinalResidual:
    def __init__(self,config,names,seed):
        self.config=dict(config);self.names=list(names);self.seed=int(seed)
        self.index=int(config.get('target_index',1));self.enabled=True
        if self.index not in (0,1):raise ValueError('Unknown target index')

    def values(self,x,parent):
        x=np.asarray(x,float);p=np.asarray(parent,float)
        if x.ndim!=2 or x.shape[1]!=len(self.names) or p.shape!=(len(x),2):raise ValueError('Invalid inputs')
        if not np.isfinite(x).all() or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Finite positive predicted parents required')
        return np.column_stack([x,np.log(p[:,0]),np.log(p[:,1]),np.log(p[:,0]/p[:,1])])

    def initialize(self,x,y,parent):
        if not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive fit labels required')
        residual=np.log(y[:,self.index]/parent[:,self.index])
        self.grid=OrdinalGrid().fit(residual)
        self.scaler=StandardScaler().fit(self.values(x,parent))
        self.cfg=copy.deepcopy(self.config)
        groups=self.cfg.get('feature_groups')
        if groups is not None:
            if not isinstance(groups,dict):groups={str(i):g for i,g in enumerate(groups)}
            self.cfg['feature_groups']={**groups,'predicted_parent':list(range(len(self.names),len(self.names)+3))}
        self.body_family=self.config.get('body_family','predictive_coding')
        if self.body_family=='histogram':
            self.network=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=7,min_samples_leaf=40,
                learning_rate=.05,l2_regularization=10.,early_stopping=False,random_state=self.seed)
        else:
            torch.set_num_threads(1);torch.manual_seed(self.seed)
            self.network=OrdinalNetwork(self.cfg,len(self.names)+3,self.grid.initial_prob)
        return residual

    def probabilities(self,x,parent,steps=None):
        z=self.scaler.transform(self.values(x,parent)).astype(np.float32)
        if self.body_family=='histogram':
            full=np.zeros((len(x),len(self.grid.cuts)+1))
            full[:,self.network.classes_.astype(int)]=self.network.predict_proba(z)
            return full
        self.network.eval()
        with torch.no_grad():return self.network(torch.from_numpy(z),steps).softmax(-1).numpy()

    def predict_with_steps(self,x,parent,steps=None):
        out=np.asarray(parent,float).copy()
        if self.enabled:out[:,self.index]*=np.exp(self.grid.median(self.probabilities(x,parent,steps)))
        if not np.isfinite(out).all() or (out<=0).any():raise FloatingPointError('Invalid ordinal prediction')
        return out

    def predict(self,x,parent):return self.predict_with_steps(x,parent)

    def transform_manifest(self):
        return {'config':self.config,'target_index':self.index,'enabled_by_internal_selection':self.enabled,
                'cuts':self.grid.cuts.tolist(),'median_endpoints':self.grid.endpoints.tolist(),
                'initial_probability':self.grid.initial_prob.tolist(),'feature_mean':self.scaler.mean_.tolist(),
                'feature_scale':self.scaler.scale_.tolist(),'body_family':self.body_family,
                'parameter_count':sum(p.numel() for p in self.network.parameters()) if self.body_family!='histogram' else None,
                'fit_scope':'Feature scaler, error quantiles and model fit on fit rows with independent OOF parent only',
                'query_scope':'Observed features and model-predicted parent; no query labels or batch fitting',
                'decision':'Interpolated conditional residual median, explicit exact-parent fallback if internal selection chooses zero epochs',
                'training_objective':self.config.get('ordinal_objective','cdf_rps')}


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    if config.get('family')!='ordinal_residual':raise ValueError('Unknown ordinal experiment family')
    if selected_settings is None and selection_y is None:raise ValueError('Internal selection required')
    model=OrdinalResidual(config,names,seed);residual=model.initialize(x,y,parent)
    train_z=torch.tensor(model.scaler.transform(model.values(x,parent)).astype(np.float32))
    bins=model.grid.encode(residual);curves=[];refit=selected_settings is not None
    if model.body_family=='histogram':
        callback()
        with threadpool_limits(limits=1):model.network.fit(train_z.numpy(),bins)
        trial=model.predict(qx,qparent)
        if refit:model.enabled=bool(selected_settings['enabled'])
        else:model.enabled=wmape(selection_y,trial,model.index)<wmape(selection_y,qparent,model.index)
        curves=[{'stage':'fixed_decision_refit' if refit else 'internal_distribution_decision','enabled':model.enabled}]
        if not refit:curves[0].update(selection_parent_wmape=wmape(selection_y,qparent,model.index),selection_distribution_wmape=wmape(selection_y,trial,model.index))
        settings={'enabled':model.enabled,'epochs':120}
    else:
        target=torch.tensor(bins,dtype=torch.long)
        optimizer=torch.optim.AdamW(model.network.parameters(),lr=float(config.get('lr',.002)),weight_decay=.01)
        best=wmape(selection_y,qparent,model.index) if not refit else None
        chosen=0;best_state=copy.deepcopy(model.network.state_dict());stale=0
        limit=int(selected_settings['epochs'] if refit else config.get('max_epochs',180))
        generator=torch.Generator().manual_seed(int(seed));batch=int(config.get('batch_size',128))
        if not refit:curves.append({'epoch':0,'selection_wmape':best,'candidate':'exact unmodified parent','enabled':False})
        for epoch in range(1,limit+1):
            callback();model.network.train();order=torch.randperm(len(x),generator=generator);total=0.
            for start in range(0,len(x),batch):
                ix=order[start:start+batch];optimizer.zero_grad()
                loss=ordinal_loss(model.network(train_z[ix]),target[ix],config.get('ordinal_objective','cdf_rps'))
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite ordinal loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.network.parameters(),5.);optimizer.step();total+=float(loss.detach())*len(ix)
            if epoch%5==0 or epoch==limit:
                row={'epoch':epoch,'train_distribution_loss':total/len(x),'train_wmape':wmape(y,model.predict(x,parent),model.index)}
                if not refit:
                    value=wmape(selection_y,model.predict(qx,qparent),model.index);row['selection_wmape']=value
                    qz=torch.tensor(model.scaler.transform(model.values(qx,qparent)).astype(np.float32))
                    qb=torch.tensor(model.grid.encode(np.log(selection_y[:,model.index]/qparent[:,model.index])),dtype=torch.long)
                    with torch.no_grad():
                        row['selection_distribution_loss']=float(ordinal_loss(model.network(qz),qb,config.get('ordinal_objective','cdf_rps')))
                    if value<best:best=value;chosen=epoch;best_state=copy.deepcopy(model.network.state_dict());stale=0
                    else:stale+=5
                else:row['stage']='fixed_epoch_refit_no_selection_labels'
                curves.append(row)
                if not refit and epoch>=20 and stale>=30:break
        if refit:settings=dict(selected_settings);model.enabled=bool(settings['enabled'])
        else:
            model.network.load_state_dict(best_state);model.enabled=chosen>0;settings={'enabled':model.enabled,'epochs':chosen}
    return {'model':model,'prediction':model.predict(qx,qparent),'train_prediction':model.predict(x,parent),
            'curves':curves,'selected_settings':settings,'selected_iterations':settings['epochs']}
