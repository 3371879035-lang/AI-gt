"""Offline fixed-budget model definitions; no external/pretrained parameters."""
from __future__ import annotations
import copy
import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

CONFIGS={
 'cat_mae':dict(kind='cat',loss='MAE',iterations=500,depth=5,history=True),
 'cat_nohist':dict(kind='cat',loss='MAE',iterations=500,depth=5,history=False),
 'cat_recent':dict(kind='cat',loss='MAE',iterations=400,depth=4,history=True,half_life_days=60),
 'lgb_mae':dict(kind='lgb',loss='regression_l1',iterations=400,leaves=15,history=True),
 'lgb_rmse':dict(kind='lgb',loss='regression',iterations=300,leaves=15,history=True),
 'mlp':dict(kind='mlp',history=True,epochs=120),
 'cat_compact':dict(kind='cat',loss='MAE',iterations=350,depth=4,history=True,compact=True),
 'cat_rate':dict(kind='cat',loss='MAE',iterations=400,depth=4,history=True,compact=True,target_mode='rate'),
 'cat_residual':dict(kind='cat',loss='MAE',iterations=400,depth=4,history=True,compact=True,target_mode='residual'),
}

def feature_selection(names,config):
    keep=[]
    for i,n in enumerate(names):
        if not config.get('history',True) and n.startswith('hist_'): continue
        if config.get('compact'):
            if n in ['year_sin','year_cos','weekday_sin','weekday_cos']: continue
            if n.startswith('op_') and not (n.endswith('_last') or n.endswith('_mean24h') or n.endswith('_mean72h')): continue
            if n.startswith('burden_') and not n.endswith('_last'): continue
        keep.append(i)
    return np.array(keep,int)

def residual_base(X,names):
    cols=[names.index('hist_same_28d_iron_median'),names.index('hist_same_28d_time_median')]
    return np.where(np.isnan(X[:,cols]),np.array([500.,125.]),X[:,cols])

class TorchMLP:
    def __init__(self,epochs=120,seed=42): self.epochs=epochs; self.seed=seed
    def fit(self,X,y):
        import torch
        from torch import nn
        torch.set_num_threads(2); torch.manual_seed(self.seed)
        rng=np.random.default_rng(self.seed)
        self.median=np.nanmedian(X,axis=0); self.median=np.nan_to_num(self.median)
        z=np.where(np.isnan(X),self.median,X)
        self.mean=z.mean(0); self.std=z.std(0); self.std[self.std<1e-6]=1
        z=np.clip((z-self.mean)/self.std,-8,8).astype(np.float32)
        self.ymean=y.mean(0).astype(np.float32); self.ystd=y.std(0).astype(np.float32)
        yy=((y-self.ymean)/self.ystd).astype(np.float32)
        self.net=nn.Sequential(nn.Linear(X.shape[1],64),nn.ReLU(),nn.Dropout(.15),
                               nn.Linear(64,32),nn.ReLU(),nn.Dropout(.10),nn.Linear(32,2))
        opt=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.015)
        xt=torch.from_numpy(z); yt=torch.from_numpy(yy)
        loss_weight=torch.from_numpy(self.ystd/self.ymean)
        for epoch in range(self.epochs):
            self.net.train()
            # Fixed-budget schedule; validation set never enters optimizer/early stopping.
            for g in opt.param_groups: g['lr']=.001*(.2+.8*(1-epoch/self.epochs))
            order=rng.permutation(len(X))
            for start in range(0,len(X),128):
                ids=order[start:start+128]; opt.zero_grad()
                loss=(torch.abs(self.net(xt[ids])-yt[ids])*loss_weight).mean()
                loss.backward(); opt.step()
        self.net.eval(); return self
    def predict(self,X):
        import torch
        z=np.where(np.isnan(X),self.median,X)
        z=np.clip((z-self.mean)/self.std,-8,8).astype(np.float32)
        with torch.no_grad(): return self.net(torch.from_numpy(z)).numpy()*self.ystd+self.ymean

def fit_model(X,y,times,names,config,seed=42):
    cols=feature_selection(names,config); x=X[:,cols]
    y=y.copy(); mode=config.get('target_mode','direct')
    if mode=='rate': y[:,0]=y[:,0]/y[:,1]
    if mode=='residual': y=y-residual_base(X,names)
    weights=None
    if 'half_life_days' in config:
        weights=2**(-(times.max()-times)/86400/config['half_life_days'])
    if config['kind']=='mlp':
        model=TorchMLP(config.get('epochs',120),seed).fit(x,y)
        return dict(kind='mlp',cols=cols,models=[model],config=config,seed=seed)
    models=[]
    for j in range(2):
        if config['kind']=='cat':
            model=CatBoostRegressor(iterations=config['iterations'],depth=config['depth'],
                learning_rate=.035,loss_function=config['loss'],l2_leaf_reg=10,random_strength=.5,
                thread_count=4,random_seed=seed,verbose=False,allow_writing_files=False)
        else:
            model=LGBMRegressor(n_estimators=config['iterations'],num_leaves=config['leaves'],
                learning_rate=.035,objective=config['loss'],min_child_samples=35,
                reg_lambda=10,reg_alpha=.2,colsample_bytree=.8,subsample=.85,subsample_freq=1,
                n_jobs=4,random_state=seed,verbosity=-1,deterministic=True,force_col_wise=True)
        model.fit(x,y[:,j],sample_weight=weights); models.append(model)
    return dict(kind=config['kind'],cols=cols,models=models,config=config,seed=seed,names=names)

def predict_model(bundle,X):
    x=X[:,bundle['cols']]
    if bundle['kind']=='mlp': p=bundle['models'][0].predict(x)
    else: p=np.column_stack([m.predict(x) for m in bundle['models']])
    mode=bundle['config'].get('target_mode','direct')
    if mode=='rate': p[:,0]*=p[:,1]
    if mode=='residual': p+=residual_base(X,bundle['names'])
    return np.maximum(p,1e-6)
