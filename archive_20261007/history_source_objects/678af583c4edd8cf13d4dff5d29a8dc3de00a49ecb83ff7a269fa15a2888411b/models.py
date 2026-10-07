"""Independent V2 models: prior code recipes plus tuned-capacity re-trainings.
All states are fitted afresh to the supplied training rows only.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import copy
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler,PolynomialFeatures,SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from catboost import CatBoostRegressor
from learnerclean import FEATURES,robust_scale,PredictiveReconciler
from physics import PhysicsView,PressureReconciler
from structure import StructureView

CONFIG={
 'median':('raw','median',{}),
 'B1_old':('raw','b1',{}),
 'B4_old':('structure','cat',dict(depth=1,iterations=100,loss_function='MAE',learning_rate=.05,l2_leaf_reg=10)),
 'raw_stump':('raw','cat',dict(depth=1,iterations=100,loss_function='MAE',learning_rate=.05,l2_leaf_reg=10)),
 'pc_old_latent':('pc_latent','cat',dict(depth=1,iterations=100,loss_function='MAE',learning_rate=.05,l2_leaf_reg=10)),
 'pc_old_dual3':('pc_dual','cat',dict(depth=3,iterations=200,loss_function='MAE',learning_rate=.03,l2_leaf_reg=30)),
 'ridge':('raw','ridge',dict(alpha=1.)),
 'poly2':('raw','poly',dict(alpha=10.)),
 'spline5':('raw','spline',dict(n_knots=5,alpha=1.)),
 'spline9':('raw','spline',dict(n_knots=9,alpha=10.)),
 'spline_physics':('physics','spline',dict(n_knots=5,alpha=10.)),
 'cat3_raw':('raw','cat',dict(depth=3,iterations=1200,learning_rate=.04,l2_leaf_reg=6,loss_function='RMSE')),
 'cat4_raw':('raw','cat',dict(depth=4,iterations=1000,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')),
 'cat6_raw':('raw','cat',dict(depth=6,iterations=1000,learning_rate=.035,l2_leaf_reg=10,loss_function='RMSE')),
 'cat4_mae':('raw','cat',dict(depth=4,iterations=1400,learning_rate=.035,l2_leaf_reg=6,loss_function='MAE')),
 'cat4_log':('raw','catlog',dict(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')),
 'cat_multi':('raw','catmulti',dict(depth=4,iterations=1100,learning_rate=.035,l2_leaf_reg=6,loss_function='MultiRMSE')),
 'cat4_structure':('structure','cat',dict(depth=4,iterations=1000,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')),
 'cat4_physics':('physics','cat',dict(depth=4,iterations=1000,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')),
 'cat4_structphysics':('structphysics','cat',dict(depth=4,iterations=1000,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')),
 'cat4_pc_latent':('pc_latent','cat',dict(depth=4,iterations=1000,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')),
 'cat4_pc_errors':('pc_errors','cat',dict(depth=4,iterations=1000,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')),
 'cat4_pc_dual':('pc_dual','cat',dict(depth=4,iterations=1000,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')),
 'cat4_pc_physics':('pc_physics','cat',dict(depth=4,iterations=1000,learning_rate=.035,l2_leaf_reg=6,loss_function='RMSE')),
 'lgb_l2':('raw','lgb',dict(objective='regression',n_estimators=900,num_leaves=15,min_child_samples=35,learning_rate=.025,reg_lambda=8.)),
 'lgb_l1':('raw','lgb',dict(objective='regression_l1',n_estimators=1200,num_leaves=15,min_child_samples=35,learning_rate=.025,reg_lambda=8.)),
 'xgb_l2':('raw','xgb',dict(objective='reg:squarederror',n_estimators=1000,max_depth=3,min_child_weight=12,learning_rate=.035,reg_lambda=10.,subsample=.9,colsample_bytree=.9,tree_method='hist')),
 'extra':('raw','extra',dict(n_estimators=400,min_samples_leaf=3,max_features=.9)),
 'svr':('raw','svr',dict(C=20.,epsilon=.03,gamma=.025)),
 'mlp_raw':('raw','neural',dict(kind='mlp',width=64,epochs=160)),
 'mlp_physics':('physics','neural',dict(kind='mlp',width=64,epochs=160)),
 'attention_raw':('raw','neural',dict(kind='attention',width=16,epochs=80)),
}
DERIVED={'pc_old_fastslow':('raw_stump','pc_old_latent'), 'cat4_pc_fastslow':('cat4_raw','cat4_pc_latent')}

class Views:
 def fit(self,x):
    self.n_train_=len(x);x=x.reset_index(drop=True)
    if list(x.columns)!=FEATURES+['spout_no']:raise ValueError('Input order/schema')
    self.structure=StructureView().fit(x)
    self.physics=PhysicsView(expanded=True).fit(x)
    self.coder=PredictiveReconciler(seed=817).fit(x[FEATURES].to_numpy(float))
    self.pressure=PressureReconciler(self.coder,eta=.1).fit(x[FEATURES].to_numpy(float))
    self._cache={}
    return self
 def all(self,x):
    x=x.reset_index(drop=True);a=x[FEATURES].to_numpy(float);port=x.spout_no.to_numpy(float)[:,None]-1
    raw=np.c_[a,port];ph=self.physics.transform(x).to_numpy(float)
    structure=self.structure.transform(x).drop(columns='spout_no').to_numpy(float)
    info=self.coder.transform(a);info2=self.pressure.transform(a)
    err=np.c_[info['errors'],info['quality'],info['gate']]
    return {'raw':raw,'structure':np.c_[structure,port], 'physics':np.c_[a,ph,port],
      'structphysics':np.c_[structure,ph,port], 'pc_latent':np.c_[info['latent'],port],
      'pc_errors':np.c_[a,err,port], 'pc_dual':np.c_[a,info['clean'],err,port],
      'pc_physics':np.c_[a,info2['clean'],info2['errors'],info2['gate'],ph,port]},info
 def get(self,x,view):return self.all(x)[0][view]

class SmallNet:
 def __init__(self,kind='mlp',width=64,epochs=160,seed=42):
    self.kind=kind;self.width=width;self.epochs=epochs;self.seed=seed
 def _net(self,d):
    import torch
    from torch import nn
    if self.kind=='mlp':
      return nn.Sequential(nn.Linear(d,self.width),nn.SiLU(),nn.Dropout(.08),nn.Linear(self.width,self.width),nn.SiLU(),nn.Linear(self.width,2))
    class FT(nn.Module):
      def __init__(s):
        super().__init__();w=self.width
        s.token_w=nn.Parameter(torch.randn(d,w)*.02);s.token_b=nn.Parameter(torch.randn(d,w)*.02)
        s.cls=nn.Parameter(torch.zeros(1,1,w))
        layer=nn.TransformerEncoderLayer(w,4,dim_feedforward=w*2,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
        s.enc=nn.TransformerEncoder(layer,2,enable_nested_tensor=False);s.out=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,2))
      def forward(s,x):
        t=x[:,:,None]*s.token_w+s.token_b
        t=torch.cat([s.cls.expand(len(x),-1,-1),t],1)
        return s.out(s.enc(t)[:,0])
    return FT()
 def fit(self,x,y):
    import torch
    torch.set_num_threads(1);torch.manual_seed(self.seed);torch.use_deterministic_algorithms(True)
    self.scaler=StandardScaler().fit(x);xx=self.scaler.transform(x).astype('float32')
    self.c=np.mean(y,0);self.s=np.maximum(np.std(y,0),1e-8)
    yy=((y-self.c)/self.s).astype('float32')
    net=self._net(x.shape[1]);self.param_count=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=.0015 if self.kind=='mlp' else .001,weight_decay=.02)
    rng=np.random.default_rng(self.seed);X=torch.from_numpy(xx);Y=torch.from_numpy(yy)
    hist=[]
    for ep in range(self.epochs):
      net.train();tot=0.
      for idx in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/128)))):
        out=net(X[idx]);loss=torch.nn.functional.smooth_l1_loss(out,Y[idx],beta=.15)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();tot+=float(loss.detach())*len(idx)
      hist.append(tot/len(x))
    self.history=hist;self.weights={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()};self.dim=x.shape[1]
    return self
 def predict(self,x):
    import torch
    torch.set_num_threads(1);net=self._net(self.dim);net.load_state_dict({k:torch.from_numpy(v) for k,v in self.weights.items()});net.eval()
    xx=torch.from_numpy(self.scaler.transform(x).astype('float32'))
    with torch.no_grad():a=torch.cat([net(xx[i:i+128]) for i in range(0,len(x),128)]).numpy()
    return a*self.s+self.c

class Model:
 def __init__(self,key,seed=42,small=False):self.key=key;self.seed=seed;self.small=small
 def fit(self,x,y,views,prepared=None):
    self.view,self.family,params=CONFIG[self.key];par=copy.deepcopy(params);self.config=par.copy()
    a=prepared[self.view] if prepared is not None else views.get(x,self.view)
    y=np.asarray(y,float);self.n_train_=len(y);self.med=np.median(y,0)
    self.c=y.mean(0);self.s=np.maximum(y.std(0),1e-8);yy=(y-self.c)/self.s
    if self.family=='median':return self
    if self.family=='b1':
      self.m=CatBoostRegressor(iterations=5 if self.small else 100,depth=1,loss_function='MAE',learning_rate=.035,l2_leaf_reg=8,random_seed=42,thread_count=1,verbose=False,allow_writing_files=False).fit(a,yy[:,0]);return self
    if self.family in ['cat','catlog','catmulti']:
      if self.small:par['iterations']=5
      par.update(random_seed=self.seed,thread_count=1,verbose=False,allow_writing_files=False)
      if self.family=='catlog':
        ly=np.log(y);self.c=ly.mean(0);self.s=np.maximum(ly.std(0),1e-8);yy=(ly-self.c)/self.s
      if self.family=='catmulti':self.m=CatBoostRegressor(**par).fit(a,yy)
      else:self.m=[CatBoostRegressor(**par).fit(a,yy[:,j]) for j in range(2)]
    elif self.family=='ridge':self.m=make_pipeline(StandardScaler(),Ridge(**par)).fit(a,yy)
    elif self.family=='poly':self.m=make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge(**par)).fit(a,yy)
    elif self.family=='spline':
      alpha=par.pop('alpha');self.m=make_pipeline(SplineTransformer(**par,degree=3,include_bias=False,knots='quantile',extrapolation='linear'),StandardScaler(),Ridge(alpha=alpha)).fit(a,yy)
    elif self.family=='svr':self.m=make_pipeline(StandardScaler(),MultiOutputRegressor(SVR(**par))).fit(a,yy)
    elif self.family=='extra':
      if self.small:par['n_estimators']=8
      self.m=ExtraTreesRegressor(**par,n_jobs=1,random_state=self.seed).fit(a,yy)
    elif self.family=='lgb':
      from lightgbm import LGBMRegressor
      if self.small:par['n_estimators']=5
      self.m=[LGBMRegressor(**par,n_jobs=1,random_state=self.seed,verbosity=-1,deterministic=True,force_col_wise=True).fit(a,yy[:,j]) for j in range(2)]
    elif self.family=='xgb':
      from xgboost import XGBRegressor
      if self.small:par['n_estimators']=5
      self.m=[XGBRegressor(**par,n_jobs=1,random_state=self.seed).fit(a,yy[:,j]) for j in range(2)]
    elif self.family=='neural':
      if self.small:par['epochs']=2
      self.m=SmallNet(**par,seed=self.seed).fit(a,y)
    else:raise ValueError(self.family)
    return self
 def predict(self,x,views,prepared=None):
    if self.family=='median':return np.tile(self.med,(len(x),1))
    a=prepared[self.view] if prepared is not None else views.get(x,self.view)
    if self.family=='b1':p=np.c_[self.m.predict(a)*self.s[0]+self.c[0],np.full(len(a),self.med[1])]
    elif self.family=='neural':p=self.m.predict(a)
    else:
      zz=np.c_[[v.predict(a) for v in self.m]].T if isinstance(self.m,list) else self.m.predict(a)
      p=zz*self.s+self.c
      if self.family=='catlog':p=np.exp(p)
    if p.shape!=(len(x),2) or not np.isfinite(p).all():raise ValueError('Bad prediction '+self.key)
    return np.maximum(p,0.)

def derived_predictions(pred,info):
    out={k:(1-info['gate'][:,None])*pred[a]+info['gate'][:,None]*pred[b] for k,(a,b) in DERIVED.items() if a in pred and b in pred}
    return out

def choose_blend(y,ps,max_members=4):
    """Development selection only. Finite greedy 20-step convex selection.
    Candidate universe: at most the four best individual MAEs per target.
    Penalize candidate diversity through small pool rather than hidden test tuning.
    """
    recipe=[]
    for j in range(2):
      names=sorted(ps,key=lambda k:float(np.mean(np.abs(ps[k][:,j]-y[:,j]))))[:max_members]
      cur=np.zeros(len(y));counts={k:0 for k in names}
      best=None;best_loss=np.inf
      for step in range(1,21):
        k=min(names,key=lambda n:float(np.mean(np.abs(y[:,j]-(cur+ps[n][:,j])/step))))
        cur+=ps[k][:,j];counts[k]+=1
        loss=float(np.mean(np.abs(y[:,j]-cur/step)))
        if loss<best_loss-1e-12:
          best_loss=loss;best={n:c/step for n,c in counts.items() if c}
      recipe.append(best)
    return recipe

def apply_blend(ps,recipe):
    return np.column_stack([sum(w*ps[k][:,j] for k,w in r.items()) for j,r in enumerate(recipe)])
