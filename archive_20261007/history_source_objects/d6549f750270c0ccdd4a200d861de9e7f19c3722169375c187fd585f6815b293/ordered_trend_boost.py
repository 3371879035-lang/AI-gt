"""Fit-only trend plus native ordered oblivious-tree deviations.

Primary references: https://github.com/catboost/catboost and
https://arxiv.org/abs/1706.09516 . Uses installed CPU CatBoost from scratch.
Ordered permutations are not real time. A supervised fit-trend means the
composite does NOT inherit full unbiased-gradient theory for raw targets.
"""
import numpy as np, torch, catboost
from catboost import CatBoostRegressor,Pool
from sklearn.linear_model import Ridge
from model_common import threads

TIME_FIELDS=('total_press_diff','upper_press_diff','lower_press_diff','furnace_throat_temp',
             'hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no','coke_rate')
DEFAULTS=dict(target='Iron',origin='direct',link='log',loss='RMSE',boosting='Ordered',
              max_epochs=512,depth=6,learning_rate=.05)

class TrendPrep:
    def __init__(self,x,names,target):
        x=np.asarray(x,float)
        if len(names)!=22 or len(set(names))!=22 or x.shape[1]!=22 or 'spout_no' not in names:raise ValueError('Official fields required')
        if target=='Time' and any(n not in names for n in TIME_FIELDS):raise ValueError('Time schema missing')
        self.names=list(names);self.columns=[i for i,n in enumerate(names) if target=='Iron' or n in TIME_FIELDS]
        self.cat=names.index('spout_no');self.numeric=[i for i in self.columns if i!=self.cat]
        z=x[:,self.numeric];z=np.where(np.isfinite(z),z,np.nan)
        self.center=np.array([np.nanmedian(c) if np.isfinite(c).any() else 0. for c in z.T])
        z=np.where(np.isfinite(z),z,self.center);self.scale=np.maximum(z.std(0),1e-6)
        self.levels=np.unique(x[np.isfinite(x[:,self.cat]),self.cat]).tolist()
        if len(self.levels)>255:raise ValueError('One-hot category budget exceeded')
    def design(self,x):
        x=np.asarray(x,float);z=x[:,self.numeric];z=np.where(np.isfinite(z),z,self.center)
        z=np.clip((z-self.center)/self.scale,-8,8);cat=np.zeros((len(x),len(self.levels)+1));lookup={v:i for i,v in enumerate(self.levels)}
        for i,v in enumerate(x[:,self.cat]):cat[i,lookup.get(v,len(self.levels))]=1.
        return np.c_[z,cat]
    def pool(self,x,label=None):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=22:raise ValueError('Nx22 inputs required')
        a=x[:,self.columns].astype(object)
        ci=self.columns.index(self.cat)
        for i,v in enumerate(x[:,self.cat]):a[i,ci]=float(v).hex() if np.isfinite(v) else 'MISSING'
        for j in range(a.shape[1]):
            if j!=ci:
                for i in range(len(a)):
                    if not np.isfinite(float(a[i,j])):a[i,j]=np.nan
        return Pool(a,label=label,cat_features=[ci],feature_names=[self.names[i] for i in self.columns])

class OrderedTrendModel:
    def __init__(self,c,prep,trend,center,scale,tree,version=None):
        self.config=c;self.prep=prep;self.trend=trend;self.center=center;self.scale=scale;self.tree=tree
        self.version=catboost.__version__ if version is None else version
    @property
    def target_index(self):return 0 if self.config['target']=='Iron' else 1
    def baseline(self,x):return np.zeros(len(x)) if self.trend is None else self.trend.predict(self.prep.design(x))
    def decode(self,z,parent):
        coordinate=self.center+self.scale*z
        if self.config['link']=='log':coordinate=np.exp(np.clip(coordinate,-10,20))
        if self.config['origin']=='residual':coordinate=coordinate+parent[:,self.target_index]
        out=parent.copy();out[:,self.target_index]=coordinate;return out
    def predict(self,x,parent=None):
        threads();x=np.asarray(x,float);parent=np.asarray(parent,float)
        if parent.shape!=(len(x),2) or not np.isfinite(parent).all():raise ValueError('Matched finite parent required')
        z=self.baseline(x)
        if self.tree is not None and len(x):z=z+self.tree.predict(self.prep.pool(x),thread_count=1)
        return self.decode(z,parent)
    def save(self,path):
        torch.save(dict(config=self.config,prep=self.prep.__dict__,trend=self.trend,center=self.center,
                        scale=self.scale,tree=self.tree,version=self.version),path)
    @classmethod
    def load(cls,path):
        v=torch.load(path,map_location='cpu',weights_only=False)
        if v['version']!=catboost.__version__:raise ValueError('CatBoost version changed')
        prep=TrendPrep.__new__(TrendPrep);prep.__dict__.update(v.pop('prep'))
        v['c']=v.pop('config');return cls(prep=prep,**v)

class OwnedCallback:
    def __init__(self,callback):self.callback=callback
    def after_iteration(self,info):
        if self.callback:self.callback()
        return True

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection OR fixed refit')
    if set(config)-set(DEFAULTS):raise ValueError('Unknown configuration')
    c={**DEFAULTS,**config}
    if c['target'] not in ('Iron','Time') or c['origin'] not in ('direct','residual') or c['link'] not in ('log','physical') or c['loss'] not in ('RMSE','MAE') or c['boosting'] not in ('Ordered','Plain'):
        raise ValueError('Undeclared mechanism')
    if c['origin']=='residual' and c['link']!='physical':raise ValueError('OOF residual is physical')
    if c['depth']!=6 or c['learning_rate']!=.05 or not 1<=int(c['max_epochs'])<=512:raise ValueError('No depth/rate/iteration grid')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<4 or x.ndim!=2 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2) or not all(np.isfinite(v).all() for v in (y,parent,query_parent)) or (y<=0).any():raise ValueError('Bad positive fit domain')
    if selection_y is None:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Refit recipe changed')
        epochs=int(selected_settings['epochs'])
        if not 0<=epochs<=c['max_epochs']:raise ValueError('Fixed epoch outside budget')
    else:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
        epochs=int(c['max_epochs'])
    if callback:callback()
    t=0 if c['target']=='Iron' else 1;target=y[:,t]-parent[:,t] if c['origin']=='residual' else y[:,t]
    coordinate=np.log(target) if c['link']=='log' else target
    center=0. if c['origin']=='residual' else float(np.median(coordinate));scale=max(float(coordinate.std()),1e-6)
    prep=TrendPrep(x,names,c['target']);normalized=(coordinate-center)/scale
    trend=None if c['origin']=='residual' else Ridge(alpha=1.).fit(prep.design(x),normalized)
    model=OrderedTrendModel(c,prep,trend,center,scale,None);base_fit=model.baseline(x);base_query=model.baseline(query_x)
    curves=[];best=float('inf');best_epoch=0
    def row(epoch,pf,pq):
        nonlocal best,best_epoch
        if callback:callback()
        fp=model.decode(base_fit+pf,parent);q=model.decode(base_query+pq,query_parent)
        v=dict(epoch=epoch,fit_target_mae=float(np.abs(fp[:,t]-y[:,t]).mean()),fit_rows=len(x),target=c['target'],
               fit_coordinate_residual_loss=float(np.mean((base_fit+pf-normalized)**2) if c['loss']=='RMSE' else np.mean(np.abs(base_fit+pf-normalized))),
               supervised_fit_trend=trend is not None,query_labels_used_for_training=False)
        if selection_y is not None:
            error=float(np.abs(q[:,t]-selection_y[:,t]).mean());v['selection_target_mae']=error
            if error<best-1e-8:best=error;best_epoch=epoch
        curves.append(v)
    row(0,np.zeros(len(x)),np.zeros(len(query_x)))
    if epochs:
        tree=CatBoostRegressor(iterations=epochs,depth=6,learning_rate=.05,loss_function=c['loss'],
          boosting_type=c['boosting'],grow_policy='SymmetricTree',bootstrap_type='Bayesian',bagging_temperature=1.,
          l2_leaf_reg=3.,random_strength=1.,leaf_estimation_iterations=1,one_hot_max_size=255,border_count=128,
          random_seed=int(seed),thread_count=1,task_type='CPU',has_time=False,boost_from_average=False,
          allow_writing_files=False,verbose=False)
        # There is NO eval_set, use_best_model or stopping truth passed to CatBoost.
        tree.fit(prep.pool(x,normalized-base_fit),callbacks=[OwnedCallback(callback)])
        for epoch,(pf,pq) in enumerate(zip(tree.staged_predict(prep.pool(x),thread_count=1),
                                          tree.staged_predict(prep.pool(query_x),thread_count=1)),1):row(epoch,pf,pq)
        chosen=best_epoch if selection_y is not None else epochs
        if chosen:
            if chosen<epochs:tree.shrink(chosen)
            model.tree=tree
    else:chosen=0
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,'target_order':['Iron','Time'],
      'unchanged_target':'Time' if t==0 else 'Iron','current_fit_linear_trend':trend is not None,'catboost_version':catboost.__version__,
      'native_ordered_boosting':c['boosting']=='Ordered','end_to_end_unbiased_gradient_claim':False,
      'algorithmic_permutation_not_sample_time':True,'no_eval_labels_in_tree_fit':True,'no_PC_in_this_branch':True,
      'full_Dream_RSI_RRSI':False,'query_labels_used_for_trend_refit':False}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings=settings,curves=curves)
