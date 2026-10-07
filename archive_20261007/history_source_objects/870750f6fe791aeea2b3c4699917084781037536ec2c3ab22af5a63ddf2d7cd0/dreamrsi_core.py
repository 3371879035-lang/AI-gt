# -*- coding: utf-8 -*-
"""Dream-RSI-lite for AIC 高炉(复赛V2)
   组件: 实验DB(jsonl) + 真评估器(CV) + Replay代理(GBM) + 元探索器(Bandit方向分配)
   全程离线, 只用官方数据"""
import numpy as np, pandas as pd, warnings, json, time, os, itertools
warnings.filterwarnings('ignore')
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostRegressor
W=r'D:\AI+钢铁\work'; TR=r'D:\AI+钢铁\复赛_train'
DB=W+r'\experiment_db.jsonl'
d=pd.read_csv(TR+r'\train_samples.csv').merge(pd.read_csv(TR+r'\train_features.csv'),on='sample_id')
C=[c for c in d.columns if c not in ('sample_id','tap_iron','tap_time_len')]
X0=d[C].values.astype(float); yI=d.tap_iron.values.astype(float); yT=d.tap_time_len.values.astype(float); n=len(X0)
i={c:k for k,c in enumerate(C)}
# ---------- 特征集构造 ----------
def featset(name):
    if name=='raw': return X0
    if name=='raw_phys':
        F=[X0,
           (X0[:,i['air_volume']]*X0[:,i['air_speed']]**2).reshape(-1,1),
           (X0[:,i['air_volume']]*X0[:,i['air_speed']]).reshape(-1,1),
           (X0[:,i['air_volume']]**2/np.maximum(X0[:,i['total_press_diff']],1e-6)).reshape(-1,1),
           (X0[:,i['oxygen']]/np.maximum(X0[:,i['air_volume']],1e-6)).reshape(-1,1),
           (X0[:,i['coal_rate']]/np.maximum(X0[:,i['air_volume']],1e-6)).reshape(-1,1),
           (X0[:,i['hot_air_temp']]*X0[:,i['air_volume']]).reshape(-1,1),
           (X0[:,i['furnace_top_temp_avg']]-X0[:,i['furnace_throat_temp']]).reshape(-1,1),
           (X0[:,i['lower_press_diff']]/np.maximum(X0[:,i['total_press_diff']],1e-6)).reshape(-1,1),
           (X0[:,i['upper_press_diff']]/np.maximum(X0[:,i['total_press_diff']],1e-6)).reshape(-1,1)]
        return np.hstack(F)
    if name=='raw_log':
        return np.hstack([X0, np.log(np.clip(X0,1e-6,None))])
    raise ValueError(name)
# ---------- 模型工厂 ----------
def build(cfg,seed=0):
    p=cfg.get('params',{}); m=cfg['model']
    if m=='cat_mae': return CatBoostRegressor(iterations=p.get('it',2000),learning_rate=p.get('lr',0.03),depth=p.get('depth',6),
                        l2_leaf_reg=p.get('l2',3),loss_function='MAE',verbose=0,thread_count=8,random_seed=seed,allow_writing_files=False)
    if m=='cat_l2':  return CatBoostRegressor(iterations=p.get('it',2000),learning_rate=p.get('lr',0.03),depth=p.get('depth',6),
                        l2_leaf_reg=p.get('l2',3),loss_function='RMSE',verbose=0,thread_count=8,random_seed=seed,allow_writing_files=False)
    if m=='lgbm_lt': return lgb.LGBMRegressor(objective='l2',n_estimators=p.get('it',1500),learning_rate=p.get('lr',0.03),num_leaves=p.get('lv',15),
                        max_depth=p.get('depth',3),min_child_samples=p.get('mcs',20),linear_tree=True,subsample=p.get('ss',0.8),
                        colsample_bytree=p.get('cs',0.8),verbose=-1,n_jobs=8,random_state=seed)
    if m=='lgbm_l2': return lgb.LGBMRegressor(objective='l2',n_estimators=p.get('it',900),learning_rate=p.get('lr',0.03),num_leaves=p.get('lv',31),
                        max_depth=p.get('depth',-1),min_child_samples=p.get('mcs',20),subsample=p.get('ss',0.8),colsample_bytree=p.get('cs',0.8),
                        reg_lambda=p.get('l2',1.0),verbose=-1,n_jobs=8,random_state=seed)
    if m=='lgbm_mae':return lgb.LGBMRegressor(objective='mae',n_estimators=p.get('it',900),learning_rate=p.get('lr',0.03),num_leaves=p.get('lv',31),
                        min_child_samples=p.get('mcs',20),subsample=p.get('ss',0.8),colsample_bytree=p.get('cs',0.8),verbose=-1,n_jobs=8,random_state=seed)
    if m=='xgb_abs': return xgb.XGBRegressor(objective='reg:absoluteerror',n_estimators=p.get('it',1500),learning_rate=p.get('lr',0.03),
                        max_depth=p.get('depth',4),subsample=p.get('ss',0.8),colsample_bytree=p.get('cs',0.8),reg_lambda=p.get('l2',1.0),n_jobs=8,random_state=seed)
    if m=='et':      return ExtraTreesRegressor(n_estimators=p.get('it',500),min_samples_leaf=p.get('mcs',2),n_jobs=8,random_state=seed)
    if m=='rf':      return RandomForestRegressor(n_estimators=p.get('it',500),min_samples_leaf=p.get('mcs',2),n_jobs=8,random_state=seed)
    if m=='histgb':  return HistGradientBoostingRegressor(loss='absolute_error',max_iter=p.get('it',600),learning_rate=p.get('lr',0.05),
                        max_leaf_nodes=p.get('lv',31),l2_regularization=p.get('l2',1.0))
    if m=='mlp':     return make_pipeline_mlp(p)
    raise ValueError(m)
from sklearn.pipeline import make_pipeline
def make_pipeline_mlp(p):
    return make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=tuple(p.get('h',(256,128))),early_stopping=True,
        n_iter_no_change=20,max_iter=p.get('it',500),random_state=0))
# ---------- 真评估器 ----------
def wm(y,p): return np.abs(y-p).sum()/np.abs(y).sum()
def evaluate(cfg, seeds=(0,), nfold=5, ret_oof=False):
    F=featset(cfg.get('featset','raw')); t0=time.time()
    tr_=cfg.get('target','id')
    oI=np.zeros(n); oT=np.zeros(n)
    for s in seeds:
        oI_s=np.zeros(n); oT_s=np.zeros(n)
        for tr,va in KFold(nfold,shuffle=True,random_state=s).split(F):
            yi_tr = np.log(yI[tr]) if tr_=='log' else yI[tr]
            yt_tr = np.log(yT[tr]) if tr_=='log' else yT[tr]
            m=build(cfg,seed=s).fit(F[tr],yi_tr); p=m.predict(F[va])
            oI_s[va]=np.exp(p) if tr_=='log' else p
            m=build(cfg,seed=s).fit(F[tr],yt_tr); p=m.predict(F[va])
            oT_s[va]=np.exp(p) if tr_=='log' else p
        oI+=oI_s/len(seeds); oT+=oT_s/len(seeds)
    wi,wt=wm(yI,oI),wm(yT,oT); sc=100-50*(wi+wt)
    return dict(wmape_iron=wi,wmape_time=wt,score=sc,runtime=time.time()-t0,oofI=oI,oofT=oT)
# ---------- 实验DB ----------
def load_db():
    if not os.path.exists(DB): return []
    return [json.loads(l) for l in open(DB,encoding='utf-8') if l.strip()]
def append_db(rec):
    with open(DB,'a',encoding='utf-8') as f: f.write(json.dumps(rec,ensure_ascii=False)+'\n')
def cfg_key(c):
    return json.dumps({k:v for k,v in sorted(c.items())},sort_keys=True,ensure_ascii=False)
if __name__=='__main__':
    print('数据: X %s  iron mean %.1f  time mean %.1f'%(X0.shape,yI.mean(),yT.mean()))
    print('特征集: raw %s | raw_phys %s | raw_log %s'%([featset('raw').shape],[featset('raw_phys').shape],[featset('raw_log').shape]))
    # 冒烟测试
    r=evaluate({'model':'lgbm_lt','featset':'raw','params':{'it':600}})
    print('冒烟测试 lgbm_lt: iron %.5f time %.5f score %.3f (%.0fs)'%(r['wmape_iron'],r['wmape_time'],r['score'],r['runtime']))
