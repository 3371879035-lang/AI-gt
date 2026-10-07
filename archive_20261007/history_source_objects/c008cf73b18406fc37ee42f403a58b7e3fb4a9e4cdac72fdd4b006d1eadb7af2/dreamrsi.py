# -*- coding: utf-8 -*-
"""Dream-RSI / RRSI 框架 (为本题定制的 lite 实现)
   ① 发现历史库 ② Replay 代理 ③ Proposer(退火预算+新颖性) ④ Selector(Critic+Pruner) ⑤ 部署
"""
import numpy as np, pandas as pd, json, os, time, itertools, warnings, hashlib
warnings.filterwarnings('ignore')
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
W=r'D:\AI+钢铁\work'; HIST=W+r'\rrsi\history.jsonl'; SURRO=W+r'\rrsi\surrogate.pkl'; POL=W+r'\rrsi\policy.json'
# ---------------- ① 发现历史库 ----------------
def load_hist():
    if not os.path.exists(HIST): return []
    return [json.loads(l) for l in open(HIST,encoding='utf-8') if l.strip()]
def append_hist(rec):
    with open(HIST,'a',encoding='utf-8') as f: f.write(json.dumps(rec,ensure_ascii=False)+'\n')
def desc_vec(d):
    """提案描述符 -> 数值向量 (供 replay 代理使用)"""
    v={}
    v['type_rbf']=1. if d.get('kernel','rbf')=='rbf' else 0.
    v['type_lap']=1. if d.get('kernel')=='lap' else 0.
    v['type_rq']=1. if d.get('kernel')=='rq' else 0.
    v['branch_time']=1. if d.get('branch')=='time' else 0.
    v['branch_i35']=1. if d.get('branch')=='i35' else 0.
    v['branch_i50']=1. if d.get('branch')=='i50' else 0.
    v['log_gamma']=np.log(max(d.get('gamma',1.),1e-6))
    v['log_alpha']=np.log(max(d.get('alpha',0.03),1e-8))
    v['pair_weight']=float(d.get('pair_weight',0.))
    v['n_pair']=float(len(d.get('pairs',[]) or []))
    v['n_feat']=float(len(d.get('features',[]) or []))
    v['budget']=float(d.get('budget',1))
    v['family_id']=float(d.get('family_id',0))
    v['blend_w']=float(d.get('blend_w',0.75))
    v['c_latent']=float(d.get('c',0.35))
    return v
def fit_surrogate(hist):
    rows=[desc_vec(h['proposal']) for h in hist if h.get('deployed')]
    if len(rows)<6: return None,None
    keys=list(rows[0].keys()); A=np.array([[r[k] for k in keys] for r in rows])
    y=np.array([h['robust_score'] for h in hist if h.get('deployed')])
    m=lgb.LGBMRegressor(n_estimators=200,learning_rate=0.06,num_leaves=7,min_child_samples=3,verbose=-1,n_jobs=8).fit(A,y)
    return m,keys
def predict_surrogate(m,keys,d):
    if m is None: return 0.0,1.0
    x=np.array([[desc_vec(d)[k] for k in keys]]); return float(m.predict(x)[0]),1.0
# ---------------- ③ Proposer 策略 (RRSI: 退火预算 + 新颖性) ----------------
FAMILIES=['time_kernel','iron_latent','blend_weight','new_pair','feature_subset']
def propose(policy,hist,n_prop,rng):
    exposure={f:sum(1 for h in hist if h['proposal'].get('family')==f) for f in FAMILIES}
    budget_max=max(1,int(round(policy['k0']*(policy['decay']**policy['round']))))
    out=[]
    for _ in range(n_prop):
        w=np.array([1.0/np.sqrt(1+exposure[f]) for f in FAMILIES])   # 新颖性: 未见过的族权重更高
        w=w/w.sum()
        fam=rng.choice(FAMILIES,p=w)
        k=rng.randint(1,budget_max+1)     # 退火编辑预算: 一次改动几个组件
        d=dict(family=fam,budget=int(k),family_id=FAMILIES.index(fam))
        g0=float(np.exp(rng.uniform(np.log(0.4),np.log(2.5))))
        if fam=='time_kernel':
            d.update(branch='time',kernel=rng.choice(['rbf','lap','rq'],p=[.6,.25,.15]),
                     gamma=g0,alpha=float(np.exp(rng.uniform(np.log(0.005),np.log(0.1)))),
                     pair_weight=float(rng.choice([0.,0.15,0.25,0.35])),
                     features=None,blend_w=float(rng.uniform(0.6,0.9)))
        elif fam in ('iron_latent','new_pair'):
            d.update(branch=rng.choice(['i35','i50']),kernel='rbf',gamma=g0,
                     alpha=float(np.exp(rng.uniform(np.log(0.1),np.log(1.0)))),
                     pair_weight=0.,features=None,c=(0.35 if rng.rand()<.5 else 0.50))
            if fam=='new_pair':
                d['pairs']=[tuple(rng.choice(['coal_rate','all_quality','total_press_diff','furnace_throat_temp','hot_air_temp','air_press_ratio','spout_no'],2,replace=False))]
        elif fam=='feature_subset':
            d.update(branch='time',kernel='rbf',gamma=g0,alpha=0.03,pair_weight=0.25,
                     features=list(rng.choice(['total_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no'],rng.randint(4,8),replace=False)))
        else:
            d.update(branch='time',kernel='rbf',gamma=1.,alpha=0.03,pair_weight=0.25,blend_w=float(rng.uniform(0.5,1.0)))
        out.append(d)
    return out
# ---------------- ④ Selector: Critic + Pruner (RRSI 目标) ----------------
def select_robust(prog,critn,exposure,min_gain=0.002,win_thr=0.8,worst_thr=-0.005):
    p=np.array(prog); c=np.array(critn)
    wins_p=(p>0).mean(); wins_c=(c>0).mean()
    mean_p=p.mean(); mean_c=c.mean()
    lcb_p=mean_p-1.96*p.std(ddof=1)/np.sqrt(len(p)) if len(p)>1 else mean_p
    lcb_c=mean_c-1.96*c.std(ddof=1)/np.sqrt(len(c)) if len(c)>1 else mean_c
    robust=min(lcb_p,lcb_c)-0.001*np.log(1+exposure)
    ok=(wins_p>=win_thr) and (wins_c>=win_thr) and (p.min()>=worst_thr) and (mean_p>=min_gain) and (mean_c>=min_gain) and (robust>0)
    return dict(wins_proposal=float(wins_p),wins_critic=float(wins_c),mean_proposal=float(mean_p),mean_critic=float(mean_c),
                min_proposal=float(p.min()),min_critic=float(c.min()),lcb_proposal=float(lcb_p),lcb_critic=float(lcb_c),
                robust_score=float(robust),promoted=bool(ok))
print('框架模块已就绪')

