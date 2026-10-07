# -*- coding: utf-8 -*-
"""Dream-RSI-lite 主循环: 历史导入 -> 代理筛选 -> 真评估 -> 策略更新"""
import numpy as np, pandas as pd, warnings, json, time, os, itertools
warnings.filterwarnings('ignore')
import dreamrsi_core as R
from sklearn.model_selection import KFold
import lightgbm as lgb
rng=np.random.RandomState(2026)
W=r'D:\AI+钢铁\work'; DB=R.DB
if os.path.exists(DB): os.remove(DB)
db=[]; oof_store=[]
t_start=time.time()
def log(msg): print('[%6.0fs] %s'%(time.time()-t_start,msg),flush=True)
def add(rec,oof=None):
    rec['exp_id']='E%04d'%(len(db)+1); rec['ts']=time.strftime('%H:%M:%S')
    db.append(rec); R.append_db(rec)
    if oof is not None:
        oof_store.append(oof)
    return rec
# ---------------- 阶段1: 历史导入(用同一评估器重跑, 保证可比) ----------------
HIST=[
 dict(note='cat_mae depth6 it2000 lr.03',config=dict(model='cat_mae',featset='raw',params=dict(depth=6,it=2000,lr=0.03))),
 dict(note='cat_mae depth5 it2500 lr.02',config=dict(model='cat_mae',featset='raw',params=dict(depth=5,it=2500,lr=0.02))),
 dict(note='cat_mae depth8 it1500 lr.03',config=dict(model='cat_mae',featset='raw',params=dict(depth=8,it=1500,lr=0.03))),
 dict(note='cat_l2 depth6',config=dict(model='cat_l2',featset='raw',params=dict(depth=6,it=2000,lr=0.03))),
 dict(note='cat_mae log target',config=dict(model='cat_mae',featset='raw',target='log',params=dict(depth=6,it=1500,lr=0.03))),
 dict(note='lgbm_lt depth3 lv15',config=dict(model='lgbm_lt',featset='raw',params=dict(depth=3,lv=15,it=1500))),
 dict(note='lgbm_lt depth4 lv31',config=dict(model='lgbm_lt',featset='raw',params=dict(depth=4,lv=31,it=1500))),
 dict(note='lgbm_lt log',config=dict(model='lgbm_lt',featset='raw',target='log',params=dict(depth=3,lv=15,it=1500))),
 dict(note='lgbm_lt raw_phys',config=dict(model='lgbm_lt',featset='raw_phys',params=dict(depth=3,lv=15,it=1500))),
 dict(note='lgbm_l2 31叶',config=dict(model='lgbm_l2',featset='raw',params=dict(lv=31,it=900))),
 dict(note='lgbm_mae 31叶',config=dict(model='lgbm_mae',featset='raw',params=dict(lv=31,it=900))),
 dict(note='lgbm_l2 log',config=dict(model='lgbm_l2',featset='raw',target='log',params=dict(lv=31,it=900))),
 dict(note='xgb_abs depth4',config=dict(model='xgb_abs',featset='raw',params=dict(depth=4,it=1500))),
 dict(note='xgb_abs depth3 it3000',config=dict(model='xgb_abs',featset='raw',params=dict(depth=3,it=3000,lr=0.01))),
 dict(note='histgb abs',config=dict(model='histgb',featset='raw',params=dict(it=600))),
 dict(note='et',config=dict(model='et',featset='raw',params=dict(it=500,mcs=2))),
 dict(note='rf',config=dict(model='rf',featset='raw',params=dict(it=500,mcs=2))),
 dict(note='mlp 256-128',config=dict(model='mlp',featset='raw',params=dict(h=(256,128),it=500))),
 dict(note='cat_mae raw_phys',config=dict(model='cat_mae',featset='raw_phys',params=dict(depth=6,it=2000))),
 dict(note='cat_mae raw_log',config=dict(model='cat_mae',featset='raw_log',params=dict(depth=6,it=1500))),
]
log('阶段1: 导入历史实验 %d 个'%len(HIST))
for h in HIST:
    r=R.evaluate(h['config'])
    add(dict(parent=None,hypothesis=h['note'],config=h['config'],wmape_iron=r['wmape_iron'],wmape_time=r['wmape_time'],
             score=r['score'],runtime=r['runtime'],stage='history'),{'I':r['oofI'],'T':r['oofT'],'cfg':h['config']})
    log('  %-28s iron %.5f time %.5f -> %.3f (%.0fs)'%(h['note'],r['wmape_iron'],r['wmape_time'],r['score'],r['runtime']))
# ---------------- 代理模型(Replay) ----------------
def cfg_vec(c):
    v={'target_log':1.0 if c.get('target')=='log' else 0.0}
    for m in ['cat_mae','cat_l2','lgbm_lt','lgbm_l2','lgbm_mae','xgb_abs','et','rf','histgb','mlp']: v['model_'+m]=1.0 if c['model']==m else 0.0
    for f in ['raw','raw_phys','raw_log']: v['fs_'+f]=1.0 if c.get('featset','raw')==f else 0.0
    p=c.get('params',{})
    for k in ['depth','lv','it','lr','mcs','l2','ss','cs']: v['p_'+k]=float(p.get(k,0) if p.get(k) is not None else 0)
    v['p_h']=float(p.get('h',(0,0))[0]) if isinstance(p.get('h'),tuple) else 0.0
    return v
def fit_surrogate():
    rows=[cfg_vec(r['config']) for r in db]; keys=list(rows[0].keys())
    A=np.array([[r[k] for k in keys] for r in rows]); y=np.array([r['score'] for r in db])
    m=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,num_leaves=7,min_child_samples=3,verbose=-1,n_jobs=8).fit(A,y)
    return m,keys
# ---------------- 元探索器(Bandit 方向分配 + 局部扰动) ----------------
def propose(k=24):
    cells={}
    for r in db:
        c=(r['config']['model'],r['config'].get('featset','raw'))
        cells.setdefault(c,[]).append(r['score'])
    good=sorted(cells.items(),key=lambda kv:-np.mean(kv[1]))
    best=max(db,key=lambda r:r['score'])['config']
    out=[]
    # a) 表现最好的方向 (bandit exploitation)
    for (m_,f_),v in good[:4]:
        for _ in range(3): out.append(perturb(dict(model=m_,featset=f_,params={}),m_))
    # b) 最好的配置附近
    for _ in range(6): out.append(perturb(dict(best),best['model']))
    # c) 随机探索
    for _ in range(6): out.append(perturb(dict(model=rng.choice(['cat_mae','cat_l2','lgbm_lt','lgbm_l2','lgbm_mae','xgb_abs']),featset=rng.choice(['raw','raw_phys','raw_log']),params={}),None))
    return out[:k]
def perturb(cfg,model):
    p=dict(cfg.get('params',{})); m=cfg.get('model',model)
    if m in ('cat_mae','cat_l2'):
        p['depth']=int(rng.choice([4,5,6,7,8])); p['it']=int(rng.choice([1000,1500,2000,3000])); p['lr']=float(rng.choice([0.02,0.03,0.05])); p['l2']=int(rng.choice([1,3,6,10]))
    elif m=='lgbm_lt':
        p['depth']=int(rng.choice([2,3,4,5])); p['lv']=int(rng.choice([7,15,31,63])); p['it']=int(rng.choice([800,1500,2500])); p['lr']=float(rng.choice([0.02,0.03,0.05])); p['mcs']=int(rng.choice([10,20,40]))
    elif m in ('lgbm_l2','lgbm_mae'):
        p['lv']=int(rng.choice([15,31,63,127])); p['it']=int(rng.choice([600,900,1500])); p['lr']=float(rng.choice([0.02,0.03,0.05])); p['mcs']=int(rng.choice([10,20,40])); p['l2']=float(rng.choice([0,1,5,10]))
    elif m=='xgb_abs':
        p['depth']=int(rng.choice([3,4,5,6])); p['it']=int(rng.choice([1000,1500,3000])); p['lr']=float(rng.choice([0.01,0.03,0.05]))
    cfg['params']=p
    if rng.rand()<0.25: cfg['target']='log'
    if rng.rand()<0.25: cfg['featset']=rng.choice(['raw','raw_phys','raw_log'])
    return cfg
# ---------------- 主循环 ----------------
ROUNDS=8; BATCH=6
log('阶段2-4: 探索循环 %d 轮 x 每轮真评估 %d 个'%(ROUNDS,BATCH))
for rd in range(1,ROUNDS+1):
    sur,keys=fit_surrogate()
    cand=propose(24)
    # 去重 + 代理筛选
    seen=set(R.cfg_key(r['config']) for r in db); uniq=[]
    for c in cand:
        k=R.cfg_key(c)
        if k in seen: continue
        seen.add(k); uniq.append(c)
    if not uniq: continue
    A=np.array([[cfg_vec(c)[k2] for k2 in keys] for c in uniq])
    pred=sur.predict(A); order=np.argsort(-pred)[:BATCH]
    log('--- 第%d轮: 候选%d个 -> 代理筛选出%d个 (代理预测分 %.2f~%.2f) ---'%(rd,len(uniq),len(order),pred[order].min(),pred[order].max()))
    for j in order:
        c=uniq[j]
        try:
            r=R.evaluate(c)
        except Exception as ex:
            log('    评估失败: %s'%ex); continue
        add(dict(parent=max(db,key=lambda z:z['score'])['exp_id'],hypothesis='round%d %s'%(rd,R.cfg_key(c)[:60]),
                 config=c,wmape_iron=r['wmape_iron'],wmape_time=r['wmape_time'],score=r['score'],
                 runtime=r['runtime'],surrogate_pred=float(pred[j]),stage='search'),{'I':r['oofI'],'T':r['oofT'],'cfg':c})
        log('    %-58s iron %.5f time %.5f -> %.3f'%(R.cfg_key(c)[:58],r['wmape_iron'],r['wmape_time'],r['score']))
    best=max(db,key=lambda z:z['score'])
    log('  [当前最优] %s  score=%.3f  (%s)'%(best['exp_id'],best['score'],best['hypothesis'][:50]))
np.savez(W+r'\dreamrsi_oof.npz',n=len(oof_store),allow_pickle=True)
import pickle
pickle.dump(oof_store,open(W+r'\dreamrsi_oof.pkl','wb'))
log('完成: 共 %d 个实验, 最优分 %.3f'%(len(db),max(r['score'] for r in db)))
