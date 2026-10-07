"""DreamRSI policy layer: LEARN the structure-proposal policy from the replay world.
Replay = every recorded (gene config -> reward) attempt. Learn p(reward | config, state) with
leave-one-branch-out CV, then emit the top-K proposals for real execution (policy deployment)."""
import json,glob,os,math
import numpy as np
from pathlib import Path
K='/root/autodl-tmp/kit'
rows=[]; gene_keys=None
for q in glob.glob(K+'/*/dream_nas_log.json'):
    br=q.split('/')[-2]
    try: d=json.load(open(q))
    except Exception: continue
    space=d.get('space') or {}
    for e in d.get('log',[]):
        cfg=e.get('best',{}).get('cfg'); r=e.get('best_reward')
        if cfg is None or r is None: continue
        if gene_keys is None: gene_keys=sorted(cfg.keys())
        rows.append({'branch':br,'step':int(e.get('gen',0)),'reward':float(r),'cfg':cfg})
print("replay rows:",len(rows),"branches:",len(set(r['branch'] for r in rows)),"genes:",len(gene_keys or []))
if not rows: raise SystemExit("no replay data")
# ---- state features: per-branch best-so-far, trend, global best-so-far, step ----
by={}
for i,r in enumerate(rows): by.setdefault(r['branch'],[]).append(i)
order=sorted(range(len(rows)),key=lambda i:(rows[i]['branch'],rows[i]['step']))
gbest=-9e9; bstate={}
for i in order:
    r=rows[i]; b=r['branch']
    hist=bstate.setdefault(b,[])
    r['f_best']=max(hist) if hist else -9e9
    r['f_trend']=(hist[-1]-hist[-2]) if len(hist)>=2 else 0.0
    r['f_n']=len(hist)
    r['f_gbest']=gbest
    r['f_step']=r['step']
    hist.append(r['reward']); gbest=max(gbest,r['reward'])
# ---- one-hot genes + numeric state ----
vals={k:sorted({json.dumps(r['cfg'].get(k)) for r in rows}) for k in gene_keys}
def vec(r):
    x=[r['f_best'] if r['f_best']>-9e8 else -0.05, r['f_trend'], min(r['f_n'],50)/50.0,
       r['f_gbest'] if r['f_gbest']>-9e8 else -0.05, min(r['f_step'],200)/200.0]
    for k in gene_keys:
        v=json.dumps(r['cfg'].get(k)); o=[0.0]*len(vals[k]); o[vals[k].index(v)]=1.0; x+=o
    return x
X=np.array([vec(r) for r in rows],float); y=np.array([r['reward'] for r in rows],float)
import lightgbm as lgb
from scipy.stats import spearmanr
# leave-one-branch-out CV
branches=sorted(set(r['branch'] for r in rows)); preds=np.zeros(len(rows))
for b in branches:
    te=np.array([r['branch']==b for r in rows]); tr=~te
    if te.sum()<3 or tr.sum()<30: continue
    m=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,num_leaves=15,min_child_samples=10,n_jobs=8,random_state=0,verbose=-1)
    m.fit(X[tr],y[tr]); preds[te]=m.predict(X[te])
ok=[i for i in range(len(rows)) if preds[i]!=0 or True]
print("policy CV Spearman(pred,true) = %.3f"%spearmanr(preds,y).correlation)
# ---- train final predictor on all replay, then emit top-K proposals ----
m=lgb.LGBMRegressor(n_estimators=400,learning_rate=0.05,num_leaves=15,min_child_samples=10,n_jobs=8,random_state=1,verbose=-1).fit(X,y)
# candidate pool: all recorded configs + random recombinations of gene values
rng=np.random.default_rng(0)
cands=[]
seen=set()
for r in rows:
    k=json.dumps(r['cfg'],sort_keys=True)
    if k not in seen: seen.add(k); cands.append(dict(r['cfg']))
for _ in range(4000):
    cfg={k:json.loads(vals[k][rng.integers(len(vals[k]))]) for k in gene_keys}
    k=json.dumps(cfg,sort_keys=True)
    if k not in seen: seen.add(k); cands.append(cfg)
def vec_only(cfg,f_best=gbest,f_trend=0.0,f_n=20,f_step=100):
    r={'cfg':cfg,'f_best':f_best,'f_trend':f_trend,'f_n':f_n,'f_gbest':gbest,'f_step':f_step}
    return vec(r)
Xc=np.array([vec_only(c) for c in cands],float)
p=m.predict(Xc)
top=np.argsort(-p)[:20]
out=[{'cfg':cands[i],'pred':float(p[i])} for i in top]
json.dump({'proposals':out,'cv_spearman':float(spearmanr(preds,y).correlation)},open(K+'/policy_proposals.json','w'),indent=1)
print("\nTOP-10 policy proposals (predicted reward):")
for o in out[:10]:
    print("  %+.5f  %s"%(o['pred'],json.dumps(o['cfg'],sort_keys=True)[:150]))