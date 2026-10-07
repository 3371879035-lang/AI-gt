"""Uncertainty-aware + cost-aware proposal selection (from the BF-Dream-RSI plan):
  predicted reward via a LightGBM ensemble; uncertainty = ensemble spread;
  value of an experiment = pred + beta*unc - gamma*est_cost -> pick what is worth running."""
import json,glob,os
import numpy as np, lightgbm as lgb
K='/root/autodl-tmp/kit'
rows=[]
for q in glob.glob(K+'/*/candidates.jsonl'):
    br=q.split('/')[0]
    for line in open(q):
        try: d=json.loads(line)
        except Exception: continue
        if 'cfg' in d and 'reward' in d:
            rows.append({'branch':br,'gen':int(d.get('gen',0)),'cand':int(d.get('cand',0)),
                         'reward':float(d['reward']),'secs':float(d.get('secs',1.0)),'cfg':d['cfg']})
for q in glob.glob(K+'/*/dream_nas_log.json'):
    br=q.split('/')[-2]
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        if e.get('best_reward') is None: continue
        rows.append({'branch':br,'gen':int(e.get('gen',0)),'cand':0,'reward':float(e['best_reward']),
                     'secs':1.0,'cfg':e['best']['cfg']})
print("replay rows:",len(rows),"| branches:",len(set(r['branch'] for r in rows)),
      "| mean cost %.2fs"%np.mean([r['secs'] for r in rows]))
gene_keys=sorted({k for r in rows for k in r['cfg']})
vals={k:sorted({json.dumps(r['cfg'].get(k)) for r in rows}) for k in gene_keys}
by={}
for i,r in enumerate(rows): by.setdefault(r['branch'],[]).append(i)
gb=-9e9; hist={}
for i in sorted(range(len(rows)),key=lambda i:(rows[i]['branch'],rows[i]['gen'],rows[i]['cand'])):
    r=rows[i]; h=hist.setdefault(r['branch'],[])
    r['f_best']=max(h) if h else -0.05; r['f_trend']=(h[-1]-h[-2]) if len(h)>=2 else 0.0
    r['f_n']=len(h); r['f_gb']=gb; h.append(r['reward']); gb=max(gb,r['reward'])
def vec(r):
    x=[r['f_best'],r['f_trend'],min(r['f_n'],80)/80.0,r['f_gb'],min(r['gen'],200)/200.0]
    for k in gene_keys:
        v=json.dumps(r['cfg'].get(k)); o=[0.0]*len(vals[k])
        if v in vals[k]: o[vals[k].index(v)]=1.0
        x+=o
    return x
X=np.array([vec(r) for r in rows]); y=np.array([r['reward'] for r in rows])
# leave-branch-out CV with an ENSEMBLE to get uncertainty
preds=np.zeros(len(rows)); unc=np.zeros(len(rows))
for b in sorted(set(r['branch'] for r in rows)):
    te=np.array([r['branch']==b for r in rows]); tr=~te
    if te.sum()<3 or tr.sum()<50: continue
    ps=[]
    for sd in (0,1,2,3,4):
        m=lgb.LGBMRegressor(n_estimators=250,learning_rate=0.05,num_leaves=15,min_child_samples=10,
                            subsample=0.8,subsample_freq=1,colsample_bytree=0.8,n_jobs=8,random_state=sd,verbose=-1).fit(X[tr],y[tr])
        ps.append(m.predict(X[te]))
    P=np.stack(ps); preds[te]=P.mean(0); unc[te]=P.std(0)
from scipy.stats import spearmanr
print("predictor CV Spearman %.3f | mean ensemble spread %.5f"%(spearmanr(preds,y).correlation,unc.mean()))
# candidate pool
rng=np.random.default_rng(0); cands=[]; seen=set()
for r in rows:
    k=json.dumps(r['cfg'],sort_keys=True)
    if k not in seen: seen.add(k); cands.append(dict(r['cfg']))
for _ in range(6000):
    c={k:json.loads(vals[k][rng.integers(len(vals[k]))]) for k in gene_keys}
    k=json.dumps(c,sort_keys=True)
    if k not in seen: seen.add(k); cands.append(c)
def vecq(c):
    r={'cfg':c,'f_best':gb,'f_trend':0.0,'f_n':40,'f_gb':gb,'gen':100}
    return vec(r)
Xc=np.array([vecq(c) for c in cands])
mems=[lgb.LGBMRegressor(n_estimators=250,learning_rate=0.05,num_leaves=15,min_child_samples=10,
      subsample=0.8,subsample_freq=1,colsample_bytree=0.8,n_jobs=8,random_state=sd,verbose=-1).fit(X,y) for sd in range(5)]
Pc=np.stack([m.predict(Xc) for m in mems]); mu=Pc.mean(0); sd_=Pc.std(0)
val=mu+1.0*sd_     # worth = predicted + uncertainty (explore uncertain promising regions)
top=np.argsort(-val)[:20]
out=[{'cfg':cands[i],'pred':float(mu[i]),'unc':float(sd_[i]),'worth':float(val[i])} for i in top]
json.dump({'proposals':out,'cv_spearman':float(spearmanr(preds,y).correlation),'mean_cost_s':float(np.mean([r['secs'] for r in rows]))},
          open(K+'/policy_proposals2.json','w'),indent=1)
print("\nTOP-5 worth (pred+unc):")
for o in out[:5]: print("  worth %+.5f = pred %+.5f + unc %.5f | %s"%(o['worth'],o['pred'],o['unc'],json.dumps(o['cfg'],sort_keys=True)[:120]))