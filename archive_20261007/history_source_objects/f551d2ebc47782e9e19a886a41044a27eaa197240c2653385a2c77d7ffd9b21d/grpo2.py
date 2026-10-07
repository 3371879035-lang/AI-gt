"""DreamRSI round 2 on the ENRICHED replay (per-candidate records, not just generation-best).
Learns (a) reward predictor for structure proposals, (b) 4-action controller params. Compares vs round 1."""
import json,glob,math,random,os
import numpy as np
from scipy.stats import spearmanr
K='/root/autodl-tmp/kit'
rows=[]
for q in glob.glob(K+'/*/candidates.jsonl'):
    br=q.split('/')[0]
    for line in open(q):
        try: d=json.loads(line)
        except Exception: continue
        if 'cfg' not in d or 'reward' not in d: continue
        rows.append({'branch':br,'gen':int(d.get('gen',0)),'cand':int(d.get('cand',0)),
                     'reward':float(d['reward']),'cfg':d['cfg']})
# also include the per-generation logs (older data)
for q in glob.glob(K+'/*/dream_nas_log.json'):
    br=q.split('/')[-2]
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        if e.get('best_reward') is None: continue
        rows.append({'branch':br,'gen':int(e.get('gen',0)),'cand':0,'reward':float(e['best_reward']),'cfg':e['best']['cfg']})
print("ENRICHED replay rows:",len(rows),"branches:",len(set(r['branch'] for r in rows)))
gene_keys=sorted({k for r in rows for k in r['cfg']})
vals={k:sorted({json.dumps(r['cfg'].get(k)) for r in rows}) for k in gene_keys}
# state features computed per branch in time order
by={}
for i,r in enumerate(rows): by.setdefault(r['branch'],[]).append(i)
gbest=-9e9; hist={}
for i in sorted(range(len(rows)),key=lambda i:(rows[i]['branch'],rows[i]['gen'],rows[i]['cand'])):
    r=rows[i]; h=hist.setdefault(r['branch'],[])
    r['f_best']=max(h) if h else -0.05; r['f_trend']=(h[-1]-h[-2]) if len(h)>=2 else 0.0
    r['f_n']=len(h); r['f_gbest']=gbest
    h.append(r['reward']); gbest=max(gbest,r['reward'])
def vec(r):
    x=[r['f_best'],r['f_trend'],min(r['f_n'],80)/80.0,r['f_gbest'],min(r['gen'],200)/200.0]
    for k in gene_keys:
        v=json.dumps(r['cfg'].get(k)); o=[0.0]*len(vals[k]); 
        if v in vals[k]: o[vals[k].index(v)]=1.0
        x+=o
    return x
X=np.array([vec(r) for r in rows]); y=np.array([r['reward'] for r in rows])
import lightgbm as lgb
preds=np.zeros(len(rows))
for b in sorted(set(r['branch'] for r in rows)):
    te=np.array([r['branch']==b for r in rows]); tr=~te
    if te.sum()<3 or tr.sum()<50: continue
    m=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,num_leaves=15,min_child_samples=10,n_jobs=8,random_state=0,verbose=-1).fit(X[tr],y[tr])
    preds[te]=m.predict(X[te])
rho=spearmanr(preds,y).correlation
print("ENRICHED reward-predictor CV Spearman = %.3f  (round1 on generation-best only: 0.764)"%rho)
# GRPO controller search on enriched replay (branch sequences = ordered candidate rewards)
seqs={}
for r in rows: seqs.setdefault(r['branch'],[]).append((r['gen'],r['cand'],r['reward']))
for b in seqs: seqs[b]=[x[2] for x in sorted(seqs[b])]
branches=[b for b in seqs if len(seqs[b])>=1]
def simulate(kill_frac,clone_frac,mut_strength,N=400,seed=0):
    rng=random.Random(seed); idx={b:0 for b in branches}; active=list(branches); best=-9e9; used=0
    while used<N:
        active=[b for b in active if idx[b]<len(seqs[b])]
        avail=[b for b in branches if idx[b]<len(seqs[b])]
        if not avail: break
        if not active: active=[rng.choice(avail)]
        if len(active)>3:
            rec={b:(seqs[b][idx[b]-1] if idx[b]>0 else -9) for b in active}
            k=max(1,int(len(active)*kill_frac)); worst=sorted(active,key=lambda b:rec[b])[:k]
            active=[b for b in active if b not in worst]
            if not active: active=[rng.choice(avail)]
        if rng.random()<clone_frac:
            rec={b:(seqs[b][idx[b]-1] if idx[b]>0 else -9) for b in active}
            b=max(active,key=lambda x:rec[x])
        else:
            b=rng.choice(avail)
        r=seqs[b][idx[b]]; idx[b]+=1; used+=1; best=max(best,r)
        if rng.random()<mut_strength and idx[b]<len(seqs[b]):
            r2=seqs[b][idx[b]]; idx[b]+=1; used+=1; best=max(best,r2)
    return best
KS=[0.2,0.4,0.6]; CL=[0.1,0.3,0.5,0.7]; MU=[0.0,0.2,0.4]
params=[(k,c,m) for k in KS for c in CL for m in MU]
logits=np.zeros(len(params)); G=8
for it in range(30):
    p=np.exp(logits-logits.max()); p/=p.sum()
    grp=np.random.choice(len(params),size=G,p=p)
    R=np.array([float(np.mean([simulate(*params[g],seed=s) for s in (1,2,3,4)])) for g in grp])
    adv=(R-R.mean())/(R.std()+1e-9)
    g=np.zeros_like(logits)
    for gi,a in zip(grp,adv): g[gi]+=a
    logits=logits+0.3*g/G
bk,bc,bm=params[int(np.argmax(logits))]
print("\nLEARNED (enriched): kill=%.2f clone=%.2f mut=%.2f"%(bk,bc,bm))
for nm,par in (("hand-set",(0.5,0.6,0.0)),("round1-learned",(0.40,0.30,0.20)),("enriched-learned",(bk,bc,bm))):
    v=[simulate(*par,seed=s) for s in range(8)]
    print("  %-16s V=%.5f ± %.5f"%(nm,np.mean(v),np.std(v)))
json.dump({'kill_frac':bk,'clone_frac':bc,'mut_strength':bm,'cv_spearman':float(rho)},open(K+'/ctl_policy2.json','w'),indent=1)