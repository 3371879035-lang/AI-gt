"""RSI-loop over MODULE COMPOSITIONS (structure space, not hyper-parameters).
Population of structure programs; each gen: evaluate, keep winners, and build new programs by
module transplant/crossover from BOTH winners and losers (that's the RSI essence)."""
import os, sys, json, time, random, csv, itertools
import numpy as np
from pathlib import Path
import lightgbm as lgb
D=Path('/root/autodl-tmp/kit/data')
def feats(p,sp=None):
    with p.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows],dtype=np.float32)
    if sp is not None:
        with sp.open(encoding='utf-8-sig',newline='') as fh:
            rr=csv.DictReader(fh); A=np.hstack([A,np.array([[float(x['spout_no'])] for x in rr],dtype=np.float32)])
    return A
X=feats(D/'train_features.csv',D/'train_samples.csv'); 
with (D/'train_samples.csv').open(encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
z=np.load(str(D/'yardstick.npz')); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
# ---------- module: representation ----------
def repr_module(kind,ztr,zva):
    out_tr=[ztr]; out_va=[zva]
    if kind in ('spline','spline_inter'):
        for j in range(min(6,ztr.shape[1])):
            qs=np.quantile(ztr[:,j],[0.25,0.5,0.75])
            out_tr.append(np.maximum(ztr[:,j:j+1]-qs,0)); out_va.append(np.maximum(zva[:,j:j+1]-qs,0))
    if kind in ('inter','spline_inter'):
        for a,b in itertools.combinations(range(min(8,ztr.shape[1])),2):
            out_tr.append((ztr[:,a]*ztr[:,b])[:,None]); out_va.append((zva[:,a]*zva[:,b])[:,None])
    return np.hstack(out_tr),np.hstack(out_va)
# ---------- module: target transform ----------
def tgt_forward(kind,y):
    if kind=='none': return y
    if kind=='log': return np.log(np.maximum(y,1e-6))
    if kind=='rank': return (np.argsort(np.argsort(y))/max(1,len(y)-1))-0.5
    if kind=='sqrt': return np.sqrt(np.maximum(y,0))
    raise ValueError(kind)
def tgt_inverse(kind,p):
    if kind=='none': return p
    if kind=='log': return np.exp(p)
    if kind=='rank': return p
    if kind=='sqrt': return np.maximum(p,0)**2
    raise ValueError(kind)
# ---------- module: learner ----------
def learner_predict(kind,Xtr,ytr,Xva,seed=1):
    if kind=='lgbm':
        m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=400,learning_rate=0.05,num_leaves=31,
                            min_child_samples=20,n_jobs=4,random_state=seed,verbose=-1)
        m.fit(Xtr,ytr); return m.predict(Xva)
    if kind=='lgbm_deep':
        m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=900,learning_rate=0.02,num_leaves=63,
                            min_child_samples=10,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,
                            n_jobs=4,random_state=seed,verbose=-1)
        m.fit(Xtr,ytr); return m.predict(Xva)
    if kind=='lgbm_huber':
        m=lgb.LGBMRegressor(objective='huber',alpha=5.0,n_estimators=600,learning_rate=0.03,num_leaves=31,
                            min_child_samples=20,n_jobs=4,random_state=seed,verbose=-1)
        m.fit(Xtr,ytr); return m.predict(Xva)
    if kind=='cat':
        from catboost import CatBoostRegressor
        m=CatBoostRegressor(iterations=600,depth=4,learning_rate=0.04,l2_leaf_reg=6,loss_function='MAE',
                            verbose=0,thread_count=4,random_seed=seed,allow_writing_files=False)
        m.fit(Xtr,ytr); return m.predict(Xva)
    if kind=='ridge':
        from sklearn.linear_model import Ridge
        m=Ridge(alpha=10.0).fit(Xtr,ytr); return m.predict(Xva)
    if kind=='knn':
        from sklearn.neighbors import KNeighborsRegressor
        m=KNeighborsRegressor(n_neighbors=25,weights='distance').fit(Xtr,ytr); return m.predict(Xva)
    raise ValueError(kind)
# ---------- module: composition ----------
def compose_predict(kinds,Xtr,ytr,Xva,seed=1):
    if len(kinds)==1: return learner_predict(kinds[0],Xtr,ytr,Xva,seed)
    if kinds[0]=='__gate':
        pass
    Ps=np.stack([learner_predict(k,Xtr,ytr,Xva,seed+i) for i,k in enumerate(kinds)])
    return np.median(Ps,0)
def evaluate(prog,rng):
    """returns min-fold blend gain over the 3 folds (deployable protocol)"""
    gains=[]
    for f in range(3):
        Xf=folds['dev%d_idx'%f]; base=folds['dev%d_base'%f]; yv=folds['dev%d_y'%f]
        idxs=[folds['dev%d_idx'%g] for g in range(3) if g!=f]
        for ti,tname in ((0,'iron'),(1,'time')):
            b=base[:,ti]; y=Y[:,ti] if False else yv[:,ti]
            if prog['tname']!=tname: continue
            Xtr=np.vstack([X[i] for i in idxs]); ytr=np.concatenate([Y[i,ti] for i in idxs])
            Xva=X[Xf]; 
            Btr=np.concatenate([folds['dev%d_base'%g][:,ti] for g in range(3) if g!=f])
            Bva=base[:,ti]
            if prog.get('resid'):   # predict residual vs incumbent (deployable: uses OOF incumbents for training)
                ytr_use=ytr-Btr; 
            else:
                ytr_use=ytr
            Xtr2,Xva2=repr_module(prog['repr'],Xtr,Xva)
            sp=prog.get('spout_scale',False)
            mu=Xtr2.mean(0); sd=Xtr2.std(0)+1e-9
            yy=tgt_forward(prog['tgt'],ytr_use)
            pr=compose_predict(prog['learner'],(Xtr2-mu)/sd,yy,(Xva2-mu)/sd,seed=rng.randrange(1000))
            pr=tgt_inverse(prog['tgt'],pr)
            if prog.get('resid'): pr=pr+Bva
            c=pr-(pr.mean()-b.mean())
            g=max(wm(b,y)-wm((1-w)*b+w*c,y) for w in (0.05,0.1,0.2,0.3,0.5,0.8))
            gains.append(g)
    return float(np.min(gains)), float(np.mean(gains))
if __name__=='__main__':
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 0
    rng=random.Random(seed); np.random.seed(seed)
    OUT='/root/autodl-tmp/kit/rsi_%d.json'%seed
    LEARN=['lgbm','lgbm_deep','lgbm_huber','cat','ridge','knn']
    def rand_prog():
        k=[rng.choice(LEARN)]
        if rng.random()<0.4: k.append(rng.choice(LEARN))
        return {'repr':rng.choice(['raw','spline','inter','spline_inter']),
                'tgt':rng.choice(['none','none','log','sqrt','rank']),
                'learner':k,'resid':rng.random()<0.5,
                'tname':rng.choice(['iron','time'])}
    before=None
    POP=int(os.environ.get('POP','10')); GENS=int(os.environ.get('GENS','12'))
    pop=[rand_prog() for _ in range(POP)]
    hist=[]
    t0=time.time()
    for gen in range(GENS):
        scored=[]
        for p in pop:
            try: mn,mean=evaluate(p,rng)
            except Exception as e: mn,mean=-9,{'err':str(e)[:60]}
            scored.append((mn,mean,p))
        scored.sort(key=lambda t:-t[0])
        best=scored[0]
        print("gen %d best_min %+.5f best_mean %s prog %s [%.0fs]"%(gen,best[0],round(best[1],5) if isinstance(best[1],float) else best[1],json.dumps(best[2]),time.time()-t0),flush=True)
        hist.append({'gen':gen,'best_min':best[0],'prog':best[2]})
        json.dump(hist,open(OUT,'w'),indent=1)
        # RSI: keep winners, then rebuild population from winners' modules + losers' modules (crossover)
        winners=[s[2] for s in scored[:max(2,POP//3)]]
        losers=[s[2] for s in scored[max(2,POP//3):]]
        newpop=list(winners)
        while len(newpop)<POP:
            mode=rng.random()
            if mode<0.45:
                base=rng.choice(winners); child=dict(base); 
                slot=rng.choice(['repr','tgt','resid','learner','tname'])
                if slot=='learner':
                    child['learner']=[rng.choice(LEARN)]+ (base['learner'][1:] if rng.random()<0.5 else [])
                elif slot=='resid': child['resid']=not base['resid']
                elif slot=='tname': child['tname']= 'time' if base['tname']=='iron' else 'iron'
                else: child[slot]=rng.choice({'repr':['raw','spline','inter','spline_inter'],
                                              'tgt':['none','log','sqrt','rank']}[slot])
                newpop.append(child)
            elif mode<0.75 and losers:
                a=rng.choice(winners); b=rng.choice(losers)      # transplant a module from a loser
                child=dict(a); slot=rng.choice(['repr','tgt','learner','resid'])
                child[slot]=b[slot]; newpop.append(child)
            else:
                newpop.append(rand_prog())
        pop=newpop
    print("DONE rsi seed",seed,flush=True)