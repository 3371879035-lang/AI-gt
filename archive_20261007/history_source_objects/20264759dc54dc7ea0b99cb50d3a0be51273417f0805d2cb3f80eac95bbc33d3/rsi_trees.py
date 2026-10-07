"""Dream-RSI (faithful): policy reads the replay world (history of executed structure TREES + scores)
and generates the next round of EXECUTABLE structure programs; new trees join the world pool."""
import os,sys,json,time,csv,random
import numpy as np
from pathlib import Path
import lightgbm as lgb
D=Path('/root/autodl-tmp/kit/data')
def feats(p,sp=None):
    with p.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows],dtype=np.float64)
    if sp is not None:
        with sp.open(encoding='utf-8-sig',newline='') as fh:
            rr=csv.DictReader(fh); A=np.hstack([A,np.array([[float(x['spout_no'])] for x in rr])])
    return A,hdr[1:]+(['spout_no'] if sp else [])
X,NAMES=feats(D/'train_features.csv',D/'train_samples.csv')
with (D/'train_samples.csv').open(encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
z=np.load(str(D/'yardstick.npz')); folds={k:z[k] for k in z.files}
P=np.zeros((len(X),2))
for f in range(3): P[folds['dev%d_idx'%f]]=folds['dev%d_base'%f]
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
# ---------------- executable structure tree ----------------
LEARN=['lgbm','lgbm_deep','huber','ridge','knn','cat']
def leaf_fit(kind,Xtr,ytr,Xva,seed=0):
    if kind=='lgbm':
        m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=400,learning_rate=0.05,num_leaves=31,min_child_samples=20,n_jobs=4,random_state=seed,verbose=-1); m.fit(Xtr,ytr); return m.predict(Xva)
    if kind=='lgbm_deep':
        m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=800,learning_rate=0.025,num_leaves=63,min_child_samples=10,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,n_jobs=4,random_state=seed,verbose=-1); m.fit(Xtr,ytr); return m.predict(Xva)
    if kind=='huber':
        m=lgb.LGBMRegressor(objective='huber',alpha=5.0,n_estimators=500,learning_rate=0.04,num_leaves=31,n_jobs=4,random_state=seed,verbose=-1); m.fit(Xtr,ytr); return m.predict(Xva)
    if kind=='ridge':
        from sklearn.linear_model import Ridge; m=Ridge(alpha=10.).fit(Xtr,ytr); return m.predict(Xva)
    if kind=='knn':
        from sklearn.neighbors import KNeighborsRegressor; m=KNeighborsRegressor(n_neighbors=25,weights='distance').fit(Xtr,ytr); return m.predict(Xva)
    if kind=='cat':
        from catboost import CatBoostRegressor
        m=CatBoostRegressor(iterations=500,depth=4,learning_rate=0.05,l2_leaf_reg=6,loss_function='MAE',verbose=0,thread_count=4,random_seed=seed,allow_writing_files=False); m.fit(Xtr,ytr); return m.predict(Xva)
def run_tree(node,Xtr,ytr,Xva,seed=0):
    t=node['t']
    if t=='leaf': return leaf_fit(node['k'],Xtr,ytr,Xva,seed)
    if t=='ens':
        return np.mean([run_tree(c,Xtr,ytr,Xva,seed+i) for i,c in enumerate(node['cs'])],0)
    if t=='stack':
        outs=[run_tree(c,Xtr,ytr,Xva,seed+i) for i,c in enumerate(node['cs'])]
        k=len(outs)
        # internal OOF for stacker
        idx=np.arange(len(Xtr)); rng=np.random.default_rng(seed); rng.shuffle(idx)
        parts=np.array_split(idx,4); oof=np.zeros((len(Xtr),k))
        for j in range(k):
            for p in parts:
                m_=np.setdiff1d(idx,p)
                oof[p,j]=run_tree(node['cs'][j],Xtr[m_],ytr[m_],Xtr[p],seed+j)
        from sklearn.linear_model import Ridge
        m=Ridge(alpha=1.0).fit(oof,ytr); return m.predict(np.c_[*outs])
    if t=='resid':   # child on residual of first child
        base=run_tree(node['cs'][0],Xtr,ytr,Xva,seed)
        # fit residual using internal split
        idx=np.arange(len(Xtr)); rng=np.random.default_rng(seed+5); rng.shuffle(idx)
        h=len(idx)//2; A,B=idx[:h],idx[h:]
        rB=ytr[B]-run_tree(node['cs'][0],Xtr[A],ytr[A],Xtr[B],seed)
        corr=run_tree(node['cs'][1],Xtr[B],rB,Xva,seed+1)
        return base+corr
    if t=='bag':
        return np.mean([run_tree(node['cs'][0],Xtr,ytr,Xva,seed+i*7) for i in range(node.get('n',3))],0)
    if t=='calib':   # affine calibration of child using internal split
        idx=np.arange(len(Xtr)); rng=np.random.default_rng(seed+9); rng.shuffle(idx)
        h=len(idx)//2; A,B=idx[:h],idx[h:]
        pB=run_tree(node['cs'][0],Xtr[A],ytr[A],Xtr[B],seed)
        a=np.polyfit(pB,ytr[B],1)
        pv=run_tree(node['cs'][0],Xtr,ytr,Xva,seed)
        return a[0]*pv+a[1]
    raise ValueError(t)
def rand_tree(rng,depth=0):
    if depth>=2 or rng.random()<0.45: return {'t':'leaf','k':rng.choice(LEARN)}
    t=rng.choice(['ens','stack','resid','bag','calib'])
    n=2 if t in ('ens','stack','resid') else 1
    return {'t':t,'cs':[rand_tree(rng,depth+1) for _ in range(n)],'n':rng.choice([2,3,4]) if t=='bag' else None}
def mutate_tree(tr,rng,depth=0):
    if rng.random()<0.25: return rand_tree(rng,depth)
    if tr['t']=='leaf': return {'t':'leaf','k':rng.choice(LEARN)}
    out=dict(tr); out['cs']=[mutate_tree(c,rng,depth+1) for c in tr['cs']]
    if rng.random()<0.15:
        t=rng.choice(['ens','stack','resid','bag','calib']); n=2 if t in ('ens','stack','resid') else 1
        out={'t':t,'cs':[rand_tree(rng,depth+1) for _ in range(n)],'n':None}
    return out
def eval_tree(tr,tname,ti):
    out=[]
    for f in range(3):
        va=folds['dev%d_idx'%f]; base=folds['dev%d_base'%f][:,ti]; yv=folds['dev%d_y'%f][:,ti]
        tr_i=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=f])
        try: pr=run_tree(tr,X[tr_i],Y[tr_i,ti],X[va],seed=f)
        except Exception as e: return -9.0,str(e)[:50]
        c=pr-(pr.mean()-base.mean())
        out.append(max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8)))
    return float(np.min(out)),None
if __name__=='__main__':
    seed=int(sys.argv[1]); rng=random.Random(seed)
    WORLD=[]   # replay world: {tree, score, tname}
    POP=int(os.environ.get('POP','6')); GENS=int(os.environ.get('GENS','20'))
    t0=time.time()
    for gen in range(GENS):
        cands=[]
        for _ in range(POP):
            if WORLD and rng.random()<0.7:
                top=sorted(WORLD,key=lambda w:-w['score'])[:max(2,len(WORLD)//3)]
                base=rng.choice(top)
                tr=mutate_tree(base['tree'],rng)
                tn=base['tname'] if rng.random()<0.8 else rng.choice(['iron','time'])
            else:
                tr=rand_tree(rng); tn=rng.choice(['iron','time'])
            cands.append((tr,tn))
        for tr,tn in cands:
            sc,err=eval_tree(tr,tn,0 if tn=='iron' else 1)
            WORLD.append({'tree':tr,'score':sc,'tname':tn,'gen':gen,'err':err})
        WORLD.sort(key=lambda w:-w['score']); WORLD=WORLD[:40]
        best=WORLD[0]
        print("gen %d world=%d best %.5f (%s) %s [%.0fs]"%(gen,len(WORLD),best['score'],best['tname'],json.dumps(best['tree'])[:140],time.time()-t0),flush=True)
        json.dump({'best':WORLD[:5]},open('/root/autodl-tmp/kit/rsi_tree_%d.json'%seed,'w'),indent=1)
    print("DONE",seed,flush=True)