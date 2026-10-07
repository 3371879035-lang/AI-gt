"""Evolutionary feature synthesis: the model composes NEW features from primitives,
fitness = 3-fold blend gain over the incumbent column. Feature space evolves by itself."""
import os, sys, json, time, random, csv
import numpy as np
from pathlib import Path
import lightgbm as lgb
D=Path('/root/autodl-tmp/kit/data')
def feats(p):
    with p.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    return np.array([[float(v) for v in x[1:]] for x in rows]),hdr[1:]
X,NAMES=feats(D/'train_features.csv'); XE,_=feats(D/'test_features.csv')
z=np.load(str(D/'yardstick.npz')); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
TARGET=sys.argv[1] if len(sys.argv)>1 else 'iron'
TI=0 if TARGET=='iron' else 1
SAFE=1e-6
def ev(expr,cols):
    """evaluate expression tree -> np array (len(cols))"""
    op=expr[0]
    if op=='f': return cols[expr[1]]
    a=ev(expr[1],cols); b=ev(expr[2],cols) if len(expr)>2 else None
    if op=='add': return a+b
    if op=='sub': return a-b
    if op=='mul': return a*b
    if op=='div': return a/np.where(np.abs(b)<SAFE,SAFE*np.sign(b)+SAFE,b)
    if op=='log': return np.log1p(np.abs(a))*np.sign(a)
    if op=='sqrt': return np.sqrt(np.abs(a))*np.sign(a)
    if op=='sq': return a*a
    if op=='inv': return 1.0/np.where(np.abs(a)<SAFE,SAFE*np.sign(a)+SAFE,a)
    raise ValueError(op)
def rand_expr(depth,rng):
    if depth<=0 or rng.random()<0.25: return ('f',rng.randrange(len(NAMES)))
    op=rng.choice(['add','sub','mul','div','log','sqrt','sq','inv'])
    if op in ('log','sqrt','sq','inv'): return (op,rand_expr(depth-1,rng))
    return (op,rand_expr(depth-1,rng),rand_expr(depth-1,rng))
def mutate(e,rng):
    if rng.random()<0.3: return rand_expr(2,rng)
    op=e[0]
    if op=='f': return ('f',rng.randrange(len(NAMES)))
    ch=[mutate(c,rng) for c in e[1:]]
    if rng.random()<0.2: op=rng.choice(['add','sub','mul','div','log','sqrt','sq','inv'])
    if op in ('log','sqrt','sq','inv'): ch=ch[:1]
    return (op,*ch)
BASE_CACHE={}
def base_pred(f):
    if f in BASE_CACHE: return BASE_CACHE[f]
    Xf,base,yv=[folds["dev%d_%s"%(f,k)] for k in ('idx','base','y')]
    Xa=X[Xf]; out=[]
    for g in range(3):
        if g==f: continue
        idx=folds["dev%d_idx"%g]
        m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=500,learning_rate=0.05,num_leaves=31,
                            min_child_samples=20,n_jobs=4,random_state=1,verbose=-1)
        m.fit(X[idx],np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(open(D/'train_samples.csv',encoding='utf-8-sig'))])[idx,TI])
        out.append(m.predict(Xa))
    BASE_CACHE[f]=np.mean(out,0); return BASE_CACHE[f]
Y=None
def fitness(expr):
    try:
        vals=ev(expr,X.T); 
        if not np.isfinite(vals).all(): return -9
        vals=np.clip(vals,np.percentile(vals,0.1),np.percentile(vals,99.9))
        vals=(vals-vals.mean())/(vals.std()+1e-9)
    except Exception: return -9
    tot=[]
    for f in range(3):
        Xf=folds["dev%d_idx"%f]; base=folds["dev%d_base"%f][:,TI]; yv=folds["dev%d_y"%f][:,TI]
        Xa=np.hstack([X[Xf],vals[Xf][:,None]])
        preds=[]
        for g in range(3):
            if g==f: continue
            idx=folds["dev%d_idx"%g]
            m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=500,learning_rate=0.05,num_leaves=31,
                                min_child_samples=20,n_jobs=4,random_state=1,verbose=-1)
            m.fit(np.hstack([X[idx],vals[idx][:,None]]),Y[idx,TI]); preds.append(m.predict(Xa))
        pr=np.mean(preds,0); c=pr-(pr.mean()-base.mean())
        tot.append(max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8)))
    return float(np.min(tot))
if __name__=='__main__':
    with open(D/'train_samples.csv',encoding='utf-8-sig',newline='') as fh:
        Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)],dtype=np.float32)
    rng=random.Random(int(sys.argv[2]) if len(sys.argv)>2 else 0)
    pop=[rand_expr(rng.randint(1,3),rng) for _ in range(int(os.environ.get('POP','16')))]
    gens=int(os.environ.get('GENS','8'))
    out=[]
    t0=time.time()
    for gen in range(gens):
        scored=sorted([(fitness(e),json.dumps(e)) for e in pop],reverse=True)
        best,mn=scored[0][0],[s[0] for s in scored]
        print("gen %d best %+.5f mean %+.5f [%.0fs] best_expr %s"%(gen,best,np.mean(mn),time.time()-t0,scored[0][1][:160]),flush=True)
        out.append({"gen":gen,"best":best,"expr":scored[0][1]})
        elite=[json.loads(s[1]) for s in scored[:max(2,len(pop)//4)]]
        pop=[tuple(e) if isinstance(e,list) else e for e in elite]
        while len(pop)<int(os.environ.get('POP','16')):
            p=rng.choice(elite); pop.append(mutate(tuple(p),rng))
    json.dump(out,open('/root/autodl-tmp/kit/gpfs_%s.json'%TARGET,'w'),indent=1)
    print("DONE",TARGET)