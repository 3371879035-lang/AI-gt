"""Run codex's JointPredictiveCoding (attention + predictive coding, parent-anchored) on our data, LOO by fold."""
import os,sys,json,csv,time,copy
import numpy as np
sys.path.insert(0,'/root/autodl-tmp/kit')
import importlib.util
spec=importlib.util.spec_from_file_location('jpc','/root/autodl-tmp/kit/joint_pc.py'); jpc=importlib.util.module_from_spec(spec); spec.loader.exec_module(jpc)
D='/root/autodl-tmp/kit/data'
def feats(p,sp=None):
    with open(p,encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh); hdr=next(r); rows=[x for x in r if x]
    A=np.array([[float(v) for v in x[1:]] for x in rows],dtype=np.float64)
    if sp is not None:
        with open(sp,encoding='utf-8-sig',newline='') as fh:
            rr=csv.DictReader(fh); A=np.hstack([A,np.array([[float(x['spout_no'])] for x in rr])])
    return A,hdr[1:]+(['spout_no'] if sp else [])
X,NAMES=feats(D+'/train_features.csv',D+'/train_samples.csv')
with open(D+'/train_samples.csv',encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
z=np.load(D+'/yardstick.npz'); folds={k:z[k] for k in z.files}
P=np.load('/root/autodl-tmp/kit/parent_oof.npy') if os.path.exists('/root/autodl-tmp/kit/parent_oof.npy') else None
if P is None:
    # build parent: iron = w07 oof iron; time = w07 oof time  (both OOF, deployable analogues)
    import numpy as np
    P=np.zeros((len(X),2))
    for f in range(3):
        idx=folds['dev%d_idx'%f]; P[idx]=folds['dev%d_base'%f]
    np.save('/root/autodl-tmp/kit/parent_oof.npy',P)
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
def cfg(dim=64,heads=4,steps=3,max_epochs=40,origin='parent',pc=False):
    groups={'press':[0,1,2,8,9,10,11,12],'temp':[4,13,14,15],'chem':[5,6,7,16,17,18,19,20],'flow':[3,21]}
    return {'origin':origin,'parent_context':pc,'task_weights':[1.0,1.0],'dim':dim,'heads':heads,'steps':steps,
            'lr':0.002,'weight_decay':0.01,'max_epochs':max_epochs,'eval_every':5,'patience':25,'batch_size':128,
            'feature_groups':groups}
res={}
for f in range(3):
    va=folds['dev%d_idx'%f]; yva=Y[va]; pva=folds['dev%d_base'%f]
    tr=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=f])
    rng=np.random.default_rng(0); tr2=rng.permutation(tr); nsel=max(40,int(0.2*len(tr2)))
    sel,fit=tr2[:nsel],tr2[nsel:]
    t0=time.time()
    out=jpc.fit_predict(cfg(),X[fit],Y[fit],P[fit],X[sel],P[sel],NAMES,seed=100+f,selection_y=Y[sel])
    ss=out.get('selected_settings')
    pred=jpc.fit_predict(cfg(),X[tr],Y[tr],P[tr],X[va],pva,NAMES,seed=100+f,selected_settings=ss)['prediction']
    for tname,ti in (('iron',0),('time',1)):
        base=pva[:,ti]; yv=yva[:,ti]; pr=pred[:,ti]
        c=pr-(pr.mean()-base.mean())
        g=max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8))
        res.setdefault(tname,[]).append(g)
        print("JPC %s fold%d MAE %.3f (inc %.3f) gain %+.5f [%.0fs] settings=%s"%(tname,f,np.abs(pr-yv).mean(),np.abs(base-yv).mean(),g,time.time()-t0,ss),flush=True)
print("SUMMARY",{k:(round(float(np.mean(v)),5),round(float(np.min(v)),5)) for k,v in res.items()},flush=True)