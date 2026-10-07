import os,sys,json,csv,time
import numpy as np, importlib.util
sys.path.insert(0,'/root/autodl-tmp/kit')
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
P=np.load('/root/autodl-tmp/kit/parent_oof.npy')
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
cfgin=json.loads(sys.argv[1]); tag=sys.argv[2]
groups={'press':[0,1,2,8,9,10,11,12],'temp':[4,13,14,15],'chem':[5,6,7,16,17,18,19,20],'flow':[3,21]}
C={'task_weights':[1.0,1.0],'eval_every':5,'patience':40,'batch_size':128,'feature_groups':groups}
C.update(cfgin)
res={}
for f in range(3):
    va=folds['dev%d_idx'%f]; yva=Y[va]; pva=folds['dev%d_base'%f]
    tr=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=f])
    rng=np.random.default_rng(0); tr2=rng.permutation(tr); nsel=max(60,int(0.25*len(tr2)))
    sel,fit=tr2[:nsel],tr2[nsel:]
    t0=time.time()
    try:
        out=jpc.fit_predict(C,X[fit],Y[fit],P[fit],X[sel],P[sel],NAMES,seed=100+f,selection_y=Y[sel])
        ss=out.get('selected_settings')
        pred=jpc.fit_predict(C,X[tr],Y[tr],P[tr],X[va],pva,NAMES,seed=100+f,selected_settings=ss)['prediction']
    except Exception as e:
        print("FAIL %s fold%d %s %s"%(tag,f,type(e).__name__,str(e)[:120]),flush=True); break
    line=[]
    for tname,ti in (('iron',0),('time',1)):
        base=pva[:,ti]; yv=yva[:,ti]; pr=pred[:,ti]; c=pr-(pr.mean()-base.mean())
        g=max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8))
        res.setdefault(tname,[]).append(g); line.append("%s MAE %.3f gain %+.5f"%(tname,np.abs(pr-yv).mean(),g))
    print("JPC[%s] fold%d epochs=%s | %s [%.0fs]"%(tag,f,ss.get('epochs') if ss else None," | ".join(line),time.time()-t0),flush=True)
print("SUMMARY[%s] %s"%(tag,{k:(round(float(np.mean(v)),5),round(float(np.min(v)),5)) for k,v in res.items()}),flush=True)