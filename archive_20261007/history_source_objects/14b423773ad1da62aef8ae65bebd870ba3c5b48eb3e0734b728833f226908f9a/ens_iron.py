"""Ensemble of diverse parity-level structures: LOO-fold eval vs incumbent."""
import sys, os, json, glob, time
import numpy as np
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/kit')
import importlib.util
spec=importlib.util.spec_from_file_location('dn','/root/autodl-tmp/kit/dream_nas.py'); dn=importlib.util.module_from_spec(spec); spec.loader.exec_module(dn)
D=Path('/root/autodl-tmp/kit/data')
X,Y,XE=dn.load_data(str(D))
z=np.load(str(D/"yardstick.npz")); folds={k:z[k] for k in z.files}
# collect top diverse configs from search logs
rows=[]
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    name=q.split('/')[-2]
    sc='iron' if 'iron' in name else ('time' if 'time' in name else 'both')
    if sc!='iron': continue
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        rows.append((e.get('best_reward',-9),json.dumps(e['best']['cfg'],sort_keys=True),e['best']['cfg']))
rows.sort(reverse=True); cfgs=[]; seen=set()
for r,c,cfg in rows:
    if c in seen: continue
    seen.add(c); cfgs.append(cfg)
    if len(cfgs)>=int(os.environ.get("NC","8")): break
print("using %d configs"%len(cfgs),flush=True)
sh=int(sys.argv[1]); ns=int(sys.argv[2])
for fi in range(3):
    va=folds["dev%d_idx"%fi]; yv=folds["dev%d_y"%fi][:,0]; base=folds["dev%d_base"%fi][:,0]
    m=np.ones(len(X),bool); m[va]=False
    preds=[]
    for ci,cfg in enumerate(cfgs[sh::ns]):
        for sd in (11,22):
            t0=time.time()
            p,_=dn.train_one(cfg,X[m],Y[m],X[va],'iron','cuda',sd,epochs=90,patience=9999,val=None,
                             base_tr=None,base_q=None)
            preds.append(p[:,0]); 
    P=np.stack(preds); np.savez_compressed('/root/autodl-tmp/kit/ens_fold%d_sh%d.npz'%(fi,sh),P=P,base=base,y=yv)
    for nm,q in (("mean",P.mean(0)),("median",np.median(P,0))):
        wm=dn.wmape(q,yv); wmi=dn.wmape(base,yv)
        c=q-(q.mean()-base.mean()); bg=max(dn.wmape(base,yv)-dn.wmape((1-w)*base+w*c,yv) for w in (0.0,0.2,0.5,0.8,1.0))
        print("fold%d %s: ens WMAPE %.5f (inc %.5f) blend_gain %+.5f [%d preds]"%(fi,nm,wm,wmi,bg,len(preds)),flush=True)
print("shard %d done"%sh,flush=True)