#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
$PY - <<'PYEOF'
import json,sys,os
sys.path.insert(0,'/root/autodl-tmp/kit')
import numpy as np, importlib.util
spec=importlib.util.spec_from_file_location('dn','/root/autodl-tmp/kit/dream_nas.py'); dn=importlib.util.module_from_spec(spec); spec.loader.exec_module(dn)
X,Y,XE=dn.load_data('/root/autodl-tmp/kit/data')
z=np.load('/root/autodl-tmp/kit/data/yardstick.npz'); folds={k:z[k] for k in z.files}
C=json.load(open('/root/autodl-tmp/kit/cfg_top1.json'))
va=folds["dev0_idx"]; yv=folds["dev0_y"][:,0]; base=folds["dev0_base"][:,0]
m=np.ones(len(X),bool); m[va]=False
print("cfg:",json.dumps(C))
for sd in (1,2,3,4):
    p,_=dn.train_one(C,X[m],Y[m],X[va],'both','cuda',sd,epochs=60,patience=9999,val=None)
    pv=p[:,0]; wm=dn.wmape(pv,yv)
    # corr of deviation with incumbent residual
    dev=pv-(pv.mean()-base.mean()); res=yv-base
    corr=float((dev-dev.mean()).dot(res-res.mean())/(dev.std()*res.std()*len(dev)+1e-12))
    bg=max(dn.wmape(base,yv)-dn.wmape((1-w)*base+w*dev,yv) for w in (0.1,0.2,0.3,0.4,0.5))
    print("seed %d: WMAPE %.5f (inc %.5f)  corr %+.3f  best_gain %+.5f"%(sd,wm,dn.wmape(base,yv),corr,bg))
PYEOF