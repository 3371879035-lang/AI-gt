import json,sys,os
sys.path.insert(0,'/root/autodl-tmp/kit')
import numpy as np, importlib.util, csv
spec=importlib.util.spec_from_file_location('dn','/root/autodl-tmp/kit/dream_nas.py'); dn=importlib.util.module_from_spec(spec); spec.loader.exec_module(dn)
X,Y,XE=dn.load_data('/root/autodl-tmp/kit/data')
D='/root/autodl-tmp/kit/data'
z=np.load(D+'/yardstick.npz'); folds={k:z[k] for k in z.files}
cfg=json.load(open(sys.argv[1])); scope=sys.argv[2]; seeds=(7000,7100)
res={}
for f in range(3):
    va=folds['dev%d_idx'%f]; yv=folds['dev%d_y'%f]; base=folds['dev%d_base'%f]
    m=np.ones(len(X),bool); m[va]=False
    ps=[]
    for sd in seeds:
        pr,_=dn.train_one(cfg,X[m],Y[m],X[va],scope,'cpu',sd,epochs=60,patience=9999,val=None)
        ps.append(pr)
    P=np.mean(ps,0)
    col=1 if scope=='time' else 0
    b=base[:,col]; y=Y[va,col]; p=P[:,col]
    c=p-(p.mean()-b.mean())
    g=max(dn.wmape(b,y)-dn.wmape((1-w)*b+w*c,y) for w in (0.05,0.1,0.2,0.3,0.5,0.8))
    res['dev%d'%f]=g
print("FASTVERIFY %s %s -> %s mean %+.5f min %+.5f"%(sys.argv[1],scope,
      {k:round(v,5) for k,v in res.items()},np.mean(list(res.values())),min(res.values())),flush=True)
json.dump(res,open(sys.argv[3],'w'))
