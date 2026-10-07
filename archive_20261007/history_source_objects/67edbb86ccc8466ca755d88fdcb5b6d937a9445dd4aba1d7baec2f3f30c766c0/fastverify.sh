#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
# pick top-3 NEW candidates (from enriched jsonl), verify each with 2 seeds x 3 folds
$PY - <<'PYEOF'
import json,glob
best=[]
for q in glob.glob('*/candidates.jsonl'):
    w=q.split('/')[0]
    for line in open(q):
        try: d=json.loads(line)
        except Exception: continue
        best.append((d.get('reward',-9),w,d.get('gen'),json.dumps(d['cfg'],sort_keys=True)))
best.sort(reverse=True)
seen=set(); out=[]
for r,w,g,c in best:
    if c in seen: continue
    seen.add(c); out.append((r,w,c))
    if len(out)>=3: break
for i,(r,w,c) in enumerate(out):
    open('fast_cfg%d.json'%i,'w').write(c)
    print("cfg%d from %s reward %+.5f"%(i,w,r))
PYEOF
cat > fast_verify.py <<'PYEOF'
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
PYEOF
for i in 0 1 2; do
  S=iron; grep -q '"target": "resid"' fast_cfg$i.json && S=iron
  OMP_NUM_THREADS=2 setsid nohup $PY -u fast_verify.py fast_cfg$i.json $S fast_ver$i.json > fast_ver$i.log 2>&1 < /dev/null &
done
sleep 200; for i in 0 1 2; do echo "--- $i"; tail -2 fast_ver$i.log 2>/dev/null; done