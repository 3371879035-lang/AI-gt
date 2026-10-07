#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
echo "gpu workers=$(pgrep -fc 'device cuda')  cpu workers=$(pgrep -fc 'device cpu')"
# verify the current best new candidate strictly (2 seeds x 3 folds)
$PY - <<'PYEOF'
import json,glob
best=[]
for q in glob.glob('*/candidates.jsonl'):
    w=q.split('/')[0]
    for line in open(q):
        try: d=json.loads(line)
        except Exception: continue
        best.append((d.get('reward',-9),w,json.dumps(d['cfg'],sort_keys=True)))
best.sort(reverse=True); seen=set(); out=[]
for r,w,c in best:
    if c in seen: continue
    seen.add(c); out.append((r,w,c))
    if len(out)>=2: break
for i,(r,w,c) in enumerate(out):
    open('vbest_cfg%d.json'%i,'w').write(c); print("cfg%d %s %+.5f"%(i,w,r))
PYEOF
for i in 0 1; do
  if [ -f vbest_cfg$i.json ]; then
    cp vbest_cfg$i.json vb$i.seedcfg
  fi
done
# relaunch GPU workers if the pool shrank (plus run the dreamed structures again if needed)
n=$(pgrep -fc 'device cuda')
if [ "$n" -lt 25 ]; then
  for i in $(seq 40 60); do
    m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
    setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 4 \
       --search_folds dev0 --out zz_${sc}_${i} --seed $((95000+i)) --epochs 90 > zz_${sc}_${i}.log 2>&1 < /dev/null &
  done
  sleep 40
fi
echo "after: gpu=$(pgrep -fc 'device cuda') total=$(pgrep -fc dream_nas.py) vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
# strict verify (2 seeds x 3 folds) in background
cat > fast_verify2.py <<'PYEOF'
import json,sys,os
sys.path.insert(0,'/root/autodl-tmp/kit')
import numpy as np, importlib.util
spec=importlib.util.spec_from_file_location('dn','/root/autodl-tmp/kit/dream_nas.py'); dn=importlib.util.module_from_spec(spec); spec.loader.exec_module(dn)
X,Y,XE=dn.load_data('/root/autodl-tmp/kit/data')
z=np.load('/root/autodl-tmp/kit/data/yardstick.npz'); folds={k:z[k] for k in z.files}
cfg=json.load(open(sys.argv[1])); sc=sys.argv[2]
res={}
for f in range(3):
    va=folds['dev%d_idx'%f]; yv=folds['dev%d_y'%f]; base=folds['dev%d_base'%f]
    m=np.ones(len(X),bool); m[va]=False
    ps=[dn.train_one(cfg,X[m],Y[m],X[va],sc,'cpu',sd,epochs=70,patience=9999,val=None) for sd in (7000,7100)]
    P=np.mean([p for p,_ in ps],0); col=1 if sc=='time' else 0
    b=base[:,col]; y=Y[va,col]; p=P[:,col]; c=p-(p.mean()-b.mean())
    res['dev%d'%f]=max(dn.wmape(b,y)-dn.wmape((1-w)*b+w*c,y) for w in (0.05,0.1,0.2,0.3,0.5,0.8))
print("STRICT %s %s -> %s mean %+.5f min %+.5f"%(sys.argv[1],sc,{k:round(v,5) for k,v in res.items()},
      np.mean(list(res.values())),min(res.values())),flush=True)
PYEOF
for i in 0 1; do [ -f vbest_cfg$i.json ] && setsid nohup /root/miniconda3/bin/python -u fast_verify2.py vbest_cfg$i.json iron > sv$i.log 2>&1 < /dev/null & done
sleep 30; echo "verify started"