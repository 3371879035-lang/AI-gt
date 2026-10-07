#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
echo "=== bench: 1 generation, 8 candidates, 120 epochs, 1 fold (while 60 workers run) ==="
start=$(date +%s)
timeout 280 $PY dream_nas.py --scope iron --iters 1 --batch 8 --device cuda --epochs 120 --data data --out bench1 2>&1 | tail -3
echo "elapsed: $(( $(date +%s) - start ))s"
echo "=== bench: single training timing ==="
$PY - <<'PYEOF'
import time,sys
sys.path.insert(0,'/root/autodl-tmp/kit')
import numpy as np, torch
sys.argv=['x']
import importlib.util
spec=importlib.util.spec_from_file_location('dn','/root/autodl-tmp/kit/dream_nas.py'); dn=importlib.util.module_from_spec(spec); spec.loader.exec_module(dn)
X,Y,XE=dn.load_data('/root/autodl-tmp/kit/data')
cfg=dict(width=256,depth=3,lr=1e-3,wd=0.01,batch=128,input_noise=0.0,mixup=0.0,ema=0.0,t_off=0.0,t_scale=500.0,dropout=0.0,act='silu',target='direct')
m=np.ones(len(X),bool); m[:689]=False
t0=time.time(); p,_=dn.train_one(cfg,X[m],Y[m],X[:689],'iron','cuda',1,epochs=120,patience=9999,val=None); dt=time.time()-t0
print("single training 120 epochs: %.1fs"%dt)
PYEOF