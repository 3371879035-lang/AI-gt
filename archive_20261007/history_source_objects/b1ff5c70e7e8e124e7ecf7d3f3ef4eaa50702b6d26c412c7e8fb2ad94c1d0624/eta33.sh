#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
$PY - <<'PYEOF'
s=open('ftt8.py').read()
a="def fit_ftt(Xtr,Ytr,seed=0,epochs=300,d=64,layers=3,device='cuda'):"
b="def fit_ftt(Xtr,Ytr,seed=0,epochs=450,d=96,layers=4,device='cuda'):"
assert a in s
s=s.replace(a,b).replace("fttsv8_%s_f%d.npy","fttsL_%s_f%d.npy")
open('fttL.py','w').write(s)
t=open('ftt8_full.py').read()
assert "FTT(X.shape[1]).to('cuda')" in t and "def fit(seed,epochs=300):" in t
t=t.replace("FTT(X.shape[1]).to('cuda')","FTT(X.shape[1],d=96,layers=4).to('cuda')").replace("def fit(seed,epochs=300):","def fit(seed,epochs=450):")
open('fttL_full.py','w').write(t)
print("fttL.py / fttL_full.py ok")
PYEOF
$PY -c "import ast;[ast.parse(open(f).read()) for f in ('fttL.py','fttL_full.py')];print('syntax OK')"
grep -n "epochs=450\|d=96" fttL.py fttL_full.py | head
for f in 0 1 2; do OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 setsid nohup $PY -u fttL.py fttsv $f > nf_fttL_$f.log 2>&1 < /dev/null & done
i=0; for s in "11,22" "33,44" "55,66" "77,88"; do OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 SEEDS=$s OUTNPY=fttL_shard$i.npy setsid nohup $PY -u fttL_full.py > nf_fttLfull_$i.log 2>&1 < /dev/null & i=$((i+1)); done
sleep 5
echo "fttL OOF: $(pgrep -fc 'fttL.py fttsv')  shards: $(pgrep -fc fttL_full.py)"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; date +%H:%M:%S