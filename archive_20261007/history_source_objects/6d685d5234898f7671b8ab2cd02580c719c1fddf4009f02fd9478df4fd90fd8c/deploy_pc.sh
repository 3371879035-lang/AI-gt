#!/bin/bash
cd /root/autodl-tmp/kit
cp dream_nas_v8.py dream_nas.py
P=$(pgrep -f "dream_nas.py" | head -n -4); [ -n "$P" ] && kill $P 2>/dev/null; sleep 3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2
# seed 12 workers directly from the uncertainty-aware "worth" proposals (PC-informed selection)
/root/miniconda3/bin/python - <<'PYEOF'
import json
try:
    d=json.load(open('policy_proposals2.json'))
    for i,o in enumerate(d['proposals'][:12]):
        open('pc_worker_%d.seedcfg'%i,'w').write(json.dumps(o['cfg']))
    print("seeded",min(12,len(d['proposals'])),"worth-proposals")
except Exception as e: print("no proposals:",e)
PYEOF
for i in $(seq 1 12); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  setsid nohup /root/miniconda3/bin/python dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 4 \
     --search_folds dev0 --out pc_${sc}_${i} --seed $((80000+i)) --epochs 90 > pc_${sc}_${i}.log 2>&1 < /dev/null &
  cp pc_worker_$((i-1)).seedcfg pc_${sc}_${i}.seedcfg 2>/dev/null
done
for i in $(seq 13 30); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  setsid nohup /root/miniconda3/bin/python dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 4 \
     --search_folds dev0 --out pc_${sc}_${i} --seed $((81000+i)) --epochs 90 > pc_${sc}_${i}.log 2>&1 < /dev/null &
done
sleep 60
echo "dream=$(pgrep -fc dream_nas.py) ctl=$(pgrep -fc live_ctl3.sh) watch=$(pgrep -fc watch4.sh)" 
grep -h "seeded with controller config" pc_*.log 2>/dev/null | wc -l
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader