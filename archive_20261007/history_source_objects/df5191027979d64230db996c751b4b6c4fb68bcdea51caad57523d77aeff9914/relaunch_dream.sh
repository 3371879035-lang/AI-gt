#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2
n=0
for i in $(seq 0 11); do
  f="dream_worker_$i.seedcfg"; [ -f "$f" ] || continue
  n=$((n+1)); m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  out="d2_${sc}_${i}"
  cp "$f" "${out}.seedcfg"
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 5 \
     --search_folds dev0 --out $out --seed $((99000+i)) --epochs 90 > $out.log 2>&1 < /dev/null &
done
sleep 40
echo "relaunched $n dreamed-structure workers; total=$(pgrep -fc dream_nas.py)"
grep -h "seeded with" d2_*.log 2>/dev/null | wc -l