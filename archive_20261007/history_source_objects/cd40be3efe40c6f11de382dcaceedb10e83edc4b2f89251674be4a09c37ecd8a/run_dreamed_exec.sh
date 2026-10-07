#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
# stop the oldest workers to make room, then run the DREAMED structures for real
P=$(pgrep -f "dream_nas.py" | tail -n +25); [ -n "$P" ] && kill $P 2>/dev/null; sleep 3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2
for i in $(seq 0 11); do
  [ -f dream_worker_$i.seedcfg ] || continue
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  out="dr_${sc}_${i}"
  cp dream_worker_$i.seedcfg ${out}.seedcfg
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 4 \
     --search_folds dev0 --out $out --seed $((90000+i)) --epochs 90 > $out.log 2>&1 < /dev/null &
done
sleep 45
echo "dream-exec workers launched; total dream=$(pgrep -fc dream_nas.py)"
grep -h "seeded with controller config" dr_*.log 2>/dev/null | head -3