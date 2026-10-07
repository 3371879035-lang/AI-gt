#!/bin/bash
cd /root/autodl-tmp/kit
cp dream_nas_full.py dream_nas.py     # enriched replay logging now live
P=$(pgrep -f "dream_nas.py" | head -n -6); [ -n "$P" ] && kill $P 2>/dev/null
sleep 3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2
for i in $(seq 1 30); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  setsid nohup /root/miniconda3/bin/python dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 6 \
     --search_folds dev0 --out y_${sc}_${i} --seed $((70000+i)) --epochs 90 > y_${sc}_${i}.log 2>&1 < /dev/null &
done
sleep 45
echo "dream=$(pgrep -fc dream_nas.py) ctl=$(pgrep -fc live_ctl2.sh) watch=$(pgrep -fc watch4.sh)"
echo "gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"