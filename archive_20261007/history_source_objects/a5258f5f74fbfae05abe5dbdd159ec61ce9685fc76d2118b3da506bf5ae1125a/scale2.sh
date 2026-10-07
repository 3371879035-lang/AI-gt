#!/bin/bash
cd /root/autodl-tmp/kit
echo "before: dream=$(pgrep -fc dream_nas.py) trees=$(pgrep -fc rsi_trees.py) gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2
for i in $(seq 51 75); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  setsid nohup /root/miniconda3/bin/python dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 6 \
     --search_folds dev0 --out v_${sc}_${i} --seed $((40000+i)) --epochs 90 > v_${sc}_${i}.log 2>&1 < /dev/null &
done
sleep 90
echo "after: dream=$(pgrep -fc dream_nas.py) gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) load=$(uptime|sed 's/.*load/load/')"
grep -h "^gen " u_*.log uc_*.log v_*.log 2>/dev/null | wc -l