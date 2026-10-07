#!/bin/bash
cd /root/autodl-tmp/kit
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2
# 20 more dream-search GPU workers (v6 genes)
for i in $(seq 31 50); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  setsid nohup /root/miniconda3/bin/python dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 6 \
     --search_folds dev0 --out g2_${sc}_${i} --seed $((20000+i)) --epochs 90 > g2_${sc}_${i}.log 2>&1 < /dev/null &
done
# 20 more tree-RSI workers
for s in $(seq 11 30); do POP=6 GENS=200 setsid nohup /root/miniconda3/bin/python -u rsi_trees.py $s > rsit_$s.log 2>&1 < /dev/null & done
sleep 40
echo "dream=$(pgrep -fc dream_nas.py) trees=$(pgrep -fc rsi_trees.py) gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) load=$(uptime|sed 's/.*load/load/')"