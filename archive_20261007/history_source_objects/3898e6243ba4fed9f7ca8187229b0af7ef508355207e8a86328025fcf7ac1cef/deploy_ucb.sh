#!/bin/bash
cd /root/autodl-tmp/kit
cp dream_nas_ucb.py dream_nas.py        # UCB exploration controller deployed to real search
P=$(pgrep -f dream_nas.py); [ -n "$P" ] && kill $P; sleep 3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2
for i in $(seq 1 30); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  setsid nohup /root/miniconda3/bin/python dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 8 \
     --search_folds dev0 --out u_${sc}_${i} --seed $((30000+i)) --epochs 90 > u_${sc}_${i}.log 2>&1 < /dev/null &
done
for i in $(seq 31 50); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  setsid nohup /root/miniconda3/bin/python dream_nas.py --scope $sc --iters 100000 --batch 12 --device cpu --hrs 8 \
     --search_folds dev0 --out uc_${sc}_${i} --seed $((31000+i)) --epochs 90 > uc_${sc}_${i}.log 2>&1 < /dev/null &
done
sleep 60
echo "UCB workers: $(pgrep -fc dream_nas.py)  trees: $(pgrep -fc rsi_trees.py)  watcher: $(pgrep -fc watch4.sh)"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader