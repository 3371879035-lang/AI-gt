#!/bin/bash
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
pkill -f dream_nas.py; sleep 4
cp dream_nas_v4.py dream_nas.py
rm -rf g_* c_*
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2
for i in $(seq 1 16); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 13 \
     --search_folds dev0 --out g_${sc}_${i} --seed $((11000+i)) --epochs 60 > g_${sc}_${i}.log 2>&1 < /dev/null &
done
for i in $(seq 1 40); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 12 --device cpu --hrs 13 \
     --search_folds dev0 --out c_${sc}_${i} --seed $((11500+i)) --epochs 60 > c_${sc}_${i}.log 2>&1 < /dev/null &
done
sleep 45
echo "gpu=$(pgrep -fc 'device cuda') cpu=$(pgrep -fc 'device cpu')"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
uptime