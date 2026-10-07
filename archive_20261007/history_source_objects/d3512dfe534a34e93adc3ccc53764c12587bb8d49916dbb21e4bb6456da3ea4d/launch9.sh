#!/bin/bash
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
pkill -f dream_nas.py; sleep 4
cp dream_nas_v3.py dream_nas.py
rm -f g_*.log c_*.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for i in $(seq 1 20); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 14 \
     --search_folds dev0 --out g_${sc}_${i} --seed $((7000+i)) --epochs 60 > g_${sc}_${i}.log 2>&1 < /dev/null &
done
for i in $(seq 1 60); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 12 --device cpu --hrs 14 \
     --search_folds dev0 --out c_${sc}_${i} --seed $((8000+i)) --epochs 60 > c_${sc}_${i}.log 2>&1 < /dev/null &
done
sleep 60
echo "gpu=$(pgrep -fc 'device cuda') cpu=$(pgrep -fc 'device cpu') cat=$(pgrep -fc cat_iron.py)"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
uptime