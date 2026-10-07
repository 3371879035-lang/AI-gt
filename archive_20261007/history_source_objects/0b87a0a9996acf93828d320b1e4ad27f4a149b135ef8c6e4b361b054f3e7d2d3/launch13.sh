#!/bin/bash
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
PIDS=$(pgrep -f dream_nas.py); [ -n "$PIDS" ] && kill $PIDS; sleep 4
cp dream_nas_v6.py dream_nas.py
rm -rf g_* c_*
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2
for i in $(seq 1 16); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 12 \
     --search_folds dev0 --out g_${sc}_${i} --seed $((13000+i)) --epochs 90 > g_${sc}_${i}.log 2>&1 < /dev/null &
done
for i in $(seq 1 40); do
  m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 12 --device cpu --hrs 12 \
     --search_folds dev0 --out c_${sc}_${i} --seed $((13500+i)) --epochs 90 > c_${sc}_${i}.log 2>&1 < /dev/null &
done
sleep 40; echo "gpu=$(pgrep -fc 'device cuda') cpu=$(pgrep -fc 'device cpu') watcher=$(pgrep -fc watch2.sh)"