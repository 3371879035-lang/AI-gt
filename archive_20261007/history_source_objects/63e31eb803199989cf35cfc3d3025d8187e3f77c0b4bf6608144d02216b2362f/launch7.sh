#!/bin/bash
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
pkill -f dream_nas.py; sleep 4
rm -f out_*/dream_nas_log.json
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 18 GPU workers
for i in $(seq 1 18); do
  m=$((i % 3)); case $m in 1) sc=iron;; 2) sc=time;; 0) sc=both;; esac
  out="g_${sc}_${i}"
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 8 --device cuda --hrs 15 \
      --search_folds dev0 --out $out --seed $((5000+i)) --epochs 120 > $out.log 2>&1 < /dev/null &
done
# 30 CPU workers (208 cores available)
for i in $(seq 1 30); do
  m=$((i % 3)); case $m in 1) sc=iron;; 2) sc=time;; 0) sc=both;; esac
  out="c_${sc}_${i}"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 8 --device cpu --hrs 15 \
      --search_folds dev0 --out $out --seed $((6000+i)) --epochs 120 > $out.log 2>&1 < /dev/null &
done
sleep 60
echo "gpu_workers: $(pgrep -fc 'device cuda')  cpu_workers: $(pgrep -fc 'device cpu')"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
uptime