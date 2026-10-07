#!/bin/bash
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for i in $(seq 19 30); do
  m=$((i % 3)); case $m in 1) sc=iron;; 2) sc=time;; 0) sc=both;; esac
  out="g_${sc}_${i}"
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 8 --device cuda --hrs 15 \
      --search_folds dev0 --out $out --seed $((5000+i)) --epochs 120 > $out.log 2>&1 < /dev/null &
done
sleep 40
echo "gpu_workers: $(pgrep -fc 'device cuda')  cpu_workers: $(pgrep -fc 'device cpu')"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader