#!/bin/bash
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
grep -q '"target"' dream_nas.py && echo "target gene: present" || echo "target gene: MISSING"
pkill -f dream_nas.py; sleep 4
rm -f out_*/dream_nas_log.json
for i in $(seq 1 45); do
  m=$((i % 4))
  case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  sd=$((4000+i)); out="out_${sc}_g${i}"
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 8 --device cuda --hrs 15 \
      --search_folds dev0 --out $out --seed $sd --epochs 120 > $out.log 2>&1 < /dev/null &
done
sleep 50
echo "workers: $(pgrep -c -f dream_nas)"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader