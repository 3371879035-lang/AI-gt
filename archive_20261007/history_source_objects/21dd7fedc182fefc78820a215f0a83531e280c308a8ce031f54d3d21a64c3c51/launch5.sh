#!/bin/bash
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
pkill -f dream_nas.py; sleep 3
rm -f out_*/dream_nas_log.json
n=0
for i in $(seq 1 45); do
  m=$((i % 3))
  if [ $m -eq 0 ]; then sc=iron; else if [ $m -eq 1 ]; then sc=time; else sc=both; fi; fi
  sd=$((3000+i)); out="out_${sc}_r${i}"; n=$((n+1))
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 16 --device cuda --hrs 16 \
      --search_folds dev0,dev1 --out $out --seed $sd --epochs 300 > $out.log 2>&1 < /dev/null &
done
sleep 45
echo "workers: $(pgrep -c -f dream_nas)  (target 45)"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader