#!/bin/bash
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
for i in $(seq 1 20); do
  m=$((i % 3)); if [ $m -eq 0 ]; then sc=iron; elif [ $m -eq 1 ]; then sc=time; else sc=both; fi
  sd=$((2000+i)); out="out_${sc}_x${i}"
  if [ -f "$out.pid" ] && kill -0 $(cat $out.pid) 2>/dev/null; then continue; fi
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 16 --device cuda --hrs 16 \
      --search_folds dev0,dev1 --out $out --seed $sd --epochs 400 > $out.log 2>&1 < /dev/null &
  echo $! > $out.pid
done
sleep 30
echo "running: $(pgrep -c -f dream_nas)"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader