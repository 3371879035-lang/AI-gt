#!/bin/bash
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
echo "=== currently running: $(pgrep -c -f dream_nas) ==="
i=0
for sc in iron iron iron iron iron iron iron iron iron iron time time time time both both both both both both; do
  i=$((i+1)); sd=$((1000+i)); out="out_${sc}_w${i}"
  if pgrep -f "out $out" >/dev/null 2>&1; then continue; fi
  setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 16 --device cuda --hrs 17 \
      --search_folds dev0,dev1 --out $out --seed $sd --epochs 400 > $out.log 2>&1 < /dev/null &
done
sleep 30
echo "=== now running: $(pgrep -c -f dream_nas) ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader