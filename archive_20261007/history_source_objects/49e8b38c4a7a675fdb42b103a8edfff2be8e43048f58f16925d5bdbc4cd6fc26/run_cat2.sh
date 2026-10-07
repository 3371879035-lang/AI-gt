#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
echo "=== v3 foreground timing test (1 gen, 4 cands, 60 epochs, GPU) ==="
start=$(date +%s)
timeout 250 $PY dream_nas.py --scope iron --iters 1 --batch 4 --device cuda --epochs 60 --data data --out v3bench 2>&1 | tail -3
echo "elapsed: $(( $(date +%s) - start ))s"
echo "=== relaunch catboost (6 shards x 6 seeds) ==="
pkill -f cat_iron.py; sleep 1
for i in 0 1 2 3 4 5; do TC=4 NSEED=6 setsid nohup $PY cat_iron.py $i 6 > cat_iron_s$i.log 2>&1 < /dev/null & done
sleep 30; echo "cat procs: $(pgrep -fc cat_iron.py)"