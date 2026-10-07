#!/bin/bash
cd /root/autodl-tmp/kit
# keep only 8 tree-RSI workers
K=$(pgrep -f rsi_trees.py | tail -n +9)
[ -n "$K" ] && kill $K 2>/dev/null
sleep 3
echo "trees now: $(pgrep -fc rsi_trees.py)  dream: $(pgrep -fc dream_nas.py)"
sleep 120
echo "=== UCB gens: $(grep -h '^gen ' u_*.log uc_*.log 2>/dev/null | wc -l)"
grep -h '^gen ' u_*.log uc_*.log 2>/dev/null | tail -3
echo "gpu: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"