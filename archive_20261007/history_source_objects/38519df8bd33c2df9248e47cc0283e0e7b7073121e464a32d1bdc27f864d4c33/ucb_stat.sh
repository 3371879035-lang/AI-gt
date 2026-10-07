#!/bin/bash
cd /root/autodl-tmp/kit
echo "workers: dream=$(pgrep -fc dream_nas.py) trees=$(pgrep -fc rsi_trees.py)"
echo "=== UCB runs (first generations) ==="
grep -h "^gen " u_*.log uc_*.log 2>/dev/null | tail -5
echo "=== count gens by family ==="
for f in u_iron u_time u_both uc_iron uc_time uc_both; do n=$(grep -h "^gen " ${f}_*.log 2>/dev/null | wc -l); [ "$n" -gt 0 ] && echo "  $f: $n gens"; done
echo "=== tree-RSI best ==="; grep -h "^gen" rsit_*.log 2>/dev/null | awk '{print $4}' | sort -rn | head -2
echo "=== gpu ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader