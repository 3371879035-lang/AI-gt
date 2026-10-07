#!/bin/bash
cd /root/autodl-tmp/kit
echo "dream workers: $(pgrep -fc dream_nas.py) | cat workers: $(pgrep -fc cat_iron.py)"
echo "== gen lines =="; grep -h "^gen " g_*.log c_*.log 2>/dev/null | wc -l
grep -h "^gen " g_*.log c_*.log 2>/dev/null | tail -3
echo "== catboost =="; grep -h "RESULT\|MAE" cat_iron_s*.log 2>/dev/null | tail -4
echo "== gpu =="; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "== load =="; uptime