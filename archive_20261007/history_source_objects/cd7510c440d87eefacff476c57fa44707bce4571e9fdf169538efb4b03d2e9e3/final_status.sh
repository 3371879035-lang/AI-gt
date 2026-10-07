#!/bin/bash
cd /root/autodl-tmp/kit
echo "--- MoE"; tail -5 dreamed_moe.log 2>/dev/null
echo "--- search: $(pgrep -fc dream_nas.py) workers, gens=$(grep -h '^gen ' g_*.log c_*.log 2>/dev/null | wc -l)"
echo "--- watcher summary"; tail -3 VERIFY_SUMMARY.txt 2>/dev/null
echo "--- gpu"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader