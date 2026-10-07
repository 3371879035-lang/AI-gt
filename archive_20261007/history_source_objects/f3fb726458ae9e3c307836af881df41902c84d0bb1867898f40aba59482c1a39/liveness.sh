#!/bin/bash
cd /root/autodl-tmp/kit
date
echo "workers: $(pgrep -fc dream_nas.py)  watcher: $(pgrep -fc watch3.sh)"
echo "=== newest worker log mtimes ==="
ls -lt --time-style=+%H:%M g_*.log c_*.log 2>/dev/null | head -5 | awk '{print $6, $7}'
echo "=== newest dream_nas_log.json mtimes ==="
ls -lt --time-style=+%H:%M */dream_nas_log.json 2>/dev/null | head -5 | awk '{print $6, $7}'
echo "=== total gens logged ==="; grep -h '^gen ' g_*.log c_*.log 2>/dev/null | wc -l
echo "=== gpu ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "=== load ==="; uptime
echo "=== last VERIFY_SUMMARY ==="; tail -3 VERIFY_SUMMARY.txt 2>/dev/null