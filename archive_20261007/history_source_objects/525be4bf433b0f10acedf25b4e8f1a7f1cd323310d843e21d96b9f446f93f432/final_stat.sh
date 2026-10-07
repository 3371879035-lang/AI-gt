#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== KRR (kernel ridge, new function class) ==="; tail -5 krr.log 2>/dev/null
echo "=== fast verify ==="; grep -h FASTVERIFY fast_ver*.log 2>/dev/null | tail -3
echo "=== attribution procs: $(pgrep -fc attribute.py) | ledger?"; ls -la attribution_ledger.json 2>/dev/null | awk '{print $5,$9}'
echo "=== workers: dream=$(pgrep -fc dream_nas.py) ctl=$(pgrep -fc live_ctl3.sh) watch=$(pgrep -fc watch4.sh)"
echo "=== gpu: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"