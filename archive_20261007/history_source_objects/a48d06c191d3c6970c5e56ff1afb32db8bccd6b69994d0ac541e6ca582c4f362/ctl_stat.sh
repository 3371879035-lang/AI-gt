#!/bin/bash
cd /root/autodl-tmp/kit
echo "live_ctl: $(pgrep -fc live_ctl.sh)  dream: $(pgrep -fc dream_nas.py)  trees: $(pgrep -fc rsi_trees.py)  watch: $(pgrep -fc watch4.sh)"
echo "--- ctl.log"; tail -3 ctl.log 2>/dev/null
echo "--- gpu"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "--- new owner generations (w_*/u_*)"; grep -h "^gen " w_*.log u_*.log uc_*.log 2>/dev/null | wc -l
grep -h "^gen " w_*.log 2>/dev/null | tail -2