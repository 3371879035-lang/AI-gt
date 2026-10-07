#!/bin/bash
cd /root/autodl-tmp/kit
echo "dream=$(pgrep -fc dream_nas.py) trees=$(pgrep -fc rsi_trees.py) watch=$(pgrep -fc watch4.sh)"
echo "log sizes (UCB):"; ls -la u_iron_1.log u_time_2.log uc_iron_31.log 2>/dev/null | awk '{print $5, $9}'
echo "gens:"; grep -h "^gen " u_*.log uc_*.log 2>/dev/null | wc -l
grep -h "^gen " u_*.log uc_*.log 2>/dev/null | tail -3
echo "gpu: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"