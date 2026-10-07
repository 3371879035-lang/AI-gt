#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== running ==="
echo "dream_nas: $(pgrep -fc dream_nas.py)  rsi_trees: $(pgrep -fc rsi_trees.py)  rsi_loop: $(pgrep -fc rsi_loop.py)  watch: $(pgrep -fc watch4.sh)  transformer: $(pgrep -fc transformer.py)  newspaces: $(pgrep -fc newspaces.py)"
echo "=== gpu ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "=== loads ==="; uptime
echo "=== tree-RSI best ==="; grep -h "^gen" rsit_*.log 2>/dev/null | awk '{print $4}' | sort -rn | head -3
echo "=== transformer logs ==="; for f in transformer_*.log; do echo "-- $f"; tail -2 $f 2>/dev/null; done
echo "=== refresh old watch summary ==="; tail -2 VERIFY_SUMMARY.txt 2>/dev/null