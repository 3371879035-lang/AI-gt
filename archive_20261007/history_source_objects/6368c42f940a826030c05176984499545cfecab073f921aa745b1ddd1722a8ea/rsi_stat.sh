#!/bin/bash
cd /root/autodl-tmp/kit
echo "rsi procs: $(pgrep -fc rsi_loop.py)"
for s in 1 2 3 4; do echo "--- rsi seed $s"; tail -3 rsi_$s.log 2>/dev/null; done
echo "=== best across rsi logs ==="
grep -h "best_min" rsi_*.log 2>/dev/null | awk '{print $3, $0}' | sort -rn | head -3 | cut -c1-180