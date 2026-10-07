#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' rsi_loop.py
P=$(pgrep -f rsi_loop.py); [ -n "$P" ] && kill $P; sleep 2
for s in 1 2 3 4 5 6 7 8; do POP=10 GENS=14 setsid nohup /root/miniconda3/bin/python -u rsi_loop.py $s > rsi_$s.log 2>&1 < /dev/null & done
sleep 160; for s in 1 2 3; do echo "--- rsi seed $s"; tail -3 rsi_$s.log; done