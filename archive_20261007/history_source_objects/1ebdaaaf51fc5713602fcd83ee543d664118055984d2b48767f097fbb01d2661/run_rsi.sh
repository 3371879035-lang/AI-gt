#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' rsi_loop.py
for s in 1 2 3 4 5 6; do POP=10 GENS=12 setsid nohup /root/miniconda3/bin/python -u rsi_loop.py $s > rsi_$s.log 2>&1 < /dev/null & done
sleep 150; for s in 1 2; do echo "--- rsi seed $s"; tail -4 rsi_$s.log; done