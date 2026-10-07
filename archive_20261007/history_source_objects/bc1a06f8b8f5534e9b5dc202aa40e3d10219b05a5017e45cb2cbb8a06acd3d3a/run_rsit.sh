#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' rsi_trees.py
for s in 1 2 3 4 5 6; do POP=6 GENS=20 setsid nohup /root/miniconda3/bin/python -u rsi_trees.py $s > rsit_$s.log 2>&1 < /dev/null & done
sleep 150; for s in 1 2 3; do echo "--- seed $s"; tail -3 rsit_$s.log 2>/dev/null; done