#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' ens40.py
for f in 0 1 2; do OMP_NUM_THREADS=4 setsid nohup /root/miniconda3/bin/python -u ens40.py > ens40_$f.log 2>&1 < /dev/null & done
sleep 260; for f in 0 1 2; do echo "--- $f"; tail -3 ens40_$f.log 2>/dev/null; done