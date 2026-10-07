#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' minipfn.py
setsid nohup /root/miniconda3/bin/python -u minipfn.py loo > minipfn_loo.log 2>&1 < /dev/null &
sleep 120; tail -8 minipfn_loo.log