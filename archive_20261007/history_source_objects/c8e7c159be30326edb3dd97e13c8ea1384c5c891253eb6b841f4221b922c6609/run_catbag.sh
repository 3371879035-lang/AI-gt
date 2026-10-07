#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' catbag.py
setsid nohup /root/miniconda3/bin/python -u catbag.py > catbag.log 2>&1 < /dev/null &
sleep 120; tail -6 catbag.log