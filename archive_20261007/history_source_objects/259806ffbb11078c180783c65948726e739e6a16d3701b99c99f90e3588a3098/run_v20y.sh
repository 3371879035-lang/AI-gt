#!/bin/bash
cd /root/autodl-tmp/kit
mkdir -p t2src
cp "/root/autodl-tmp/kit/t2/source/work/v20y_final_20260926/"*.py t2src/ 2>/dev/null
ls t2src | head
sed -i 's/\r$//' v20y_ish.py
setsid nohup /root/miniconda3/bin/python -u v20y_ish.py > v20y_ish.log 2>&1 < /dev/null &
sleep 180; tail -8 v20y_ish.log