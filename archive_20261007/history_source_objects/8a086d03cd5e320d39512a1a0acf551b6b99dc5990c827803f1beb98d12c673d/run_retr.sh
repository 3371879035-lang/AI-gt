#!/bin/bash
cd /root/autodl-tmp/kit
/root/miniconda3/bin/python -c "import lightgbm" 2>/dev/null || /root/miniconda3/bin/pip -q install lightgbm
setsid nohup /root/miniconda3/bin/python retrieval.py > retrieval.log 2>&1 < /dev/null &
sleep 60; tail -5 retrieval.log