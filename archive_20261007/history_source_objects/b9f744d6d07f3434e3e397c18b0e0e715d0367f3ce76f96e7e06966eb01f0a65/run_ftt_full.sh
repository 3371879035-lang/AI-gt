#!/bin/bash
cd /root/autodl-tmp/kit
pkill -f "newfuncs.py ftt" 2>/dev/null; sleep 2
TORCH_THREADS=10 setsid nohup /root/miniconda3/bin/python -u newfuncs.py ftt > nf_ftt_full.log 2>&1 < /dev/null &
sleep 20
echo "FT-Transformer (FULL budget) started: $(pgrep -fc 'newfuncs.py ftt')"
grep -c "epochs=300" newfuncs.py