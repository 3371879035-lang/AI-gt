#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
pkill -f krr.py 2>/dev/null
# FT-Transformer with reduced budget (150 epochs, 1 seed per fold x 3 folds x 2 targets)
sed -i 's/for sd in (11,22)\]/for sd in (11,)]/g; s/epochs=300/epochs=150/g' newfuncs.py
TORCH_THREADS=8 setsid nohup $PY -u newfuncs.py ftt > nf_ftt2.log 2>&1 < /dev/null &
sleep 250
echo "=== FT-Transformer (150 epochs) ==="; cat nf_ftt2.log 2>/dev/null | tail -8
echo "procs: $(pgrep -fc newfuncs.py)"