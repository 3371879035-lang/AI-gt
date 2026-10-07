#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== FT-Transformer foreground (捕获错误) ==="
timeout 280 /root/miniconda3/bin/python -u newfuncs.py ftt 2>&1 | tail -12
echo "=== KRR status ==="
pgrep -fa krr.py | head -2
head -c 400 krr.log 2>/dev/null