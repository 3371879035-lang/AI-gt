#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
cp dream_nas_v3.py dream_nas.py
echo "=== smoke v3 ==="
timeout 260 $PY dream_nas.py --scope iron --iters 2 --batch 6 --device cuda --epochs 60 --smoke --data data --out out_smoke_v3 2>&1 | tail -4