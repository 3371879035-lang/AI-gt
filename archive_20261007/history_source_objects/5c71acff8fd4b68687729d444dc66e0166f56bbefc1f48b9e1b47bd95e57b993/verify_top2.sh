#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
cp dream_nas_v5.py dream_nas.py
S=$(cat cfg_top1.scope 2>/dev/null); echo "scope=$S"
echo "=== verify top1 (epochs 200, 3 folds) ==="
timeout 290 $PY dream_nas.py --verify_cfg cfg_top1.json --scope $S --device cuda --epochs 200 --data data --out verify_top1 2>&1 | tail -6