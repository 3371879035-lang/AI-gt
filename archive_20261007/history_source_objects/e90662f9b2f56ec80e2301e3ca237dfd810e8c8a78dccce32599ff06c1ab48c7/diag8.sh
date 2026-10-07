#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== catboost RESULT (key!) ==="; grep -h "RESULT" cat_iron_s*.log 2>/dev/null | head -6
echo "=== cat tail ==="; tail -2 cat_iron_s0.log
echo "=== v3 gens ==="; grep -h "^gen " g_*.log c_*.log 2>/dev/null | wc -l
grep -h "^gen " g_*.log c_*.log 2>/dev/null | tail -3
echo "=== gpu ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader