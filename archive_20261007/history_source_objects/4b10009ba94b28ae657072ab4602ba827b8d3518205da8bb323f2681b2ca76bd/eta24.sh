#!/bin/bash
cd /root/autodl-tmp/kit
sleep 100
echo "now $(date +%H:%M:%S)"
echo "=== ftt_report.log ==="; cat ftt_report.log 2>/dev/null
echo "=== 各折日志 ==="; for f in nf_fttg_0.log nf_fttg_1.log nf_fttg_2.log; do echo "-- $f: $(cat $f 2>/dev/null)"; done
echo "=== OOF文件 ==="; ls -l --time-style=+%H:%M:%S fttsv_*.npy 2>/dev/null
echo "=== 进程/GPU ==="; pgrep -fc ftt_gpu.py; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader