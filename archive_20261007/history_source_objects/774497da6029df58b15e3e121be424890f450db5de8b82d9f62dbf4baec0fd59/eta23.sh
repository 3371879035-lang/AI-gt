#!/bin/bash
cd /root/autodl-tmp/kit
echo "now $(date +%H:%M:%S)"
echo "=== 报告 ==="; cat ftt_report.log 2>/dev/null
echo "=== 新鲜OOF文件 ==="; ls -l --time-style=+%H:%M:%S fttsv_*.npy fttfull_pred.npy 2>/dev/null
echo "=== 各折日志 ==="; for f in nf_fttg_0.log nf_fttg_1.log nf_fttg_2.log nf_ftt_full.log; do echo "-- $f:"; cat $f 2>/dev/null; done
echo "=== 进程 ==="; ps -eo pid=,etimes=,pcpu=,args= | grep -E "ftt_gpu|ftt_full" | grep -v grep | cut -c1-70
echo "=== GPU ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader