#!/bin/bash
cd /root/autodl-tmp/kit
echo "now $(date +%H:%M:%S)"
echo "=== 进程 ==="
ps -eo pid=,etimes=,time=,args= | grep -E "ftt_save|ftt_fold|ftt_full|dream_nas" | grep -v grep | cut -c1-95
echo
echo "=== OOF预测文件 ==="
ls -l fttsv_*.npy fttfull_pred.npy 2>/dev/null
echo
echo "=== 各日志 ==="
for f in nf_ftt_save.log nf_ftt_f1.log nf_ftt_f2.log nf_ftt_full.log; do echo "-- $f ($(stat -c%s $f 2>/dev/null)B):"; cat $f 2>/dev/null | tail -4; done
echo
echo "=== 监控 ==="
cat fttwatch.log 2>/dev/null
echo
echo "=== GPU ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | head