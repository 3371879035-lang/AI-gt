#!/bin/bash
cd /root/autodl-tmp/kit
sleep 110
echo "now $(date +%H:%M:%S)"
echo "=== 日志 ==="
for f in nf_ftt_save.log nf_ftt_f1.log nf_ftt_f2.log nf_ftt_full.log; do echo "-- $f:"; cat $f 2>/dev/null; done
echo "=== npy ==="
ls -l --time-style=+%H:%M:%S fttsv_*.npy fttfull_pred.npy 2>/dev/null
echo "=== 进程 ==="
pgrep -fc "ftt_save.py"; pgrep -fc "ftt_fold.py"; pgrep -fc "ftt_full.py"