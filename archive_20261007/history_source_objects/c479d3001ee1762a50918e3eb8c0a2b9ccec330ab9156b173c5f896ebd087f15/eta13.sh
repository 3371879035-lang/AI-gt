#!/bin/bash
cd /root/autodl-tmp/kit
t0=$(date +%s)
while [ $(( $(date +%s) - t0 )) -lt 300 ]; do
  if [ -s nf_ftt_save.log ]; then break; fi
  sleep 10
done
echo "check at $(date +%H:%M:%S)"
echo "--- nf_ftt_save.log ---"
cat nf_ftt_save.log
echo "--- fttwatch.log ---"
cat fttwatch.log
echo "--- 进程 ---"
ps -o pid=,etime=,time= -p $(pgrep -f 'ftt_save.py fttsv'|head -1) 2>/dev/null
echo "--- preds saved ---"
ls -l fttsv_*.npy 2>/dev/null
echo "--- GPU ---"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader