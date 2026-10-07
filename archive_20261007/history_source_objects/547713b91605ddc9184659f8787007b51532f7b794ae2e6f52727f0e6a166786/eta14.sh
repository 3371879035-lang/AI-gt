#!/bin/bash
cd /root/autodl-tmp/kit
echo "now $(date +%H:%M:%S)"
echo "--- nf_ftt_save.log ---"; cat nf_ftt_save.log
echo "--- fttwatch.log ---"; cat fttwatch.log 2>/dev/null
ps -o pid=,etime=,time= -p $(pgrep -f 'ftt_save.py fttsv'|head -1) 2>/dev/null
ls -l fttsv_*.npy 2>/dev/null
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader