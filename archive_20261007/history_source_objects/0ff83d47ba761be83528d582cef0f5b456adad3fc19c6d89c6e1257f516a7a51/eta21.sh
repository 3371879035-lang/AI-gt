#!/bin/bash
cd /root/autodl-tmp/kit
p=$(pgrep -f "ftt_save.py fttsv" | head -1)
echo "main $(ps -o etime=,time=,pcpu= -p $p)"
p1=$(pgrep -f "ftt_fold.py fttsv 1" | head -1); echo "fold1 $(ps -o etime=,time=,pcpu= -p $p1)"
p2=$(pgrep -f "ftt_fold.py fttsv 2" | head -1); echo "fold2 $(ps -o etime=,time=,pcpu= -p $p2)"
pf=$(pgrep -f "ftt_full.py" | head -1); echo "full  $(ps -o etime=,time=,pcpu= -p $pf)"
echo; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "load: $(cat /proc/loadavg)"
date +%H:%M:%S