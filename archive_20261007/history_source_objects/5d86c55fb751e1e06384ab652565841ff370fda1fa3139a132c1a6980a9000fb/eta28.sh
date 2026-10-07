#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
for f in 0 1 2; do OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 setsid nohup $PY -u ftt8.py fttsv $f > nf_ftt8_$f.log 2>&1 < /dev/null & done
sleep 6
echo "8seed OOF procs: $(pgrep -fc 'ftt8.py fttsv')"
for f in 0 1 2; do echo "-- $f: $(tail -2 nf_ftt8_$f.log)"; done
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
date +%H:%M:%S