#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
for i in 0 1 2 3; do NC=8 OMP_NUM_THREADS=2 setsid nohup $PY ens_iron.py $i 4 > ens_s$i.log 2>&1 < /dev/null & done
sleep 90; echo "procs=$(pgrep -fc ens_iron.py)"; for i in 0 1 2 3; do echo "--- s$i"; tail -2 ens_s$i.log; done