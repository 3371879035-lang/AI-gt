#!/bin/bash
cd /root/autodl-tmp/kit
sed -i "s/device='cuda'/device=os.environ.get('SG_DEV','cpu')/g" sparse_gate.py
for cfg in "6 0.003" "12 0.003" "6 0.01" "4 0.001"; do
  set -- $cfg
  SG_DEV=cpu TORCH_THREADS=4 setsid nohup /root/miniconda3/bin/python -u sparse_gate.py $1 $2 > sg_$1_$2.log 2>&1 < /dev/null &
done
sleep 200; for f in sg_*.log; do echo "--- $f"; tail -4 $f; done