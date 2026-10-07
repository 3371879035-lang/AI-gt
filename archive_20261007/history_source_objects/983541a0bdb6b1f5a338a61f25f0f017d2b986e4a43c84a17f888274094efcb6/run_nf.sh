#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' newfuncs.py
for w in ftt tabm quant; do TORCH_THREADS=5 setsid nohup /root/miniconda3/bin/python -u newfuncs.py $w > nf_$w.log 2>&1 < /dev/null & done
sleep 240
for w in ftt tabm quant; do echo "--- $w"; tail -3 nf_$w.log 2>/dev/null; done
echo "=== KRR ==="; tail -3 krr.log 2>/dev/null || echo "(krr still running/empty)"