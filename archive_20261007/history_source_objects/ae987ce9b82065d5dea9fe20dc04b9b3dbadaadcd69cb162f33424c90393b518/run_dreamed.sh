#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' dreamed_structs.py
for w in boost moe; do TORCH_THREADS=4 setsid nohup /root/miniconda3/bin/python -u dreamed_structs.py $w > dreamed_$w.log 2>&1 < /dev/null & done
sleep 150
for w in boost moe; do echo "--- $w"; tail -4 dreamed_$w.log; done