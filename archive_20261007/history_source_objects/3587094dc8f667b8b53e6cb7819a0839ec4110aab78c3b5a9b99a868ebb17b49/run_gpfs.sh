#!/bin/bash
cd /root/autodl-tmp/kit
sed -i 's/\r$//' gpfs.py
for s in 1 2 3 4; do
  POP=16 GENS=10 setsid nohup /root/miniconda3/bin/python -u gpfs.py iron $s > gpfs_iron_$s.log 2>&1 < /dev/null &
done
sleep 180; for s in 1 2; do echo "--- iron seed $s"; tail -4 gpfs_iron_$s.log; done