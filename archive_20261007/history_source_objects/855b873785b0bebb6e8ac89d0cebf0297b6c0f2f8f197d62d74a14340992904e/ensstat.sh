#!/bin/bash
cd /root/autodl-tmp/kit
echo "ens procs: $(pgrep -fc ens_iron.py)"
for i in 0 1 2 3; do
  echo "--- shard $i"
  grep -h "fold" ens_s$i.log 2>/dev/null | tail -4
done