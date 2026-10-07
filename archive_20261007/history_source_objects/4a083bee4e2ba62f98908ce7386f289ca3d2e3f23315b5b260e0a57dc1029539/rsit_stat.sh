#!/bin/bash
cd /root/autodl-tmp/kit
for s in 1 2 3 4 5 6; do echo "--- rsit seed $s"; tail -2 rsit_$s.log 2>/dev/null; done
echo "=== best across seeds ==="
grep -h "^gen" rsit_*.log 2>/dev/null | awk '{print $4,$0}' | sort -rn | head -3 | cut -c1-170