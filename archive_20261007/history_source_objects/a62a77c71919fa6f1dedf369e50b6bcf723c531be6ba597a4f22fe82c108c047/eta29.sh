#!/bin/bash
cd /root/autodl-tmp/kit
echo "now $(date +%H:%M:%S)"
for f in 0 1 2; do echo "-- OOF$f: $(cat nf_ftt8_$f.log 2>/dev/null | tail -2 | tr '\n' ' ')"; done
for i in 0 1 2 3; do echo "-- shard$i: $(tail -1 nf_ftt8full_$i.log 2>/dev/null)"; done
ls -l --time-style=+%H:%M:%S fttsv8_*.npy ftt8_shard*.npy 2>/dev/null
pgrep -fc "ftt8.py fttsv"; pgrep -fc ftt8_full.py