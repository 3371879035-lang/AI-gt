#!/bin/bash
cd /root/autodl-tmp/kit
echo "now $(date +%H:%M:%S)"
for f in 0 1 2; do echo "-- L OOF$f: $(cat nf_fttL_$f.log 2>/dev/null | tail -2 | tr '\n' ' ')"; done
for i in 0 1 2 3; do echo "-- L shard$i: $(tail -1 nf_fttLfull_$i.log 2>/dev/null)"; done
ls -l --time-style=+%H:%M:%S fttsL_*.npy fttL_shard*.npy 2>/dev/null
echo "procs: OOF=$(pgrep -fc 'fttL.py fttsv') shards=$(pgrep -fc fttL_full.py)"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader