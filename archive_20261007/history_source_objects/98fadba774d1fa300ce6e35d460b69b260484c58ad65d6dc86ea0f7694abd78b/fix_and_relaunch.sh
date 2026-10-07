#!/bin/bash
cd /root/autodl-tmp/kit
# 1) restart FT-Transformer with the fixed (non-redundant) code
for p in $(pgrep -f "newfuncs.py ftt"); do kill $p 2>/dev/null; done
sleep 2
TORCH_THREADS=10 setsid nohup /root/miniconda3/bin/python -u newfuncs.py ftt > nf_ftt_fix.log 2>&1 < /dev/null &
# 2) relaunch dream-structure workers
n=0
for i in $(seq 0 11); do
  f="dream_worker_$i.seedcfg"; [ -f "$f" ] || continue
  n=$((n+1)); m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
  out="d3_${sc}_${i}"; cp "$f" "${out}.seedcfg"
  setsid nohup /root/miniconda3/bin/python dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 3 \
     --search_folds dev0 --out $out --seed $((70000+i)) --epochs 90 > $out.log 2>&1 < /dev/null &
done
sleep 40
echo "FT-Transformer(fixed) restart: $(pgrep -fc 'newfuncs.py ftt') | dream workers relaunched: $n | total dream=$(pgrep -fc dream_nas.py)"