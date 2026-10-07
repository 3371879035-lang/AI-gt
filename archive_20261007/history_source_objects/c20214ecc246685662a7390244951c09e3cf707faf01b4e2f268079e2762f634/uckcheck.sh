#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== UCB candidate verification (3 seeds x 3 folds) ==="
for i in 0 1 2; do
  if [ -f ucb_verify$i/verify.json ]; then
    /root/miniconda3/bin/python - <<PYEOF
import json
d=json.load(open('ucb_verify$i/verify.json'))
g=[d[k]['blend_gain'] for k in d]
print("cfg$i: mean %+.5f  min %+.5f  per-fold %s"%(sum(g)/len(g),min(g),[round(x,5) for x in g]))
PYEOF
  else
    echo "cfg$i: (not finished)"
  fi
done
grep -h "VERIFY" ucb_verify.log 2>/dev/null | tail -6
echo "=== workers: dream=$(pgrep -fc dream_nas.py) ==="