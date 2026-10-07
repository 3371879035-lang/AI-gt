#!/bin/bash
cd /root/autodl-tmp/kit
/root/miniconda3/bin/python - <<'PYEOF'
import json
d=json.load(open('policy_proposals.json'))
for i,o in enumerate(d['proposals'][:5]):
    json.dump(o['cfg'],open('pol_cfg%d.json'%i,'w'))
    print("cfg%d pred %+.5f %s"%(i,o['pred'],json.dumps(o['cfg'],sort_keys=True)[:110]))
PYEOF
for i in 0 1 2 3 4; do
  ( timeout 1200 /root/miniconda3/bin/python dream_nas.py --verify_cfg pol_cfg$i.json --scope iron --device cuda --epochs 90 --data data --out pol_verify$i > pol_verify$i.log 2>&1 ) &
done
wait
for i in 0 1 2 3 4; do
  if [ -f pol_verify$i/verify.json ]; then
    /root/miniconda3/bin/python - <<PYEOF
import json
d=json.load(open('pol_verify$i/verify.json'))
g=[d[k]['blend_gain'] for k in d]
print("policy-cfg$i: mean %+.5f min %+.5f  per-fold %s"%(sum(g)/len(g),min(g),[round(x,5) for x in g]))
PYEOF
  else echo "policy-cfg$i: (not finished)"; fi
done