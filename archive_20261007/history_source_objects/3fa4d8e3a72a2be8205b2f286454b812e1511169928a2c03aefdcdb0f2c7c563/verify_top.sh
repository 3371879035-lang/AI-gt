#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
$PY - <<'PYEOF'
import json,glob
best=None
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        r=e.get('best_reward',-9)
        if best is None or r>best[0]: best=(r,q.split('/')[-2],e['best']['cfg'])
print("top:",best[0],best[1])
json.dump(best[2],open('/root/autodl-tmp/kit/cfg_top1.json','w'))
scope='both' if 'both' in best[1] else ('time' if 'time' in best[1] else 'iron')
open('/root/autodl-tmp/kit/cfg_top1.scope','w').write(scope)
print("scope:",scope)
print(json.dumps(best[2]))
PYEOF
S=$(cat cfg_top1.scope)
echo "=== verify (scope=$S, 3 folds + export) ==="
timeout 280 $PY dream_nas.py --verify_cfg cfg_top1.json --scope $S --device cuda --epochs 200 --out verify_top1 2>&1 | tail -6