#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
$PY - <<'PYEOF'
import json,glob
best=None
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    if 'time' not in q: continue
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        r=e.get('best_reward',-9)
        if best is None or r>best[0]: best=(r,q.split('/')[-2],e['best']['cfg'])
print("time-top:",best[0],best[1]); json.dump(best[2],open('cfg_time_top.json','w')); print(json.dumps(best[2]))
PYEOF
echo "=== verify time candidate on 3 folds (90 epochs) ==="
timeout 280 $PY dream_nas.py --verify_cfg cfg_time_top.json --scope time --device cuda --epochs 90 --data data --out verify_time_top 2>&1 | tail -6