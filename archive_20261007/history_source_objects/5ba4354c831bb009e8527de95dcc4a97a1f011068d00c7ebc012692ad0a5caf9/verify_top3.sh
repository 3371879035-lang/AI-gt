#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
S=$(cat cfg_top1.scope)
echo "=== verify top1 at SAME epochs=60 as search (scope=$S) ==="
timeout 290 $PY dream_nas.py --verify_cfg cfg_top1.json --scope $S --device cuda --epochs 60 --data data --out verify_top1e60 2>&1 | tail -5
echo "=== top5 configs to verify later ==="
$PY - <<'PYEOF'
import json,glob
rows=[]
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        rows.append((e.get('best_reward',-9),q.split('/')[-2],json.dumps(e['best']['cfg'])))
rows.sort(reverse=True); seen=set(); n=0
for r,q,c in rows:
    if c in seen: continue
    seen.add(c); print("%+.4f %-14s %s"%(r,q,c)); n+=1
    if n>=5: break
PYEOF