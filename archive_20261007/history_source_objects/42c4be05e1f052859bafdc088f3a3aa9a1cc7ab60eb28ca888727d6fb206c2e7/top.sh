#!/bin/bash
cd /root/autodl-tmp/kit
/root/miniconda3/bin/python - <<'PYEOF'
import json,glob
rows=[]
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        rows.append((e.get('best_reward',-9),q.split('/')[-2],json.dumps(e['best']['cfg'])))
rows.sort(reverse=True); print("generations logged:",len(rows))
seen=set()
for r,q,c in rows:
    if c in seen: continue
    seen.add(c); print("%+.5f %-16s %s"%(r,q,c))
    if len(seen)>=5: break
PYEOF