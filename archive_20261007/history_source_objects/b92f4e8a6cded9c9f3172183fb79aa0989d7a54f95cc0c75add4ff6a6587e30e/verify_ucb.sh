#!/bin/bash
cd /root/autodl-tmp/kit
/root/miniconda3/bin/python - <<'PYEOF'
import json,glob
rows=[]
for q in glob.glob('/root/autodl-tmp/kit/[uv]*/dream_nas_log.json'):
    n=q.split('/')[-2]
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        rows.append((e.get('best_reward',-9),n,json.dumps(e['best']['cfg'],sort_keys=True)))
rows.sort(reverse=True); seen=set(); out=[]
for r,n,c in rows:
    if c in seen: continue
    seen.add(c); out.append((r,n,c))
    if len(out)>=3: break
json.dump(out,open('ucb_top3.json','w'),indent=1)
for r,n,c in out: print("%+.5f %-12s %s"%(r,n,c[:120]))
PYEOF
echo "=== verify top-1 (3-seed x 3-fold) ==="
/root/miniconda3/bin/python - <<'PYEOF'
import json
o=json.load(open('ucb_top3.json'))
for i,(r,n,c) in enumerate(o):
    open('ucb_cfg%d.json'%i,'w').write(c)
    print(i,n,r)
PYEOF
S=iron
for i in 0 1 2; do
  timeout 900 /root/miniconda3/bin/python dream_nas.py --verify_cfg ucb_cfg$i.json --scope $S --device cuda --epochs 90 --data data --out ucb_verify$i >> ucb_verify.log 2>&1
  echo "--- cfg$i" >> ucb_verify.log
done
grep -h "VERIFY" ucb_verify.log | tail -12