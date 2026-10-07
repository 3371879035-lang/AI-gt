#!/bin/bash
cd /root/autodl-tmp/kit
/root/miniconda3/bin/python - <<'PYEOF'
import json,glob
rows={'iron':[],'time':[],'both':[]}
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    try: d=json.load(open(q))
    except Exception: continue
    name=q.split('/')[-2]
    sc='iron' if 'iron' in name else ('time' if 'time' in name else 'both')
    for e in d.get('log',[]):
        rows[sc].append((e.get('best_reward',-9),name,json.dumps(e['best']['cfg'],sort_keys=True)))
for sc in ('iron','time','both'):
    rs=sorted(rows[sc],reverse=True); seen=set(); print("== %s (%d gens)"%(sc,len(rs)))
    for r,q,c in rs:
        if c in seen: continue
        seen.add(c); print("  %+.4f %-12s %s"%(r,q,c[:120]))
        if len(seen)>=2: break
PYEOF
echo "watching: verify_done=$(ls verified/*.done 2>/dev/null | wc -l) workers=gpu$(pgrep -fc 'device cuda')/cpu$(pgrep -fc 'device cpu')"