#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== STATUS.log ==="; tail -3 STATUS.log 2>/dev/null
echo "=== VERIFY_SUMMARY (last 4) ==="; tail -4 VERIFY_SUMMARY.txt 2>/dev/null
echo "=== top rewards ==="; /root/miniconda3/bin/python - <<'PYEOF'
import json,glob
rows={'iron':[],'time':[],'both':[]}
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    n=q.split('/')[-2]
    sc='iron' if 'iron' in n else ('time' if 'time' in n else 'both')
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]): rows[sc].append(e.get('best_reward',-9))
for sc in rows:
    r=sorted(rows[sc],reverse=True)
    print("%s: gens=%d best=%+.4f"%(sc,len(r),r[0] if r else 0))
PYEOF