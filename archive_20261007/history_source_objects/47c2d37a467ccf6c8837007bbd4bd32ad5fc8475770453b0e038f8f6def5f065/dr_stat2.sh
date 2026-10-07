#!/bin/bash
cd /root/autodl-tmp/kit
echo "workers=$(pgrep -fc dream_nas.py) ctl=$(pgrep -fc live_ctl3.sh) watch=$(pgrep -fc watch4.sh)"
echo "=== DREAMED structure results (dr_*) ==="
grep -h "^gen " dr_*.log 2>/dev/null | tail -6
echo "=== best across all recent candidates ==="
/root/miniconda3/bin/python - <<'PYEOF'
import json,glob
best=[]
for q in glob.glob('*/candidates.jsonl'):
    w=q.split('/')[0]
    for line in open(q):
        try: d=json.loads(line)
        except Exception: continue
        best.append((d.get('reward',-9),w,d.get('gen')))
best.sort(reverse=True)
for r,w,g in best[:5]: print("   %+.5f %s gen%s"%(r,w,g))
print("total candidates logged:",len(best))
PYEOF
echo "=== gpu ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader