#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== DREAMED structures (dr_*) first generations ==="
grep -h "^gen " dr_*.log 2>/dev/null | tail -5
echo "=== top candidates now ==="
/root/miniconda3/bin/python - <<'PYEOF'
import json,glob
b=[]
for q in glob.glob('*/candidates.jsonl'):
    for line in open(q):
        try: d=json.loads(line)
        except Exception: continue
        b.append((d.get('reward',-9),q.split('/')[0],int(d.get('gen',0))))
b.sort(reverse=True)
for x in b[:4]: print("   %+.5f %s gen%d"%x)
print("   total:",len(b))
PYEOF
echo "workers: dream=$(pgrep -fc dream_nas.py) ctl=$(pgrep -fc live_ctl3.sh) watch=$(pgrep -fc watch4.sh)"
echo "gpu: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"