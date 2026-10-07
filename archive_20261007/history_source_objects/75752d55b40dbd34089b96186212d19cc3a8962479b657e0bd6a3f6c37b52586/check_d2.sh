#!/bin/bash
cd /root/autodl-tmp/kit
echo "d2 (dreamed) alive: $(pgrep -fc 'out d2_')"
echo "=== d2 dreamed results ==="; grep -h "^gen " d2_*.log 2>/dev/null | tail -6
echo "=== top candidates overall ==="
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
echo "workers=$(pgrep -fc dream_nas.py) ctl=$(pgrep -fc live_ctl3.sh) watch=$(pgrep -fc watch4.sh)"