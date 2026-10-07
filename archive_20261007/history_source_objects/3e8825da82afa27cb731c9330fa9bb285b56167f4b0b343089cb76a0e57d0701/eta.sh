#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== running jobs ==="
echo "integrated: $(pgrep -fc integrated_)  search: $(pgrep -fc dream_nas.py)  ctl: $(pgrep -fc live_ctl3.sh)  watch: $(pgrep -fc watch4.sh)  ftt: $(pgrep -fc 'newfuncs.py ftt')"
echo "=== FT-Transformer full-budget progress ==="
tail -4 nf_ftt_full.log 2>/dev/null; echo "(log bytes: $(stat -c%s nf_ftt_full.log 2>/dev/null))"
echo "=== dream structures (d2_*) ==="
grep -h "^gen " d2_*.log 2>/dev/null | tail -3
echo "=== best candidate anywhere (last 30 min) ==="
/root/miniconda3/bin/python - <<'PYEOF'
import json,glob,time,os
b=[]
for q in glob.glob('*/candidates.jsonl'):
    if time.time()-os.path.getmtime(q) < 3600:
        for line in open(q):
            try: d=json.loads(line)
            except Exception: continue
            b.append((d.get('reward',-9),q.split('/')[0]))
b.sort(reverse=True)
for x in b[:3]: print("   %+.5f %s"%x)
PYEOF