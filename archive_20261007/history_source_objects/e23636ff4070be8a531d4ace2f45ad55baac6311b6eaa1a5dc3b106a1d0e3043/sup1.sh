#!/bin/bash
cd /root/autodl-tmp/kit
echo "workers=$(pgrep -fc dream_nas.py) ctl=$(pgrep -fc live_ctl2.sh) watch=$(pgrep -fc watch4.sh) trees=$(pgrep -fc rsi_trees.py)"
echo "candidates logged: $(cat */candidates.jsonl 2>/dev/null | wc -l)"
echo "generations (y_): $(grep -h '^gen ' y_*.log 2>/dev/null | wc -l)"
echo "--- ctl2.log"; tail -2 ctl2.log 2>/dev/null
echo "--- watcher verdicts"; tail -3 VERIFY_SUMMARY.txt 2>/dev/null
echo "--- flagged"; cat FLAGGED.txt 2>/dev/null || echo none
echo "--- gpu"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "--- top recent candidates (from jsonl)"; /root/miniconda3/bin/python - <<'PYEOF'
import json,glob
best=[]
for q in glob.glob('*/candidates.jsonl'):
    for line in open(q):
        try: d=json.loads(line)
        except Exception: continue
        best.append((d.get('reward',-9),q.split('/')[0],d.get('gen')))
best.sort(reverse=True)
for r,w,g in best[:5]: print("   %+.5f %s gen%s"%(r,w,g))
PYEOF