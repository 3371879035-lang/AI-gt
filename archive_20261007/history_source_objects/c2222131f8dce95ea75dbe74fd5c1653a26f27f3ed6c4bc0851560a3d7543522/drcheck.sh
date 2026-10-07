#!/bin/bash
cd /root/autodl-tmp/kit
echo "=== workers ==="; echo "dream=$(pgrep -fc dream_nas.py) trees=$(pgrep -fc rsi_trees.py) watch=$(pgrep -fc watch4.sh)"
echo "=== UCB gens (u_/uc_/v_) ==="; grep -h "^gen " u_*.log uc_*.log v_*.log 2>/dev/null | wc -l
grep -h "^gen " u_*.log uc_*.log v_*.log 2>/dev/null | tail -4
echo "=== best rewards by family ==="
/root/miniconda3/bin/python - <<'PYEOF'
import json,glob
best={}
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    n=q.split('/')[-2]
    fam=n.split('_')[0]
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        r=e.get('best_reward',-9)
        if fam not in best or r>best[fam][0]: best[fam]=(r,n,json.dumps(e['best']['cfg'])[:110])
for k,v in sorted(best.items(),key=lambda kv:-kv[1][0]): print("  %-6s %+.5f %-14s %s"%(k,v[0],v[1],v[2]))
PYEOF
echo "=== watcher verdicts (3-seed x 3-fold) ==="; tail -4 VERIFY_SUMMARY.txt 2>/dev/null
echo "=== flagged ==="; cat FLAGGED.txt 2>/dev/null || echo "(none)"