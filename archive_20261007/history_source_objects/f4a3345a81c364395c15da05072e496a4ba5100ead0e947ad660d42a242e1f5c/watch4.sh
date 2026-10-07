#!/bin/bash
# watcher v4: fix mean_gain (unquoted heredoc so $tag expands), write STATUS line each cycle
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
mkdir -p verified
SUM=VERIFY_SUMMARY.txt
while true; do
  $PY - <<'PYEOF' > /tmp/top3.txt
import json,glob
rows=[]
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        rows.append((e.get('best_reward',-9),q.split('/')[-2],json.dumps(e['best']['cfg'],sort_keys=True)))
rows.sort(reverse=True); seen=set()
for r,q,c in rows:
    if c in seen: continue
    seen.add(c); print("%.6f|%s|%s"%(r,q,c))
    if len(seen)>=3: break
PYEOF
  i=0
  while IFS='|' read -r R Q C; do
    i=$((i+1)); tag="${Q}_v4_${i}"
    if [ -n "$C" ] && [ ! -f "verified/$tag.done" ]; then
      echo "$C" > "verified/$tag.cfg"
      S=iron; case "$Q" in *time*) S=time;; *both*) S=both;; esac
      timeout 1500 $PY dream_nas.py --verify_cfg "verified/$tag.cfg" --scope $S --device cuda --epochs 90 \
          --data data --out "verified/$tag" > "verified/$tag.log" 2>&1
      touch "verified/$tag.done"
      MEAN=$($PY -c "import json;s=json.load(open('verified/$tag/verify.json'));g=[s[k]['blend_gain'] for k in s];print('%.5f'%(sum(g)/len(g)))" 2>/dev/null || echo nan)
      echo "$(date +%H:%M) $tag scope=$S mean_gain=$MEAN reward=$R" >> $SUM
    fi
  done < /tmp/top3.txt
  G=$(grep -h '^gen ' g_*.log c_*.log 2>/dev/null | wc -l)
  BEST=$($PY -c "
import json,glob
rows=[]
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]): rows.append((e.get('best_reward',-9),q.split('/')[-2]))
rows.sort(reverse=True); print('%+.4f %s'%rows[0] if rows else 'none')" 2>/dev/null)
  echo "$(date +%H:%M) STATUS gens=$G best_reward=$BEST workers=$(pgrep -fc dream_nas.py) gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)" >> STATUS.log
  sleep 600
done