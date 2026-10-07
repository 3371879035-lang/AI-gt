#!/bin/bash
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
mkdir -p verified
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
    i=$((i+1)); tag="${Q}_t${i}"
    if [ -n "$C" ] && [ ! -f "verified/$tag.done" ]; then
      echo "$C" > "verified/$tag.cfg"
      S=iron; case "$Q" in *time*) S=time;; *both*) S=both;; esac
      echo "[$(date +%H:%M)] verify $tag reward=$R scope=$S" >> WATCH.log
      timeout 800 $PY dream_nas.py --verify_cfg "verified/$tag.cfg" --scope $S --device cuda --epochs 90 \
          --data data --out "verified/$tag" >> WATCH.log 2>&1
      touch "verified/$tag.done"
    fi
  done < /tmp/top3.txt
  echo "[$(date +%H:%M)] cycle done; verified=$(ls verified/*.done 2>/dev/null | wc -l)" >> WATCH.log
  sleep 600
done