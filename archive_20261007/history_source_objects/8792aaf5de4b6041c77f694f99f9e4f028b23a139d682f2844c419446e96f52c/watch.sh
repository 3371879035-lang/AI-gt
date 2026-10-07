#!/bin/bash
# auto-watcher: pick best config, verify on 3 folds (same epochs as search), export test preds
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
mkdir -p verified
while true; do
  $PY - <<'PYEOF' > /tmp/best.txt
import json,glob
rows=[]
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    try: d=json.load(open(q))
    except Exception: continue
    d0=json.dumps(d.get('space',{}))
    for e in d.get('log',[]):
        r=e.get('best_reward',-9)
        if r>-9: rows.append((r,q.split('/')[-2],json.dumps(e['best']['cfg'],sort_keys=True)))
rows.sort(reverse=True)
if rows:
    r,q,c=rows[0]
    print(r); print(q); print(c)
PYEOF
  R=$(sed -n 1p /tmp/best.txt); Q=$(sed -n 2p /tmp/best.txt); C=$(sed -n 3p /tmp/best.txt)
  tag=$(echo "$Q" | tr -d ' \n')
  if [ -n "$R" ] && [ ! -f "verified/$tag.done" ]; then
    echo "$C" > verified/$tag.cfg
    S=iron; case "$Q" in *time*) S=time;; *both*) S=both;; esac
    echo "[$(date +%H:%M)] verifying $Q reward=$R scope=$S" >> WATCH.log
    timeout 900 $PY dream_nas.py --verify_cfg verified/$tag.cfg --scope $S --device cuda --epochs 90 \
        --data data --out verified/$tag >> WATCH.log 2>&1
    touch verified/$tag.done
    echo "[$(date +%H:%M)] done $tag" >> WATCH.log
  fi
  sleep 600
done