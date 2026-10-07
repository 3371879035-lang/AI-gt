#!/bin/bash
# watcher v3: verify top-3 with 3-seed average, write summary + FLAG when promising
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
    i=$((i+1)); tag="${Q}_v${i}"
    if [ -n "$C" ] && [ ! -f "verified/$tag.done" ]; then
      echo "$C" > "verified/$tag.cfg"
      S=iron; case "$Q" in *time*) S=time;; *both*) S=both;; esac
      timeout 1500 $PY dream_nas.py --verify_cfg "verified/$tag.cfg" --scope $S --device cuda --epochs 90 \
          --data data --out "verified/$tag" > "verified/$tag.log" 2>&1
      touch "verified/$tag.done"
      MEAN=$($PY - <<PYEOF2
import json
try:
    r=json.load(open("verified/$tag/verify.json"))
    g=[r[k]["blend_gain"] for k in r]
    print("%.5f"%sum(g)/len(g))
except Exception as e:
    print("nan")
PYEOF2
)
      echo "$(date +%H:%M) $tag scope=$S mean_gain=$MEAN reward=$R" >> $SUM
      # flag if mean gain is meaningfully positive
      $PY - <<PYEOF3
import json,sys
try:
    r=json.load(open("verified/$tag/verify.json"))
    g=[r[k]["blend_gain"] for k in r]
    m=sum(g)/len(g); mn=min(g)
    if m>0.00005 and mn>-0.00005:
        json.dump({"tag":"$tag","scope":"$S","mean_gain":m,"min_gain":mn,"per_fold":g,"reward":float("$R")},
                  open("verified/FLAG_$tag.json","w"),indent=1)
        open("FLAGGED.txt","a").write("$tag $S mean_gain=%.5f\n"%m)
except Exception: pass
PYEOF3
    fi
  done < /tmp/top3.txt
  sleep 600
done