#!/bin/bash
# LIVE CONTROLLER (learned policy deployed): every cycle ->
#   rank workers by RECENT reward trend; kill the bottom half; relaunch:
#   60% mutated clones of top-recent configs, 40% fresh (keeps exploration alive)
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2
CYC=0
while true; do
  CYC=$((CYC+1))
  $PY - <<'PYEOF' > /tmp/ctl.json
import json,glob,os
ws=[]
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    n=q.split('/')[-2]
    if not (n.startswith(('u_','uc_','v_','w_'))): continue
    try: d=json.load(open(q))
    except Exception: continue
    lg=d.get('log',[])
    if not lg: continue
    recent=[e.get('best_reward',-9) for e in lg[-3:]]
    ws.append({'worker':n,'recent':recent,'last':lg[-1].get('best_reward',-9),
               'n':len(lg),'cfg':json.dumps(lg[-1]['best']['cfg'],sort_keys=True)})
ws.sort(key=lambda w:(-sum(w['recent'])/len(w['recent'])))
out={'top':ws[:8],'n':len(ws)}
print(json.dumps(out))
PYEOF
  TOP=$($PY -c "import json;d=json.load(open('/tmp/ctl.json'));print(json.dumps(d['top']))")
  N=$($PY -c "import json;print(json.load(open('/tmp/ctl.json'))['n'])")
  echo "[$(date +%H:%M)] cycle $CYC: workers with logs=$N" >> ctl.log
  # kill bottom half of search workers (keep tree-RSI + watcher)
  W=$(pgrep -f "dream_nas.py" | head -n -20)
  [ -n "$W" ] && kill $W 2>/dev/null
  sleep 2
  # relaunch: clones of top-recent configs (60%) + fresh (40%)
  $PY - <<'PYEOF' > /tmp/relaunch.txt
import json
d=json.load(open('/tmp/ctl.json')); t=d['top']
for i in range(24):
    if t and i%5<3:
        src=t[i%len(t)]
        print("%s|%s"%(src['worker'],src['cfg']))
    else:
        print("|")
PYEOF
  i=0
  while IFS='|' read -r SRC CFG; do
    i=$((i+1)); m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
    out="w_${sc}_${CYC}_${i}"
    if [ -n "$CFG" ]; then echo "$CFG" > ${out}.seedcfg; fi
    setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 3 \
       --search_folds dev0 --out $out --seed $((50000+CYC*100+i)) --epochs 90 > $out.log 2>&1 < /dev/null &
  done < /tmp/relaunch.txt
  echo "[$(date +%H:%M)] relaunched 24; dream=$(pgrep -fc dream_nas.py)" >> ctl.log
  sleep 900
done