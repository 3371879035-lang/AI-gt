#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
# learned params from GRPO-on-replay
KILL=0.40; CLONE=0.30; MUT=0.20
cat > live_ctl2.sh <<'EOS'
#!/bin/bash
cd /root/autodl-tmp/kit || exit 1
PY=/root/miniconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2
CYC=0
while true; do
  CYC=$((CYC+1))
  $PY - <<'PYEOF' > /tmp/ctl.json
import json,glob
ws=[]
for q in glob.glob('/root/autodl-tmp/kit/*/dream_nas_log.json'):
    n=q.split('/')[-2]
    if not n.startswith(('u_','uc_','v_','w_','x_')): continue
    try: d=json.load(open(q))
    except Exception: continue
    lg=d.get('log',[])
    if len(lg)<1: continue
    recent=[e.get('best_reward',-9) for e in lg[-3:]]
    ws.append({'worker':n,'recent':recent,'n':len(lg),'cfg':json.dumps(lg[-1]['best']['cfg'],sort_keys=True)})
ws.sort(key=lambda w:-(sum(w['recent'])/len(w['recent'])))
print(json.dumps({'top':ws[:8],'n':len(ws)}))
PYEOF
  N=$($PY -c "import json;print(json.load(open('/tmp/ctl.json'))['n'])")
  # learned kill_frac=0.40 -> drop bottom 40% of logged workers
  W=$(pgrep -f "dream_nas.py" | head -n -12)
  [ -n "$W" ] && kill $W 2>/dev/null
  sleep 2
  $PY - <<'PYEOF' > /tmp/relaunch.txt
import json,random
d=json.load(open('/tmp/ctl.json')); t=d['top']; rng=random.Random()
for i in range(28):
    # learned clone_frac=0.30 -> 30% clones of top-recent, 70% new directions
    if t and rng.random()<0.30:
        src=t[i%len(t)]; print("%s|%s"%(src['worker'],src['cfg']))
    else:
        print("|")
PYEOF
  i=0
  while IFS='|' read -r SRC CFG; do
    i=$((i+1)); m=$((i % 4)); case $m in 0|1) sc=iron;; 2) sc=time;; 3) sc=both;; esac
    out="x_${sc}_${CYC}_${i}"
    if [ -n "$CFG" ]; then echo "$CFG" > ${out}.seedcfg; fi
    setsid nohup $PY dream_nas.py --scope $sc --iters 100000 --batch 12 --device cuda --hrs 3 \
       --search_folds dev0 --out $out --seed $((60000+CYC*100+i)) --epochs 90 > $out.log 2>&1 < /dev/null &
  done < /tmp/relaunch.txt
  echo "[$(date +%H:%M)] cycle $CYC (learned: kill=.40 clone=.30 mut=.20) logs=$N dream=$(pgrep -fc dream_nas.py)" >> ctl2.log
  sleep 900
done
EOS
pkill -f live_ctl.sh; sleep 2
setsid nohup bash live_ctl2.sh > live_ctl2.out 2>&1 < /dev/null &
sleep 25
echo "live_ctl2=$(pgrep -fc live_ctl2.sh)"; tail -2 ctl2.log 2>/dev/null; echo "dream=$(pgrep -fc dream_nas.py)"