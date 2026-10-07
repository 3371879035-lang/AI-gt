#!/bin/bash
cd /root/autodl-tmp/kit
echo "workers: gpu=$(pgrep -fc 'device cuda') cpu=$(pgrep -fc 'device cpu')   gpu_util: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
echo "gens(logged): $(grep -h '^gen ' g_*.log c_*.log 2>/dev/null | wc -l)   tracebacks: $(grep -l Traceback g_*.log c_*.log 2>/dev/null | wc -l)"
/root/miniconda3/bin/python - <<'PYEOF'
import json,glob
rows=[]
for pat in ('/root/autodl-tmp/kit/g_*/dream_nas_log.json','/root/autodl-tmp/kit/c_*/dream_nas_log.json'):
    for q in glob.glob(pat):
        try: d=json.load(open(q))
        except Exception: continue
        for e in d.get('log',[]):
            rows.append((e.get('best_reward',-9),q.split('/')[-2],json.dumps(e['best']['cfg'])[:160]))
rows.sort(reverse=True); seen=set(); n=0
for r,q,c in rows:
    if c in seen: continue
    seen.add(c); print("%+.4f %-14s %s"%(r,q,c)); n+=1
    if n>=4: break
if n==0: print("(no fresh generations yet)")
PYEOF