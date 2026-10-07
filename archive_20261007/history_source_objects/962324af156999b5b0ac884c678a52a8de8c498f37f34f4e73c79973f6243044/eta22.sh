#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
# 发现: fit_ftt 默认 device='cpu' → 三个折全在拿CPU硬算(110ms/step), 而GPU空着。
# 全部改为 CUDA 重跑三折(并行), 同时让 OOF 协议与 ftt_full(已是cuda) 完全一致。
for p in $(pgrep -f "ftt_save.py fttsv|ftt_fold.py fttsv|ftt_report.sh"); do kill $p 2>/dev/null; done
sleep 2
pkill -f "fttwatch2.sh" 2>/dev/null
$PY - <<'PYEOF'
src=open('ftt_fold.py').read()
a="def fit_ftt(Xtr,Ytr,seed=0,epochs=300,d=64,layers=3,device='cpu'):"
b="def fit_ftt(Xtr,Ytr,seed=0,epochs=300,d=64,layers=3,device='cuda'):"
c="def pred_ftt(m,mu,sd,Xq,device='cpu'):"
d2="def pred_ftt(m,mu,sd,Xq,device='cuda'):"
assert a in src and c in src
src=src.replace(a,b).replace(c,d2)
open('ftt_gpu.py','w').write(src)
print("ftt_gpu.py ok")
PYEOF
$PY -c "import ast;ast.parse(open('ftt_gpu.py').read());print('syntax OK')"
grep -n "device='cuda'" ftt_gpu.py | head -3
: > relflag
for f in 0 1 2; do
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_THREADS=4 setsid nohup $PY -u ftt_gpu.py fttsv $f > nf_fttg_$f.log 2>&1 < /dev/null &
done
sleep 3
echo "gpu folds alive: $(pgrep -fc 'ftt_gpu.py')"
# 重挂报告 watcher: 要求6个文件都比 relflag 新
cat > ftt_report2.sh <<'W'
#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
: > ftt_report.log
while true; do
  n=0
  for tn in iron time; do for f in 0 1 2; do
    fn=fttsv_${tn}_f${f}.npy
    [ "$fn" -nt relflag ] && n=$((n+1))
  done; done
  [ "$n" -ge 6 ] && break
  sleep 8
done
echo "[$(date +%H:%M:%S)] 6/6 fresh OOF files ready" >> ftt_report.log
$PY - >> ftt_report.log 2>&1 <<'PYEOF'
import numpy as np, json
z=np.load('data/yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
out={}
for ti,tn in ((0,'iron'),(1,'time')):
    gs=[]; ws=[]
    for f in range(3):
        base=folds['dev%d_base'%f][:,ti]; yv=folds['dev%d_y'%f][:,ti]
        pr=np.load('fttsv_%s_f%d.npy'%(tn,f))[:,ti]
        c=pr-(pr.mean()-base.mean())
        pairs=[(wm(base,yv)-wm((1-w)*base+w*c,yv),w) for w in (0.05,0.1,0.2,0.3,0.5,0.8)]
        g,w=max(pairs); gs.append(g); ws.append(w)
        print("%s fold%d: inc %.5f FT %.5f gain %+.5f (w=%.2f)"%(tn,f,wm(base,yv),wm(pr,yv),g,w))
    print("SUMMARY %s mean %+.5f min %+.5f ws %s"%(tn,np.mean(gs),np.min(gs),ws))
    out[tn]={'gains':[float(x) for x in gs],'ws':[float(x) for x in ws]}
json.dump(out,open('ftt_gain.json','w'),indent=1)
print("VERDICT", "POSITIVE" if (min(out['iron']['gains'])>=0 or min(out['time']['gains'])>=0) else "NEGATIVE")
PYEOF
echo "[$(date +%H:%M:%S)] report done" >> ftt_report.log
W
chmod +x ftt_report2.sh
setsid nohup bash ftt_report2.sh >/dev/null 2>&1 < /dev/null &
sleep 2
echo "report2 alive: $(pgrep -fc ftt_report2.sh)"
echo; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; date +%H:%M:%S