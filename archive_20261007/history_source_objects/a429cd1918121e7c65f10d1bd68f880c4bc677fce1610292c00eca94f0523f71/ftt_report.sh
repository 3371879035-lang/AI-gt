#!/bin/bash
cd /root/autodl-tmp/kit
PY=/root/miniconda3/bin/python
: > ftt_report.log
# 等 6 个 OOF 文件 + 全量预测
while true; do
  n=$(ls fttsv_iron_f0.npy fttsv_iron_f1.npy fttsv_iron_f2.npy fttsv_time_f0.npy fttsv_time_f1.npy fttsv_time_f2.npy 2>/dev/null | wc -l)
  [ "$n" -ge 6 ] && break
  sleep 10
done
echo "[$(date +%H:%M:%S)] 6/6 OOF files ready" >> ftt_report.log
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
        print("%s fold%d: base WMAPE %.5f  FT WMAPE %.5f  gain %+.5f (w=%.2f)"%(tn,f,wm(base,yv),wm(pr,yv),g,w))
    print("SUMMARY %s mean %+.5f min %+.5f ws %s"%(tn,np.mean(gs),np.min(gs),ws))
    out[tn]={'gains':[float(x) for x in gs],'ws':[float(x) for x in ws]}
json.dump(out,open('ftt_gain.json','w'),indent=1)
print("VERDICT", "POSITIVE" if min(out['iron']['gains'])>=0 or min(out['time']['gains'])>=0 else "NEGATIVE")
PYEOF
echo "[$(date +%H:%M:%S)] report done" >> ftt_report.log
