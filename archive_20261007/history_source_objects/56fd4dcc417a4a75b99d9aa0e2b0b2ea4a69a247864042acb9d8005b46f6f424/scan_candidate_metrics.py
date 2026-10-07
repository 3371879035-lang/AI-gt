import numpy as np, json, re
from pathlib import Path
root=Path(r'D:\AI+钢铁2\research\20261001_until20\artifacts')
rows=[]
for p in root.rglob('*.npz'):
 try:
  z=np.load(p,allow_pickle=True)
  if not all(k in z for k in ('pred','truth','parent','valid_idx')): continue
  pred=z['pred'].astype(float); truth=z['truth'].astype(float); par=z['parent'].astype(float)
  w=lambda a: np.abs(a-truth).sum(0)/np.abs(truth).sum(0)
  wp, wc=w(par), w(pred); g=wp-wc
  rows.append({'name':p.parent.name,'file':str(p),'fold':len(pred),'gi':float(g[0]),'gt':float(g[1]),'score':float(100-50*wc.sum())})
 except: pass
# group by method name
from collections import defaultdict
g=defaultdict(list)
for r in rows:g[r['name']].append(r)
out=[]
for name,rs in g.items():
 if len(rs)!=3: continue
 rs=sorted(rs,key=lambda x:x['file'])
 # order by dev fold name in path
 order=[]
 for f in ('dev0','dev1','dev2'):
  q=[r for r in rs if f in r['file']]
  if q: order+=q
 if len(order)!=3: continue
 out.append((sum(x['gi'] for x in order)/3,sum(x['gt'] for x in order)/3,all(x['gi']>0 and x['gt']>0 for x in order),name,[(round(x['gi'],7),round(x['gt'],7)) for x in order]))
for x in sorted(out,reverse=True)[:80]: print(x)
print('both positive methods',sum(x[2] for x in out))
