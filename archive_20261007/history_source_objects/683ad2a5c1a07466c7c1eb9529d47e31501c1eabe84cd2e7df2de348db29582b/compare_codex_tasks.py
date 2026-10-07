import json, collections
from pathlib import Path
import numpy as np
REPO = Path(r'D:\AI+钢铁\repro_repo')
ROOT = REPO/'work/repro_all_20260928'
OUT = ROOT/'local_runs'
cat = json.loads((ROOT/'CATALOGUE.json').read_text(encoding='utf-8'))
def find_original(t):
    op = t.get('original_prediction')
    if op:
        p = REPO/op
        if p.exists(): return p
    label = t.get('label','')
    parts = label.split('__')
    if len(parts) >= 3:
        stage, fold = parts[0], parts[1]
        jid = '__'.join(parts[2:])
        cands = [REPO/'work'/stage/'runs'/fold/'jobs'/jid/'prediction.npz']
        for hp in REPO.glob('work/agent_dream_*'):
            for ev in ('evidence',):
                cands += list((hp/ev).glob(f'*/{fold}/jobs/{jid}/prediction.npz'))
        for c in cands:
            if c.exists(): return c
    return None
rows=[]
for t in cat['tasks']:
    k=t['key']; rp=OUT/k/'result.json'; pp=OUT/k/'prediction.npz'
    if not (rp.exists() and pp.exists()): continue
    r=json.loads(rp.read_text(encoding='utf-8'))
    if r.get('status')!='completed': rows.append((t,None,'status='+str(r.get('status')))); continue
    op=find_original(t)
    if op is None: rows.append((t,None,'no_local_original')); continue
    with np.load(pp) as z: new=z['raw']
    with np.load(op) as z: old=z['raw']
    if new.shape!=old.shape: rows.append((t,None,'shape')); continue
    d=np.abs(new-old)
    rows.append((t,dict(bit=bool(np.array_equal(new,old)), max_abs=float(d.max()), mean_abs=float(d.mean())), 'compared'))
ok=[x for x in rows if x[1]]
print('tasks with local result :', len(rows))
print('  compared to an original:', len(ok))
print('  bit-identical          :', sum(1 for _,d,_ in ok if d['bit']))
print('  differing              :', sum(1 for _,d,_ in ok if not d['bit']))
if ok:
    mx=np.array([d['max_abs'] for _,d,_ in ok]); mn=np.array([d['mean_abs'] for _,d,_ in ok])
    print('  max|d|  median %.3g  p90 %.3g  worst %.3g' % (np.median(mx), np.percentile(mx,90), mx.max()))
    print('  mean|d| median %.3g  worst %.3g' % (np.median(mn), mn.max()))
print()
by=collections.defaultdict(lambda:[0,0,0.0])
for t,d,_ in rows:
    if d: 
        s=t['label'].split('__')[0]; by[s][0]+=1; by[s][1]+=d['bit']; by[s][2]=max(by[s][2],d['max_abs'])
print('%-40s %5s %5s %10s' % ('stage','n','bit','max|d|'))
for s in sorted(by): print('%-40s %5d %5d %10.3g' % (s[:40], by[s][0], by[s][1], by[s][2]))
print()
cnt=collections.Counter(w for _,_,w in rows if w!='compared')
print('not compared reasons:', dict(cnt))
