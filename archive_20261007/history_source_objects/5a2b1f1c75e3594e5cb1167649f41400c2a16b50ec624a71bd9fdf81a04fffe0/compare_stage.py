import json
from pathlib import Path
jobs = json.loads(Path(r'D:\AI+钢铁\work\repro\joblist_stage.json').read_text(encoding='utf-8'))
def load(p):
    p = Path(p)
    if not p.exists(): return None
    try: return json.loads(p.read_text(encoding='utf-8'))
    except Exception: return None
exact=[]; near=[]; bad=[]; failed=[]; miss=[]
KEYS=('score','wmape_iron','wmape_time')
for j in jobs:
    a=load(j['out']); b=load(j['orig'])
    if b is None: continue
    if a is None: miss.append(j); continue
    if a.get('status')!='completed':
        failed.append((j, a.get('error','')[:200])); continue
    ra=a.get('raw_metrics') or {}; rb=b.get('raw_metrics') or {}
    if not ra or not rb: bad.append((j,'no raw_metrics')); continue
    d=max(abs(ra[k]-rb[k]) for k in KEYS)
    fa=(a.get('fitted_training_metrics') or {}); fb=(b.get('fitted_training_metrics') or {})
    df=max([abs(fa[k]-fb[k]) for k in KEYS if k in fa and k in fb] or [0.0])
    if d<1e-9 and df<1e-9: exact.append(j)
    elif d<1e-6: near.append((j,d,df))
    else: bad.append((j,'raw maxdiff=%.3e fitted=%.3e'%(d,df)))
print('total compared=%d' % len(jobs))
print('EXACT (bit-identical raw+fitted metrics) = %d' % len(exact))
print('near  (<1e-6)                            = %d' % len(near))
print('mismatch                                 = %d' % len(bad))
print('job failed / error                       = %d' % len(failed))
print('no new result                            = %d' % len(miss))
for j,d,df in near[:10]: print('  NEAR %-28s %-6s %-32s raw=%.2e fit=%.2e' % (j['round'][-26:],j['fold'],j['job'],d,df))
for j,why in bad[:15]: print('  BAD  %-28s %-6s %-32s %s' % (j['round'][-26:],j['fold'],j['job'],why))
for j,err in failed[:10]: print('  FAIL %-28s %-6s %-32s %s' % (j['round'][-26:],j['fold'],j['job'],err.replace(chr(10),' | ')[:160]))
