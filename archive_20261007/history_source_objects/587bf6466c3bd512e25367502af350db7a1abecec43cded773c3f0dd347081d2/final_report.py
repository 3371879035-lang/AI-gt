import json, re
from pathlib import Path
jobs=[]
for f in (r'D:\AI+钢铁\work\repro\joblist_stage.json', r'D:\AI+钢铁\work\repro\joblist_stage2.json'):
    jobs += json.loads(Path(f).read_text(encoding='utf-8'))
KEYS=('score','wmape_iron','wmape_time')
exact=near=bad=0; badlist=[]; nocomp=[]; noorig=[]
per_round={}
for j in jobs:
    o=Path(j['orig']); n=Path(j['out'])
    tag=j['round']
    st=per_round.setdefault(tag, dict(exact=0, other=0))
    if not o.exists(): noorig.append(j); continue
    so=json.loads(o.read_text(encoding='utf-8'))
    if not n.exists():
        nocomp.append((j, 'never-ran', so.get('status'))); st['other']+=1; continue
    sn=json.loads(n.read_text(encoding='utf-8'))
    if sn.get('status')=='failed':
        why=(sn.get('error') or '').strip().splitlines()[-1][:110] if (sn.get('error') or '').strip() else '?'
        nocomp.append((j,'failed',why)); st['other']+=1; continue
    d=max(abs(sn['raw_metrics'][k]-so['raw_metrics'][k]) for k in KEYS)
    fo=so.get('fitted_training_metrics') or {}; fn=sn.get('fitted_training_metrics') or {}
    df=max([abs(fn[k]-fo[k]) for k in KEYS if k in fo and k in fn] or [0.0])
    if d<1e-9 and df<1e-9: exact+=1; st['exact']+=1
    elif d<1e-6: near+=1; st['other']+=1; badlist.append((j,d,df))
    else: bad+=1; st['other']+=1; badlist.append((j,d,df))
print('==== REPRODUCTION RESULT ====')
print('jobs with an archived reference      : %d' % (len(jobs)-len(noorig)))
print('  bit-identical raw+fitted metrics    : %d' % exact)
print('  reproduced within 1e-6              : %d' % near)
print('  mismatch (>1e-6)                    : %d' % bad)
print('  not reproducible (from list below)  : %d' % len(nocomp))
print('jobs without archived reference       : %d' % len(noorig))
print()
print('==== NOT REPRODUCED ====')
for j,kind,why in nocomp:
    print('%-46s %-12s %-28s %-8s %s' % (j['round'], j['fold'], j['job'], kind, str(why)[:95]))
print()
print('==== NO ARCHIVED REFERENCE (deferred/extra queue jobs) ====')
for j in noorig: print('%-46s %-12s %s' % (j['round'], j['fold'], j['job']))
print()
print('==== PER-ROUND ====')
for k in sorted(per_round): print('%-48s exact=%2d other=%2d' % (k, per_round[k]['exact'], per_round[k]['other']))
