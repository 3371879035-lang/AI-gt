import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
R = Path(r'D:\AI+钢铁\repro_repo')
jobs=[]
for f in ('joblist_stage.json','joblist_stage2.json','joblist_stage3.json'):
    p=Path(r'D:\AI+钢铁\work\repro')/f
    if p.exists(): jobs += json.loads(p.read_text(encoding='utf-8'))
CUT = datetime.fromisoformat('2026-09-27T13:00:00+08:00')
def frozen(roundname):
    for fold in (R/'work'/roundname/'runs').glob('*'):
        for n in ('BATCH.json','PROTOCOL.json'):
            q=fold/n
            if q.exists():
                d=json.loads(q.read_text(encoding='utf-8'))
                ts=d.get('frozen_at') or d.get('created_at')
                if ts: return datetime.fromisoformat(ts.replace('Z','+00:00'))
    return None
cache={}
pre={}; post={}
for j in jobs:
    rn=j['round']
    if rn not in cache: cache[rn]=frozen(rn)
    t=cache[rn]
    (post if (t is not None and t>=CUT) else pre)[rn] = (post if (t is not None and t>=CUT) else pre).get(rn,0)+1
print('=== 我复现过的 job，按各轮 frozen_at 划分（cutoff = 2026-09-27 13:00 +08:00）===')
print('--- 13:00 之前（不属于"下午后"） ---')
tot=0
for k,v in sorted(pre.items(), key=lambda kv: cache[kv[0]] or CUT):
    print('   %-48s %3d jobs   frozen=%s' % (k, v, cache[k].astimezone(timezone(timedelta(hours=8))).strftime('%m-%d %H:%M')))
    tot+=v
print('   小计 = %d' % tot)
print('--- 13:00 之后（属于"下午后"） ---')
tot2=0
for k,v in sorted(post.items(), key=lambda kv: cache[kv[0]]):
    print('   %-48s %3d jobs   frozen=%s' % (k, v, cache[k].astimezone(timezone(timedelta(hours=8))).strftime('%m-%d %H:%M')))
    tot2+=v
print('   小计 = %d' % tot2)
print()
print('=== 有归档逐 job 证据、但我没跑的轮次（缺 queue/ 或我没纳入） ===')
for rd in sorted((R/'work').iterdir()):
    if not rd.is_dir(): continue
    res=list(rd.rglob('jobs/*/result.json'))
    if not res: continue
    if rd.name in cache: continue
    print('   %-48s result.json=%d' % (rd.name, len(res)))
