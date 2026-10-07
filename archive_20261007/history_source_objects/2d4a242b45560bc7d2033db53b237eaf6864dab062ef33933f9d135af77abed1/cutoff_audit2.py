import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
R = Path(r'D:\AI+钢铁\repro_repo')
CST = timezone(timedelta(hours=8))
jobs=[]
for f in ('joblist_stage.json','joblist_stage2.json','joblist_stage3.json'):
    p=Path(r'D:\AI+钢铁\work\repro')/f
    if p.exists(): jobs += json.loads(p.read_text(encoding='utf-8'))
CUT = datetime.fromisoformat('2026-09-27T13:00:00+08:00')
def frozen(roundname):
    for fold in sorted((R/'work'/roundname/'runs').glob('*')):
        for n in ('BATCH.json','PROTOCOL.json'):
            q=fold/n
            if q.exists():
                d=json.loads(q.read_text(encoding='utf-8'))
                ts=d.get('frozen_at') or d.get('created_at')
                if ts: return datetime.fromisoformat(ts.replace('Z','+00:00'))
    return None
cache={}
for j in jobs:
    if j['round'] not in cache: cache[j['round']]=frozen(j['round'])
pre={}; post={}; unk={}
for j in jobs:
    rn=j['round']; t=cache[rn]
    d = unk if t is None else (post if t>=CUT else pre)
    d[rn]=d.get(rn,0)+1
def show(d, title):
    print(title); tot=0
    for k,v in sorted(d.items(), key=lambda kv: (cache[kv[0]] or CUT)):
        ts = cache[k].astimezone(CST).strftime('%m-%d %H:%M') if cache[k] else '?'
        print('   %-50s %3d   frozen=%s' % (k, v, ts)); tot+=v
    print('   小计 = %d' % tot); return tot
a=show(pre,'--- 13:00 之前（不是"下午后"） ---')
b=show(post,'--- 13:00 之后（是"下午后"） ---')
c=show(unk,'--- 无冻结时间 ---')
print('总计 = %d（前 %d / 后 %d / 无 %d）' % (len(jobs),a,b,c))
print()
print('=== 有逐 job 归档、但我没纳入复现的轮次 ===')
for rd in sorted((R/'work').iterdir()):
    if not rd.is_dir(): continue
    res=list(rd.rglob('jobs/*/result.json'))
    if not res: continue
    name=rd.name
    if name in cache: continue
    q=len(list(rd.rglob('queue/*.json')))
    print('   %-50s result.json=%3d queue=%3d' % (name, len(res), q))
