import json
from pathlib import Path
jobs = json.loads(Path(r'D:\AI+钢铁\work\repro\joblist_stage2.json').read_text(encoding='utf-8'))
for j in jobs:
    o=Path(j['orig']); n=Path(j['out'])
    if not o.exists(): print('NO-ORIG', j['round'][-24:], j['job']); continue
    a=json.loads(o.read_text(encoding='utf-8')) if n.exists() else {}
    b=json.loads(n.read_text(encoding='utf-8')) if n.exists() else {}
    if a.get('status')!='completed':
        print('ORIG-FAILED  %-40s %-6s %-28s orig=%s new=%s' % (j['round'][-38:], j['fold'], j['job'], a.get('status'), b.get('status')))
