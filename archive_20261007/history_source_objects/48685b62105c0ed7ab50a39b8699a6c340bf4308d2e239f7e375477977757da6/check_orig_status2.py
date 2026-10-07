import json
from pathlib import Path
jobs = json.loads(Path(r'D:\AI+钢铁\work\repro\joblist_stage2.json').read_text(encoding='utf-8'))
cnt={}
for j in jobs:
    o=Path(j['orig']); n=Path(j['out'])
    so = json.loads(o.read_text(encoding='utf-8')).get('status') if o.exists() else 'NO_ORIG'
    sn = json.loads(n.read_text(encoding='utf-8')).get('status') if n.exists() else 'NO_NEW'
    cnt[(so,sn)] = cnt.get((so,sn),0)+1
    if so!='completed' or sn!='completed':
        print('%-42s %-6s %-28s orig=%-9s new=%s' % (j['round'][-40:], j['fold'], j['job'], so, sn))
print(); print('status matrix (orig,new):', cnt)
