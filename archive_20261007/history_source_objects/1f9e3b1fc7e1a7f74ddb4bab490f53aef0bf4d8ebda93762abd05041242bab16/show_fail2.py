import json
from pathlib import Path
S = Path(r'D:\AI+钢铁\repro_repo\_stage')
seen=set()
for p in sorted(S.rglob('jobs/*/result.json')):
    d=json.loads(p.read_text(encoding='utf-8'))
    if d.get('status')!='completed':
        err=d.get('error','')
        key=(p.parts[len(S.parts)+1], err[-90:])
        if key in seen: continue
        seen.add(key)
        print('---','/'.join(p.parts[len(S.parts):]))
        print(err[-450:]); print()
        if len(seen)>=3: break
