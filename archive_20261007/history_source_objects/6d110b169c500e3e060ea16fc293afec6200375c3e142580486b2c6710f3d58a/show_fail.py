import json, glob
from pathlib import Path
S = Path(r'D:\AI+钢铁\repro_repo\_stage')
seen=set()
for p in sorted(S.rglob('jobs/*/result.json')):
    d=json.loads(p.read_text(encoding='utf-8'))
    if d.get('status')!='completed':
        key=(p.parts[len(S.parts)+1], d.get('error','')[:120])
        if key in seen: continue
        seen.add(key)
        print('---', '/'.join(p.parts[len(S.parts):]))
        print(d.get('error','')[-700:])
        print()
        if len(seen)>=4: break
