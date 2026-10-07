import json, re
from pathlib import Path
S = Path(r'D:\AI+钢铁\repro_repo\_stage')
groups={}
for p in sorted(S.rglob('jobs/*/result.json')):
    try: d=json.loads(p.read_text(encoding='utf-8'))
    except Exception: continue
    if d.get('status')=='completed': continue
    err=d.get('error','') or ''
    last=[l for l in err.strip().splitlines() if l.strip()][-1] if err.strip() else 'no-error-text'
    key=re.sub(r"[0-9]+","N",last)[:150]
    groups.setdefault(key,[]).append('/'.join(p.parts[len(S.parts):]))
for k,v in sorted(groups.items(), key=lambda kv:-len(kv[1])):
    print('%3d  %s' % (len(v), k))
    print('       e.g.', v[0])
