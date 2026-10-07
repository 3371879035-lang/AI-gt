import json, os
from pathlib import Path
W = Path(r'D:\AI+钢铁\repro_repo\work')
for name in ['agent_dream_20260927_v3','agent_dream_20260927_v4','agent_dream_20260927_v5','agent_dream_20260927_v6','agent_dream_20260927_v7','smooth_dream_20260927','feedback_dream_20260927']:
    d = W/name
    if not d.exists(): print(name,'missing'); continue
    runs=0; res=[]; 
    for p in d.rglob('result.json'):
        runs+=1; res.append(str(p.relative_to(d)))
    print('=== %-28s result.json=%d' % (name, runs))
    for r in res[:6]: print('     ', r)
    scripts = sorted(p.name for p in d.glob('*.py'))
    print('      scripts:', scripts[:12])
