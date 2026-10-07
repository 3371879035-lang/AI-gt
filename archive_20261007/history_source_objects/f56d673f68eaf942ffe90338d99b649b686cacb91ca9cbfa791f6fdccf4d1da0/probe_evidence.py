import os
from pathlib import Path
W = Path(r'D:\AI+钢铁\repro_repo\work')
for name in ['agent_dream_20260927_v3','agent_dream_20260927_v4','agent_dream_20260927_v5','agent_dream_20260927_v6','agent_dream_20260927_v7']:
    ev = W/name/'evidence'
    if not ev.is_dir(): continue
    print('===', name)
    for sub in sorted(ev.iterdir()):
        files = [p for p in sub.rglob('*') if p.is_file()]
        kinds = {}
        for f in files: kinds[f.name] = kinds.get(f.name,0)+1
        print('   %-16s files=%3d  %s' % (sub.name, len(files), dict(sorted(kinds.items())[:8])))
        # show one leaf dir
        for p in sorted(sub.rglob('result.json'))[:1]:
            print('        e.g.', p.relative_to(W).as_posix())
