import json, os
from pathlib import Path
W = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work')
REPO = W.parent
cands = ['structural_dream_20260927/runs/batch_00/PROTOCOL.json',
         'structural_dream_20260927_r09_verify/runs/dev0/PROTOCOL.json',
         'structural_dream_20260927_r09_verify/runs/dev1/PROTOCOL.json',
         'structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json',
         'overnight_dream_20260927/runs/night_01/PROTOCOL.json']
for c in cands:
    p = W/c
    print('---', c, 'exists=', p.exists())
    if not p.exists(): continue
    d = json.loads(p.read_text(encoding='utf-8'))
    f = d.get('fold') or {}
    print('   keys:', sorted(d.keys()))
    if f:
        print('   fold:', f.get('fold'), 'train', len(f.get('train') or []), 'valid', len(f.get('valid') or []))
        for k in ('path','source_prediction'):
            if k in f:
                fp = f[k]
                fp = Path(fp) if os.path.isabs(fp) else REPO/fp
                print('   %s -> %s exists=%s' % (k, f[k], fp.exists()))
        print('   valid[:5]', (f.get('valid') or [])[:5])
