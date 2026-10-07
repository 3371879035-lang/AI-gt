import json
from pathlib import Path
import numpy as np
ROOT = [p for p in Path(r'X:\AI_release').iterdir() if p.is_dir() and p.name.endswith('\u961f\u957f\u59d3\u540d')][0]
NEEDLES = ['X:\\', 'X:/', 'D:\\', 'D:/', 'C:\\Users', '/mnt/', 'T2_code_submission', 'AI+', chr(0x94a2)+chr(0x94c1)]
print('--- 1) absolute path / stale reference leakage ---')
hits = 0
for p in sorted(ROOT.rglob('*')):
    if not p.is_file() or p.suffix.lower() not in ('.py', '.md', '.txt', '.json', '.yml'):
        continue
    t = p.read_text(encoding='utf-8', errors='replace')
    rel = str(p.relative_to(ROOT))
    for n in NEEDLES:
        if n in t:
            print('   %-52s contains %r' % (rel[:52], n)); hits += 1
print('   total:', hits)
print()
print('--- 2) npz integrity ---')
for p in sorted(ROOT.rglob('*.npz')):
    with np.load(p) as z:
        info = {k: (tuple(z[k].shape), str(z[k].dtype)) for k in z.files}
    print('   %-44s %s' % (str(p.relative_to(ROOT))[:44], info))
print()
print('--- 3) manifests: stale entries ---')
for p in sorted(ROOT.rglob('MANIFEST.json')):
    d = json.loads(p.read_text(encoding='utf-8'))
    files = d.get('files', {})
    stale = [k for k in files if not (ROOT/k).exists()]
    print('   %-40s entries=%d stale=%d' % (str(p.relative_to(ROOT))[:40], len(files), len(stale)))
    for s in stale[:4]: print('        STALE:', s)
print()
print('--- 4) file inventory ---')
n = 0; tot = 0
for p in sorted(ROOT.rglob('*')):
    if p.is_file():
        n += 1; tot += p.stat().st_size
        if p.stat().st_size < 50: print('   TINY:', str(p.relative_to(ROOT)), p.stat().st_size)
print('   files=%d  total=%.1f KB' % (n, tot/1024))
