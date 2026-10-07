import re, json
from pathlib import Path
import numpy as np
ROOT = [p for p in Path(r'X:\AI_release').iterdir() if p.is_dir() and p.name.endswith('\u961f\u957f\u59d3\u540d')][0]
print('ROOT:', ROOT.name.encode('unicode_escape').decode('ascii'))
print()
print('--- 1) absolute path leakage ---')
pat = re.compile(r'([A-Za-z]:\\\\|[A-Za-z]:\\|/mnt/|\\\\Users\\\\|X:\\\\|D:\\\\')
hits = 0
for p in sorted(ROOT.rglob('*')):
    if not p.is_file() or p.suffix.lower() in ('.npz','.pdf','.docx','.csv'): continue
    t = p.read_text(encoding='utf-8', errors='replace')
    for m in set(pat.findall(t)):
        print('   ', str(p.relative_to(ROOT)).encode('unicode_escape').decode('ascii')[:60], '->', m)
        hits += 1
print('   leaks:', hits)
print()
print('--- 2) npz integrity ---')
for p in sorted(ROOT.rglob('*.npz')):
    with np.load(p) as z:
        info = {k: (z[k].shape, str(z[k].dtype)) for k in z.files}
    print('   %-46s %s' % (str(p.relative_to(ROOT)).encode('unicode_escape').decode('ascii')[:46], info))
print()
print('--- 3) stale manifest check ---')
mf = list(ROOT.rglob('MANIFEST.json'))
for p in mf:
    d = json.loads(p.read_text(encoding='utf-8'))
    files = d.get('files', {})
    bad = [k for k in files if not (ROOT/k).exists()]
    print('   %-40s entries=%d stale=%d' % (str(p.relative_to(ROOT)).encode('unicode_escape').decode('ascii')[:40], len(files), len(bad)))
    for b in bad[:5]: print('        STALE:', b.encode('unicode_escape').decode('ascii'))
print()
print('--- 4) README references old layout? ---')
for name in ('README.md',):
    for p in ROOT.rglob(name):
        t = p.read_text(encoding='utf-8')
        for key in ('T2_code_submission', 'model/experts', 'evidence/submitted_result.csv'):
            print('   %-40s contains %-32s %s' % (str(p.relative_to(ROOT)).encode('unicode_escape').decode('ascii')[:40], key, key in t))
