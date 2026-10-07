import zipfile, glob, os
from pathlib import Path
DST = Path(r'C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁')
WORK = DST/'work'
for p in sorted(glob.glob(r'D:\AI+钢铁\archive\research_packages_20260927\*.zip')):
    z = zipfile.ZipFile(p)
    tops = {n.split('/')[0] for n in z.namelist()}
    target = DST if 'work' in tops else WORK
    n = 0
    for m in z.namelist():
        if m.endswith('/'): continue
        out = target/m
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(out,'wb') as dst:
                dst.write(src.read())
            n += 1
        except Exception as e:
            print('  ERR', m, e)
    print('%s -> %s  extracted=%d' % (Path(p).name, target, n))
    z.close()
