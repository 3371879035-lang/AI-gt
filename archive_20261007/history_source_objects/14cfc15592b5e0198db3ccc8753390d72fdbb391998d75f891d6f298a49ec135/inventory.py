import zipfile, os, glob, json, collections
from pathlib import Path
zips = sorted(glob.glob(r'D:\AI+钢铁\archive\research_packages_20260927\*.zip'))
for p in sorted(glob.glob(r'D:\AI+钢铁\archive\codex-massdream-v2\**\*.zip')): zips.append(p)
for p in zips:
    z = zipfile.ZipFile(p)
    names = z.namelist()
    rounds = collections.Counter()
    nres = 0; npred = 0
    for n in names:
        if n.startswith('work/') and n.count('/')>=2:
            rounds[n.split('/')[1]] += 1
        if n.endswith('/result.json'): nres += 1
        if n.endswith('prediction.npz'): npred += 1
    print('%-70s files=%4d result.json=%4d prediction.npz=%4d' % (os.path.basename(p), len(names), nres, npred))
    for r,c in sorted(rounds.items()): print('      ', r, c)
    z.close()
