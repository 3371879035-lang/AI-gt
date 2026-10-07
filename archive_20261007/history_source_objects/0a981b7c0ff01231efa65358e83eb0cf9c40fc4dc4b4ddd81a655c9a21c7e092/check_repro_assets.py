import zipfile, io, numpy as np
from pathlib import Path
G=Path(r'D:\AI+钢铁\work\repro\gh')
# 1) env probe: per-column divergence measured on a DIFFERENT machine (GitHub runner)
z=zipfile.ZipFile(G/'environment_probe.zip')
with np.load(io.BytesIO(z.read('prediction.npz'))) as a:
    new=a['raw']; old=a['original']
d=np.abs(new-old)
print('env-probe (GitHub runner vs original machine), per column:')
print('   iron  col: mean %.4g  max %.4g' % (d[:,0].mean(), d[:,0].max()))
print('   time  col: mean %.4g  max %.4g' % (d[:,1].mean(), d[:,1].max()))
print('   time  col: bit equal =', bool(np.array_equal(new[:,1], old[:,1])))
# 2) pinned source snapshot: does it contain the champion intermediates?
z2=zipfile.ZipFile(G/'pinned_source_33b22b9.zip')
names=z2.namelist()
print()
print('pinned source snapshot: entries=%d' % len(names))
want=['structural_dream_20260927_r03_submission/runs/260927/prediction.npz',
      'structural_dream_20260927_r03_submission/runs/260928/prediction.npz',
      'overnight_dream_20260927/delivery/runs/sparse_half/260929/prediction.npz',
      'structural_dream_20260927_r03_submission/submission/result.csv']
for w in want:
    hit=[n for n in names if n.endswith(w)]
    print('   %-78s %s' % (w, hit[:1] if hit else 'NOT FOUND'))
runs=[n for n in names if '/runs/' in n and n.endswith('.npz')]
res=[n for n in names if n.endswith('result.json')]
print('   npz under runs/: %d   result.json: %d' % (len(runs), len(res)))
print('   sample runs npz:', runs[:4])
