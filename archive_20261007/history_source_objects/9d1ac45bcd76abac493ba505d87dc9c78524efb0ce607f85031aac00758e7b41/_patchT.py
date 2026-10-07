from pathlib import Path
p = Path(r"Z:\driver\lineT.py"); t = p.read_text(encoding="utf-8")
old = 'assert cover.all(), ("uncovered rows", int((~cover).sum()))'
new = ('SUB = np.where(cover)[0]\n'
       'print("covered rows for paired protocol: %d / %d (dev folds do not partition the full train set)" % (len(SUB), n), flush=True)')
assert old in t; t = t.replace(old, new, 1)
t = t.replace('order = np.random.RandomState(seed).permutation(n)', 'order = SUB[np.random.RandomState(seed).permutation(len(SUB))]', 1)
t = t.replace('va = order[k::5]; tr = np.setdiff1d(np.arange(n), va, assume_unique=False)',
              'va = order[k::5]; tr = np.setdiff1d(SUB, va, assume_unique=False)', 1)
p.write_text(t, encoding="utf-8"); print("lineT patched")
