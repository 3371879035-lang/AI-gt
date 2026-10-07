from pathlib import Path
p = Path(r"Z:\driver\lineUnion2.py"); t = p.read_text(encoding="utf-8")
old = "MS = [(m['tag'], m['seed']) for m in mem]"
new = ("POOLS = [Z/'research'/'overnight_20260929_new'/'pool', Path('X:/research/overnight_20260929/pool'), Z/'research'/'a4'/'pool', Z/'research'/'a3'/'pool']\n"
       "MS = [(m['tag'], m['seed']) for m in mem if all(any((p/('%s__%s__%s.npz' % (m['tag'], m['seed'], f))).exists() for p in POOLS) for f in ('dev0','dev1','dev2'))]\n"
       "print('variant test on members =', len(MS), flush=True)")
assert old in t
p.write_text(t.replace(old, new, 1), encoding="utf-8"); print("lineUnion2 patched")
