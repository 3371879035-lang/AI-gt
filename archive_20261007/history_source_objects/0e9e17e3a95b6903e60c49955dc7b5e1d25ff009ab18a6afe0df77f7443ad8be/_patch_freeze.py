from pathlib import Path
p = Path(r"Z:\driver\freeze_union.py")
t = p.read_text(encoding="utf-8")
anchor = "OUT = ROOT/'T5_union29_kit'"
add = "POOLS = [Z/'research'/'overnight_20260929_new'/'pool', Path('X:/research/overnight_20260929/pool'), Z/'research'/'a4'/'pool', Z/'research'/'a3'/'pool']\n"
assert anchor in t and "fold-evidence filter" not in t
t = t.replace(anchor, add + anchor, 1)
old = "        if key in seen: continue\n"
new = old + "        if any(not any((p/('%s__%s__%s.npz' % (m['tag'], m['seed'], f2))).exists() for p in POOLS) for f2 in FL): continue  # fold-evidence filter\n"
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("freeze patched:", "fold-evidence filter" in t)
