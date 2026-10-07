from pathlib import Path
import ast
t = Path(r'Z:/driver/lineD.py').read_text(encoding='utf-8-sig')
t = t.replace("rows = rng.choice(tr_idx, size=int(0.85*len(tr_idx)), replace=False)", "rows = rng.choice(tr_idx, size=int(0.90*len(tr_idx)), replace=True)")
t = t.replace("pick = set(core6) | set(rng.choice(rest, size=2, replace=False))", "pick = set(NAMES)")
t = t.replace("ROOT = Z/'research'/'lineD'", "ROOT = Z/'research'/'lineD2'")
t = t.replace("lineD_history", "lineD2_history")
ast.parse(t)
Path(r'Z:/driver/lineD2.py').write_text(t, encoding='utf-8')
print('lineD2 written: row-only bagging (90% bootstrap, all 10 features)')
