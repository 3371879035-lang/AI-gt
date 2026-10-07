from pathlib import Path
p = Path(r"Z:\driver\train_cfg.py")
t = p.read_text(encoding="utf-8")
i = t.index("CFG = {"); j = t.index("}", i)
add = ('\n "c7": {"inner_fraction": 0.1},'
       '\n "c8": {"inner_fraction": 0.3},'
       '\n "c9": {"eval_every": 2, "patience": 20},'
       '\n "c10": {"min_epochs": 150},')
if '"c7"' not in t:
    t = t[:j] + add + t[j:]
    p.write_text(t, encoding="utf-8")
    print("patched")
else:
    print("already patched")
import ast; ast.parse(p.read_text(encoding="utf-8"))
print("syntax ok")