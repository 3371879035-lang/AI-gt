from pathlib import Path
p = Path(r"Z:\driver\train_cfg.py")
t = p.read_text(encoding="utf-8")
old = 'D = load("distc", CODE/"distribution.py")'
new = 'D = load("distc", Path(r"Z:\\driver\\distribution_x.py"))'
if old in t:
    t = t.replace(old, new, 1)
    p.write_text(t, encoding="utf-8")
    print("patched")
else:
    print("anchor missing:", [l for l in t.splitlines() if "D = load" in l])
import ast; ast.parse(p.read_text(encoding="utf-8")); print("syntax ok")