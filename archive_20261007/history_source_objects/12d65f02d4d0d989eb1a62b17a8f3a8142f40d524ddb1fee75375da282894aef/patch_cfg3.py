from pathlib import Path
p = Path(r"Z:\driver\train_cfg.py"); t = p.read_text(encoding="utf-8")
old = '    "c14": {"inner_fraction": 0.25},\n}'
new = ('    "c14": {"inner_fraction": 0.25},\n'
       '    "d1": {"weight_decay": 0.01},\n'
       '    "d2": {"width": 24},\n'
       '    "d3": {"depth": 3},\n'
       '    "d4": {"aux_weight": 0.35},\n'
       '    "d5": {"learning_rate": 0.0006},\n'
       '    "d6": {"epochs": 500, "patience": 60},\n}')
if '"d1"' not in t:
    p.write_text(t.replace(old, new), encoding="utf-8"); print("added d1-d6")
else:
    print("already added")
import ast; ast.parse(p.read_text(encoding="utf-8")); print("syntax ok")