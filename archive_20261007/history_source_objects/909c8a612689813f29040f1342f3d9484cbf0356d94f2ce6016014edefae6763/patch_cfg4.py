from pathlib import Path
p = Path(r"Z:\driver\train_cfg.py"); t = p.read_text(encoding="utf-8")
old = '    "d6": {"epochs": 500, "patience": 60},\n}'
new = ('    "d6": {"epochs": 500, "patience": 60},\n'
       '    "e1": {"inner_fraction": 0.3, "width": 20},\n'
       '    "e2": {"inner_fraction": 0.3, "aux_weight": 0.3},\n'
       '    "e3": {"inner_fraction": 0.3, "epochs": 500},\n'
       '    "e4": {"inner_fraction": 0.3, "patience": 60},\n'
       '    "e5": {"inner_fraction": 0.3, "weight_decay": 0.01},\n'
       '    "e6": {"inner_fraction": 0.3, "batch_size": 512},\n}')
if '"e1"' not in t:
    p.write_text(t.replace(old, new), encoding="utf-8"); print("added e1-e6")
else:
    print("already added")
import ast; ast.parse(p.read_text(encoding="utf-8")); print("syntax ok")