from pathlib import Path
p = Path(r"Z:\driver\train_cfg.py"); t = p.read_text(encoding="utf-8")
old = '    "c14": {"inner_fraction": 0.25},'
new = ('    "c14": {"inner_fraction": 0.25},\n'
       '    "o1": {"width": 24, "depth": 3, "learning_rate": 0.00030386462911361357, "weight_decay": 0.018579542874669303, "aux_weight": 0.15167817169817954, "batch_size": 256, "epochs": 300, "patience": 60, "min_epochs": 60, "inner_fraction": 0.25597460602734246, "quantiles": [0.05,0.5,0.95]},')
if '"o1"' not in t:
    p.write_text(t.replace(old, new, 1), encoding="utf-8"); print("added o1")
else:
    print("already")
import ast; ast.parse(p.read_text(encoding="utf-8")); print("syntax ok")