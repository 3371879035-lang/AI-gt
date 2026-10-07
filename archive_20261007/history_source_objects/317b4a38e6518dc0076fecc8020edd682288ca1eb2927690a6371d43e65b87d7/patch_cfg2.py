from pathlib import Path
p = Path(r"Z:\driver\train_cfg.py"); t = p.read_text(encoding="utf-8")
old = '    "c12": {"mode": "auxiliary_quantiles", "aux_weight": 0.2},\n}'
new = '    "c12": {"mode": "auxiliary_quantiles", "aux_weight": 0.2},\n    "c13": {"inner_fraction": 0.35},\n    "c14": {"inner_fraction": 0.25},\n}'
if old in t:
    p.write_text(t.replace(old, new), encoding="utf-8"); print("added c13/c14")
else:
    print("pattern not found")
import ast; ast.parse(p.read_text(encoding="utf-8")); print("syntax ok")