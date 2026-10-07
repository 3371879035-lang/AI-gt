import json
from pathlib import Path
R=Path(r"D:\AI+钢铁2\research\20261002_until22")
m=json.loads((R/"data/parents_w07/dev0/metadata.json").read_text(encoding="utf-8"))
t=next(q for q in m["fit_trace"] if q["stage"]=="outer_valid")
ident=t["detail"]["outer_fit"]["canonical_fit"]["identity"]
print("dev0 canonical identity:", ident)
print("identity[:24] =", ident[:24])
print("metadata.json 顶层键:", list(m.keys()))
print("fit_trace 条目数:", len(m["fit_trace"]))
import sys
print("fit_idx 长度:", len(t["fit_idx"]), " eval_idx 长度:", len(t["eval_idx"]))
