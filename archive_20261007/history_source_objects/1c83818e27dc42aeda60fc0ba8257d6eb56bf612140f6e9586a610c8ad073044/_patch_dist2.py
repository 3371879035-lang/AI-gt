from pathlib import Path
p = Path(r"Z:\research\dist_ext\distribution_ext.py"); t = p.read_text(encoding="utf-8")
# allow a new mode that uses the *configured* quantiles (new task world), not the hard-coded [.1,.5,.9]
a = 'if p["mode"] not in ("median_mae", "auxiliary_quantiles", "huber"):'
b = 'if p["mode"] not in ("median_mae", "auxiliary_quantiles", "huber", "aux_pinball"):'
assert a in t; t = t.replace(a, b, 1)
c = 'if p["mode"] == "auxiliary_quantiles" and p["aux_weight"] <= 0:'
d = 'if p["mode"] in ("auxiliary_quantiles", "aux_pinball") and p["aux_weight"] <= 0:'
assert c in t; t = t.replace(c, d, 1)
e = '        if not isinstance(p["quantiles"], (list, tuple)) or list(p["quantiles"]) != [.1, .5, .9]:\n            raise ValueError("This mechanism comparison fixes quantiles to [0.1, 0.5, 0.9]")\n        p["quantiles"] = [.1, .5, .9]'
f = '        if p["mode"] == "auxiliary_quantiles":\n            if not isinstance(p["quantiles"], (list, tuple)) or list(p["quantiles"]) != [.1, .5, .9]:\n                raise ValueError("auxiliary_quantiles fixes quantiles to [0.1, 0.5, 0.9]")\n            p["quantiles"] = [.1, .5, .9]\n        elif p["mode"] == "aux_pinball":\n            q = list(p["quantiles"])\n            if len(q) != 3 or not (q[1] == 0.5) or not (0 < q[0] < 0.5 < q[2] < 1):\n                raise ValueError("aux_pinball needs three quantiles centred on 0.5")\n            p["quantiles"] = [float(q[0]), 0.5, float(q[2])]'
assert e in t; t = t.replace(e, f, 1)
# auxiliary flag + qlevels must honour the configured quantiles
g = '    auxiliary = p["mode"] == "auxiliary_quantiles"'
h = '    auxiliary = p["mode"] in ("auxiliary_quantiles", "aux_pinball")'
assert g in t; t = t.replace(g, h, 1)
i = '    qlevels = torch.tensor([.1, .9], dtype=torch.float32)'
j = '    qlevels = torch.tensor([p["quantiles"][0], p["quantiles"][2]], dtype=torch.float32)'
assert i in t; t = t.replace(i, j, 1)
p.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True); print("extended: aux_pinball world added + compiled")
