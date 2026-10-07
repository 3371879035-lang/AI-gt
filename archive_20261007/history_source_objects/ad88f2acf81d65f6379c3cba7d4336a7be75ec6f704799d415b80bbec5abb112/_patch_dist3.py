import re
from pathlib import Path
src = Path(r"Z:\research\dist_ext\distribution_ext.py"); t = src.read_text(encoding="utf-8")
hits = {}
# 1) mode whitelist
t2, n1 = re.subn(r'if p\["mode"\] not in \("median_mae", "auxiliary_quantiles", "huber"\):',
                 'if p["mode"] not in ("median_mae", "auxiliary_quantiles", "huber", "aux_pinball"):', t)
hits['mode_whitelist'] = n1
# 2) aux_weight check
t3, n2 = re.subn(r'if p\["mode"\] == "auxiliary_quantiles" and p\["aux_weight"\] <= 0:',
                 'if p["mode"] in ("auxiliary_quantiles", "aux_pinball") and p["aux_weight"] <= 0:', t2)
hits['aux_check'] = n2
# 3) relax the hard-coded quantile block (find it by its error text)
pat = re.compile(r'if not isinstance\(p\["quantiles"\][^\n]*\n\s*raise ValueError\("This mechanism comparison fixes quantiles[^\n]*\n\s*p\["quantiles"\] = \[\.1, \.5, \.9\]')
t4, n3 = pat.subn('q = list(p["quantiles"])\n        if len(q) != 3 or q[1] != 0.5 or not (0 < q[0] < 0.5 < q[2] < 1):\n            raise ValueError("quantiles must be three values centred on 0.5")\n        p["quantiles"] = [float(q[0]), 0.5, float(q[2])]', t3)
hits['quantile_block'] = n3
# 4) auxiliary flag + qlevels honour the configured quantiles
t5, n4 = re.subn(r'auxiliary = p\["mode"\] == "auxiliary_quantiles"',
                 'auxiliary = p["mode"] in ("auxiliary_quantiles", "aux_pinball")', t4)
hits['auxiliary_flag'] = n4
t6, n5 = re.subn(r'qlevels = torch\.tensor\(\[\.1, \.9\], dtype=torch\.float32\)',
                 'qlevels = torch.tensor([p["quantiles"][0], p["quantiles"][2]], dtype=torch.float32)', t5)
hits['qlevels'] = n5
src.write_text(t6, encoding="utf-8")
import py_compile; py_compile.compile(str(src), doraise=True)
print("patch hits:", hits)
