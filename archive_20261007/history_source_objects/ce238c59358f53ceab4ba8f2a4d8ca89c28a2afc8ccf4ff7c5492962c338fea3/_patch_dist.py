from pathlib import Path
p = Path(r"Z:\research\dist_ext\distribution_ext.py"); t = p.read_text(encoding="utf-8")
# 1) allow the two new modes / one new target scope
a = 'if p["mode"] not in ("median_mae", "auxiliary_quantiles"):'
b = 'if p["mode"] not in ("median_mae", "auxiliary_quantiles", "huber"):'
assert a in t; t = t.replace(a, b, 1)
c = 'if p["target_scope"] not in ("iron", "time", "both"):'
d = 'if p["target_scope"] not in ("iron", "time", "both", "log_time"):'
assert c in t; t = t.replace(c, d, 1)
# 2) huber loss branch
e = "        median_loss = torch.mean(torch.abs(median - target) / ls)\n"
f = ("        if p[\"mode\"] == \"huber\":\n"
     "            r = (median - target) / ls\n"
     "            dl = 0.5\n"
     "            median_loss = torch.mean(torch.where(torch.abs(r) <= dl, 0.5 * r * r, dl * (torch.abs(r) - 0.5 * dl)))\n"
     "        else:\n"
     "            median_loss = torch.mean(torch.abs(median - target) / ls)\n")
assert e in t; t = t.replace(e, f, 1)
p.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True); print("patched+compiled distribution_ext.py")
