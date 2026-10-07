import re, shutil
from pathlib import Path
pristine = Path(r"Z:\repro_repo\work\structural_dream_20260927_r03_confirm\distribution.py")
dst = Path(r"Z:\research\dist_ext\distribution_ext.py")
shutil.copy2(pristine, dst)
t = dst.read_text(encoding="utf-8"); hits = {}
t, n = re.subn(r'if p\["mode"\] not in \("median_mae", "auxiliary_quantiles"\):',
               'if p["mode"] not in ("median_mae", "auxiliary_quantiles", "huber", "aux_pinball"):', t); hits['mode'] = n
t, n = re.subn(r'if p\["mode"\] == "auxiliary_quantiles" and p\["aux_weight"\] <= 0:',
               'if p["mode"] in ("auxiliary_quantiles", "aux_pinball") and p["aux_weight"] <= 0:', t); hits['auxchk'] = n
pat = re.compile(r'(?P<ind>[ \t]*)if not isinstance\(p\["quantiles"\], \(list, tuple\)\) or list\(p\["quantiles"\]\) != \[\.1, \.5, \.9\]:\n'
                 r'(?P=ind)[ \t]*raise ValueError\("[^"]*"\)\n'
                 r'(?P=ind)p\["quantiles"\] = \[\.1, \.5, \.9\]')
def repl(m):
    i = m.group('ind')
    return (i + 'q = list(p["quantiles"])\n' + i + 'if len(q) != 3 or q[1] != 0.5 or not (0 < q[0] < 0.5 < q[2] < 1):\n'
            + i + '    raise ValueError("quantiles must be three values centred on 0.5")\n' + i + 'p["quantiles"] = [float(q[0]), 0.5, float(q[2])]')
t, n = pat.subn(repl, t); hits['quant'] = n
t, n = re.subn(r'auxiliary = p\["mode"\] == "auxiliary_quantiles"', 'auxiliary = p["mode"] in ("auxiliary_quantiles", "aux_pinball")', t); hits['auxflag'] = n
t, n = re.subn(r'qlevels = torch\.tensor\(\[\.1, \.9\], dtype=torch\.float32\)', 'qlevels = torch.tensor([p["quantiles"][0], p["quantiles"][2]], dtype=torch.float32)', t); hits['qlevels'] = n
# huber loss branch
e = "        median_loss = torch.mean(torch.abs(median - target) / ls)\n"
f = ("        if p[\"mode\"] == \"huber\":\n            r = (median - target) / ls\n            dl = 0.5\n"
     "            median_loss = torch.mean(torch.where(torch.abs(r) <= dl, 0.5*r*r, dl*(torch.abs(r)-0.5*dl)))\n"
     "        else:\n            median_loss = torch.mean(torch.abs(median - target) / ls)\n")
t, n = re.subn(re.escape(e), f, t); hits['huber'] = n
dst.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(dst), doraise=True)
print("patched+compiled:", hits)
import importlib.util, sys
s = importlib.util.spec_from_file_location('distext', dst); m = importlib.util.module_from_spec(s); sys.modules['distext'] = m; s.loader.exec_module(m)
print("module loads OK; fit_predict present:", hasattr(m, 'fit_predict'))
