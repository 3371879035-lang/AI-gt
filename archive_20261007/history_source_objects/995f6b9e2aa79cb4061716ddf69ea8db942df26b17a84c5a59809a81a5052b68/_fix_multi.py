from pathlib import Path
p = Path(r"Z:\driver\multi_loop.py"); t = p.read_text(encoding="utf-8")
old = "MAE_all = np.abs(MEM - y[SUB]).mean(1)\nORDER = np.argsort(MAE_all)"
new = ("# ROBUST member ordering: worst-of-3-subfold MAE over the dev folds (matches the sweeps that found the frontier)\n"
       "worst = []\n"
       "for j in range(MEM.shape[0]):\n"
       "    r = np.abs(MEM[j] - y[SUB])\n"
       "    worst.append(max(float(r[FC[SUB] == 0].mean()), float(r[FC[SUB] == 1].mean()), float(r[FC[SUB] == 2].mean())))\n"
       "ORDER = np.argsort(np.array(worst))")
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True); print("member ordering -> robust (worst-of-3-subfold)")
