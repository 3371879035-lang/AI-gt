from pathlib import Path
p = Path(r"Z:\driver\shape_stack2.py"); t = p.read_text(encoding="utf-8")
t = t.replace("fc = np.full(n, -1)\nfor ci, f in enumerate(FL): fc[fo[f]] = ci",
              "fc = np.full(n, -1); POS = np.full(n, -1)\nfor ci, f in enumerate(FL):\n    fc[fo[f]] = ci; POS[fo[f]] = np.arange(len(fo[f]))")
t = t.replace("m = fc[SUB] == ci; o[m] = a[f][np.searchsorted(fo[f], SUB[m])]",
              "m = fc[SUB] == ci; o[m] = a[f][POS[SUB[m]]]")
p.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True); print("index mapping fixed")
