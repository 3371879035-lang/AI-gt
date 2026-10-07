import sys, json
sys.path.insert(0, r"Z:\driver")
from _common import *
Z = Path("Z:/")
kit = Z/"research"/"a4"/"T5_best_r400_kit"/"model"
mem = json.loads((kit/"members.json").read_text(encoding="utf-8"))
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
print("A4 kit members:", len(mem), [ (m["tag"], m["seed"]) for m in mem ])
for f in ("dev0","dev1","dev2"):
    va = np.asarray(folds[f]["valid"])
    P = np.stack([t_of(t,s,f) for t,s in B6]).mean(0)
    C = np.stack([t_of(m["tag"], m["seed"], f) for m in mem]).mean(0)
    d = np.abs(y[va]-C) - np.abs(y[va]-P)
    print("%s: delta=%+.5f  t=%+.2f" % (f, float(d.mean()), float(d.mean()/(d.std(ddof=1)/np.sqrt(len(d))))))
print()
print("driver a4 printed: (-0.02613, -0.02332, -0.00533) with t=(-3.13,-2.72,-0.66)")
