import json
from pathlib import Path
import numpy as np
Z = Path("Z:/")
# official receipts: time WMAPE (iron separate); mean time ~126.37 s
MT = 126.3738
off = {
 "T2":            0.034711,
 "W07b":          0.034684,
 "k35+W07b":      0.034684,
 "k35+T2":        0.034711,
 "narrow_c41":    0.034809,
 "deep_c238":     0.034964,
}
# local fold-space shape delta (vs parent) from the engine/gate ledgers, and per-partition max level
loc = {}
j = json.loads((Z/"research"/"dream_engine"/"final_confirm.json").read_text(encoding="utf-8"))
for r in j:
    loc[r["world"]] = {"seed6_mean": r["seed6_mean"], "level": r["level"]}
gate = {}
gf = Z/"research"/"dream_engine"/"gate_ledger.jsonl"
if gf.exists():
    for ln in gf.read_text(encoding="utf-8").splitlines():
        try: r = json.loads(ln)
        except Exception: continue
        gate[r["world"]] = r
rows = []
for name, key in (("W07b","W07b"), ("narrow_c41","narrow_c41"), ("deep_c238","deep_c238")):
    L = loc.get(key, {}); G = gate.get(key, {})
    shape = G.get("sel", L.get("seed6_mean", None))
    lvl = L.get("level", None)
    rows.append((name, shape, lvl, off[key]))
print("%-12s %12s %10s %12s %12s" % ("candidate","local_shape","level","off_wmape","dMAE_s"))
data = []
for name, shape, lvl, w in rows:
    dmae = (w - off["T2"])*MT
    print("%-12s %12s %10s %12s %+12.5f" % (name, ("%+.4f"%shape) if shape is not None else "-", ("%.4f"%lvl) if lvl is not None else "-", w, dmae))
    if shape is not None and lvl is not None: data.append((shape, lvl, dmae))
data.append((0.0, 0.0, 0.0))   # T2 as the origin
A = np.array([[s, l, 1.0] for s, l, _ in data]); b = np.array([d for _, _, d in data])
coef, *_ = np.linalg.lstsq(A, b, rcond=None)
print("\nfit: dMAE_official = %.4f*shape + %.4f*level + %.5f   (n=%d)" % (coef[0], coef[1], coef[2], len(data)))
print("implied: level penalty per 0.01 s = %.5f s MAE (%.4f score); shape transfer ratio = %.2f" % (
    coef[1]*0.01, -50*coef[1]*0.01/MT, coef[0]))
# predict the new tickets: local shape for w=0.80,a=0.5,k=20 (from t2dd3 ledger) and their per-partition level
t3 = Z/"research/t2_deep_dive/t2dd3_ledger.jsonl"
best = []
if t3.exists():
    for ln in t3.read_text(encoding="utf-8").splitlines():
        try: r = json.loads(ln)
        except Exception: continue
        best.append((r.get("sel_mean",9), r.get("level",9), r.get("arm",""), r.get("test_mean",9)))
    best.sort()
print("\ntop configs in t2dd3 (by sel):")
for s, l, arm, t in best[:6]:
    print("  %-24s sel %+.5f test %+.5f per-partition level %.4f -> predicted official dMAE %+.5f (%.4f score)" % (
        arm, s, t, l, coef[0]*s + coef[1]*l + coef[2], -50*(coef[0]*s+coef[1]*l+coef[2])/MT))
