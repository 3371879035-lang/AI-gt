"""SHAPE-ONLY STACKING (the mechanism the receipts validated): every trained time member contributes only its
zero-mean deviation from the parent; weights fitted on folds; objective = shape - 60*dispersion."""
import json, sys, time, glob
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
import numpy as np
from pathlib import Path
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"; LOGF = Z/"logs"/"shape_stack.out.txt"
def say(m):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), m); print(s, flush=True)
    with LOGF.open("a", encoding="utf-8") as fh: fh.write(s + chr(10))
FL = ("dev0","dev1","dev2")
X, names, Y, parent_t, cover, folds, n = load_all()
y = Y[:, 1]; SUB = np.where(np.isfinite(parent_t))[0]
# --- collect all fold-level time predictions ---
members = {}
mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))
for m in mem:
    key = "pool/%s/%d" % (m["tag"], m["seed"])
    arrs = {}
    for f in FL:
        a = t_of(m["tag"], m["seed"], f)
        if a is not None: arrs[f] = a
    if len(arrs) == 3: members[key] = arrs
for p in glob.glob(str(Z/"research"/"newpool"/"pool") + "/*.npz"):
    nm = Path(p).name.split("__")
    if len(nm) < 3: continue
    tag = nm[0]; fold = nm[2].replace(".npz","")
    if fold not in FL: continue
    members.setdefault("np/%s/%s" % (tag, nm[1]), {})[fold] = np.load(p)["time"]
for p in glob.glob(str(Z/"research"/"dream_worlds"/"pool") + "/*.npz"):
    nm = Path(p).name.split("__")
    if len(nm) < 3: continue
    tag = nm[0]; fold = nm[2].replace(".npz","")
    if fold not in FL: continue
    members.setdefault("dw/%s/%s" % (tag, nm[1]), {})[fold] = np.load(p)["time"]
full = lambda a: np.concatenate([a[f] for f in FL])      # order: dev0,dev1,dev2 valid rows
keys = [k for k, v in members.items() if all(f in v for f in FL)]
say("candidates members with all 3 folds: %d (pool+np+dw)" % len(keys))
# build matrices on the concatenated fold-valid space
ycat = np.concatenate([y[np.asarray(folds[f]["valid"])] for f in FL])
Pcat = np.concatenate([np.stack([t_of(t, s, f) for t, s in (("base",260927),("base",260928),("base",260931),("base",260932),("base",260933),("base",260934))]).mean(0) for f in FL])
M = np.stack([full(members[k]) for k in keys])
SA = np.concatenate([np.full(len(folds[f]["valid"]), i) for i, f in enumerate(FL)])
# zero-mean shape of each member (per fold, then concatenated)
D = np.zeros_like(M)
for i in range(M.shape[0]):
    for ci in range(3):
        m = SA == ci
        D[i, m] = (M[i, m] - M[i, m].mean()) - (Pcat[m] - Pcat[m].mean())
# greedy shape-only stacking on the concatenated dev folds (weights -> MAE), dispersion checked per fold
best = {"score": 9e9, "w": None, "sel": None}
w = np.zeros(len(keys))
cur = Pcat.copy()
for step in range(12):
    cands = []
    for i in range(len(keys)):
        trial = cur + 0.5*D[i]                       # add one shape with coefficient 0.5 (greedy step)
        mae = np.abs(ycat - trial).mean()
        cands.append((mae, i))
    cands.sort()
    if cands[0][0] >= np.abs(ycat-cur).mean() - 1e-6: break
    cur = cur + 0.5*D[cands[0][1]]; w[cands[0][1]] += 0.5
    # dispersion (max fold mean shift after global neutralisation is zero by construction)
    lv = 0.0
    for ci in range(3):
        m = SA == ci
        seg = cur[m] - (cur - Pcat).mean() - Pcat[m]
        lv = max(lv, abs(float(seg.mean())))
    obj = float(np.abs(ycat-cur).mean() - np.abs(ycat-Pcat).mean()) - 60.0*lv
    say("step %d add %-22s -> pooled delta %+.5f s  disp %.4f  obj %+.5f" % (step, keys[cands[0][1]], float(np.abs(ycat-cur).mean()-np.abs(ycat-Pcat).mean()), lv, obj))
    if obj < best["score"]:
        best = {"score": obj, "w": w.copy(), "sel": float(np.abs(ycat-cur).mean()-np.abs(ycat-Pcat).mean()), "disp": lv}
say("BEST shape-stack: obj %+.5f sel %+.5f disp %.4f | members used: %s" % (best["score"], best["sel"], best["disp"],
     ", ".join("%s:%.1f" % (keys[i], best["w"][i]) for i in range(len(keys)) if best["w"][i] > 0)))
(Z/"research"/"shape_stack_best.json").write_text(json.dumps({"keys": keys, "weights": list(best["w"]), "sel": best["sel"], "disp": best["disp"]}, indent=1), encoding="utf-8")
say("SHAPE STACK done")
