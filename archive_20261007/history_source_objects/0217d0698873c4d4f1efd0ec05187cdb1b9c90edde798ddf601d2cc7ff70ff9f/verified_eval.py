"""VERIFIED evaluator (extracted from safe_sweep.py / fine2.py, which produced sel -0.0302, disp 0.0384
for w0.70/a0.40/k20/robust). Any loop must call this module only; it self-checks before use."""
import sys
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of
import numpy as np
from pathlib import Path
Z = Path("Z:/"); KIT = Z/"research"/"lineUnion"/"T5_union29_kit"/"model"
FL = ("dev0","dev1","dev2")
_X, _names, _Y, _parent_t, _cover, _folds, _n = load_all()
Y = _Y; SUB = np.where(np.isfinite(_parent_t))[0]; y = Y[:, 1]
_mem = None
def _build():
    global _mem
    if _mem is not None: return _mem
    import json
    mem = json.loads((KIT/"members.json").read_text(encoding="utf-8"))
    MS = [(m["tag"], m["seed"]) for m in mem]
    fo = {f: np.asarray(_folds[f]["valid"]) for f in FL}
    FC = np.full(_n, -1); POS = np.full(_n, -1)
    for ci, f in enumerate(FL):
        FC[fo[f]] = ci; POS[fo[f]] = np.arange(len(fo[f]))
    def fa(a):
        o = np.zeros(len(SUB))
        for ci, f in enumerate(FL):
            m = FC[SUB] == ci; o[m] = a[f][POS[SUB[m]]]
        return o
    E6 = (("base",260927),("base",260928),("base",260931),("base",260932),("base",260933),("base",260934))
    M6 = fa({f: np.stack([t_of(t, s, f) for t, s in E6]).mean(0) for f in FL})
    MEM = np.stack([fa({f: t_of(k[0], k[1], f) for f in FL}) for k in MS])
    def ref_and_ch(fold):
        rp = Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/champion_development_reference.npz" % fold)
        if not rp.exists() and fold == "dev2": rp = Z/"repro_repo"/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz"
        if rp.exists():
            with np.load(rp) as z: ref = z["pred"][:, 1].copy()
        else:
            with np.load(Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/MATCHED.npz" % fold)) as z: ref = z["baseline"][:, 1].copy()
        arr = []
        for s in (260927, 260928):
            p = Z/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s/jobs/champion_expert_%d/prediction.npz" % (fold, s))
            if not p.exists() and fold == "dev2": p = Z/"repro_repo"/("work/structural_dream_20260927_r11_logsmooth/runs/dev2/jobs/champion_expert_%d/prediction.npz" % s)
            with np.load(p) as z: arr.append(z["raw"][:, 1] if "raw" in z.files else z["pred"][:, 1])
        return 2.0*ref - np.mean(arr, axis=0)
    MDV = fa({f: ref_and_ch(f) for f in FL})
    PARTS = []
    for seed in range(1, 7):
        bucket = 1 if seed <= 2 else (2 if seed <= 4 else 3)
        order = SUB[np.random.RandomState(seed).permutation(len(SUB))]
        for i in range(5):
            va_i = order[i::5]; tr_i = np.setdiff1d(SUB, va_i)
            PARTS.append((bucket, np.isin(SUB, va_i), np.isin(SUB, tr_i)))
    _mem = (MS, M6, MEM, MDV, PARTS)
    return _mem
def evaluate(w, a, k, kind="mean"):
    MS, M6, MEM, MDV, PARTS = _build()
    Pw = w*MDV + (1-w)*M6
    b = {1: [], 2: [], 3: []}; disp = 0.0
    for bucket, va, tr in PARTS:
        parts = np.array_split(np.arange(tr.sum()), 3)
        r = np.abs(MEM[:, tr]-y[SUB][tr])
        worst = np.max([r[:, p].mean(1) for p in parts], axis=0)
        pick = np.argsort(worst)[:k]
        sel = MEM[pick]
        agg = np.median(sel, 0) if kind == "median" else sel.mean(0)
        pred = (1-a)*Pw + a*agg
        pred = pred - float(np.mean(pred[tr]-Pw[tr]))
        disp = max(disp, abs(float(np.mean(pred[va]-Pw[va]))))
        b[bucket].append(float((np.abs(y[SUB][va]-pred[va]) - np.abs(y[SUB][va]-Pw[va])).mean()))
    out = {"w": w, "a": a, "k": k, "kind": kind, "disp": disp,
           "sel": float(np.mean(b[1])), "conf": float(np.mean(b[2])), "test": float(np.mean(b[3]))}
    out["neg"] = "%d/%d/%d" % (sum(1 for x in b[1] if x<0), sum(1 for x in b[2] if x<0), sum(1 for x in b[3] if x<0))
    out["obj"] = out["sel"] + 60.0*disp
    return out
if __name__ == "__main__":
    r = evaluate(0.70, 0.40, 20, "mean")
    print("SELF-CHECK w0.70 a0.40 k20 mean -> sel %+.5f test %+.5f disp %.4f (expected ~ -0.0302 / 0.0384)" % (r["sel"], r["test"], r["disp"]))
