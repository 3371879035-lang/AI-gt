import sys, json, numpy as np
sys.path.insert(0, r"Z:\driver")
from _common import REPO, Z, load_all, t_of
SEEDS_OLD = [260927, 260928]
def mdv2_dev(fold):
    ref_path = REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/champion_development_reference.npz"
    if not ref_path.exists() and fold == "dev2":
        ref_path = REPO/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz"
    if ref_path.exists():
        with np.load(ref_path) as z: ref = z["pred"][:, 1].copy()
    else:
        with np.load(REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/MATCHED.npz") as z:
            ref = z["baseline"][:, 1].copy()
    arr = []
    for s in SEEDS_OLD:
        p = REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{s}/prediction.npz"
        if not p.exists() and fold == "dev2":
            p = REPO/f"work/structural_dream_20260927_r11_logsmooth/runs/dev2/jobs/champion_expert_{s}/prediction.npz"
        with np.load(p) as z: arr.append(z["raw"][:, 1] if "raw" in z.files else z["pred"][:, 1])
    return 2.0*ref - np.mean(arr, axis=0)
X, names, Y, parent_t, cover, folds, n = load_all()  # folds is the dict
y = Y[:, 1]
kit = json.loads((Z/"research"/"a4"/"T5_best_r400_kit"/"model"/"members.json").read_text(encoding="utf-8"))
members = [(m["tag"], m["seed"]) for m in kit]
PARENT = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
out = []
for f in ("dev0","dev1","dev2"):
    M = mdv2_dev(f)
    va = np.asarray(folds[f]["valid"]); yy = y[va]
    def pred(ms): return 0.5*M + 0.5*np.mean([t_of(t,s,f) for t,s in ms], axis=0)
    d = np.abs(yy-pred(members)) - np.abs(yy-pred(PARENT))
    out.append((float(d.mean()), float(d.mean()/(d.std(ddof=1)/np.sqrt(len(d))))))
print("kit members recomputed with the driver formula:")
print("  d = (%+.5f, %+.5f, %+.5f)" % tuple(o[0] for o in out))
print("  t = (%+.2f, %+.2f, %+.2f)" % tuple(o[1] for o in out))
print("driver printed: d = (-0.02613, -0.02332, -0.00533)  t = (-3.13, -2.72, -0.66)")
match = all(abs(out[i][0]-v) < 5e-5 for i, v in enumerate((-0.02613, -0.02332, -0.00533)))
print("MATCH:", match)
if match:
    rec = {"what": "A4 fold evidence reproduced with a4.py's own formula",
           "formula": "mdv2_dev = 2*ref - mean(champion_expert_260927,260928); pred = 0.5*mdv2 + 0.5*mean(members)",
           "members": [list(m) for m in members], "deltas": [o[0] for o in out], "tstats": [o[1] for o in out],
           "driver_printed": {"deltas": [-0.02613, -0.02332, -0.00533], "t": [-3.13, -2.72, -0.66]},
           "official_receipt": {"file": "T5_A4_final_322_submission.zip", "time_wmape": 0.034732, "score": 96.5106, "vs_T2": "worse (T2 0.034711 / 96.5116)"},
           "conclusion": "the a4/a5 plateau candidate IS the A4 composition; the |t|>=2 discriminator cell as instantiated by A4 is already spent and lost"}
    (Z/"research"/"a4"/"A4_FOLD_EVIDENCE.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written: Z:\\research\\a4\\A4_FOLD_EVIDENCE.json")
