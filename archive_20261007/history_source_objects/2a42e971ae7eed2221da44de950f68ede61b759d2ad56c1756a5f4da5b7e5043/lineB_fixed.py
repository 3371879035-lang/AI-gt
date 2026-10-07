import sys, json, importlib.util
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of, REPO
import numpy as np
from pathlib import Path
Z = Path("Z:/"); LOGF = Z/"logs"/"lineB_fixed.out.txt"
def say(m):
    import time; s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
X, names, Y, parent_t, cover, folds, n = load_all()
y_time = Y[:, 1]; y_iron = Y[:, 0]; FL = ("dev0","dev1","dev2")
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
P_TIME = {f: np.stack([t_of(t, s, f) for t, s in B6]).mean(0) for f in FL}
# ---- in-fold MDV2 reconstruction (a4.py's formula) ----
def mdv2_dev(fold):
    rp = REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/champion_development_reference.npz"
    if not rp.exists() and fold == "dev2":
        rp = REPO/"work/structural_dream_20260927_r11_logsmooth/runs/dev2/champion_development_reference.npz"
    if rp.exists():
        with np.load(rp) as z: ref = z["pred"][:, 1].copy()
    else:
        with np.load(REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/MATCHED.npz") as z: ref = z["baseline"][:, 1].copy()
    arr = []
    for s in (260927, 260928):
        p = REPO/f"work/agent_dream_20260927_v4/evidence/r19b/{fold}/jobs/champion_expert_{s}/prediction.npz"
        if not p.exists() and fold == "dev2":
            p = REPO/f"work/structural_dream_20260927_r11_logsmooth/runs/dev2/jobs/champion_expert_{s}/prediction.npz"
        with np.load(p) as z: arr.append(z["raw"][:, 1] if "raw" in z.files else z["pred"][:, 1])
    return 2.0*ref - np.mean(arr, axis=0)
MDV = {f: mdv2_dev(f) for f in FL}
# ---- iron parent for all rows ----
import pandas as pd, joblib
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import v20y_model  # noqa
df = pd.read_csv(REPO/'work/v20y_final_20260926/data/train_features.csv', encoding='utf-8-sig')
sm = pd.read_csv(REPO/'work/v20y_final_20260926/data/train_samples.csv', encoding='utf-8-sig')
df = df.merge(sm[['sample_id','spout_no']], on='sample_id', how='left')
pr = np.asarray(joblib.load(REPO/'work/v20y_final_20260926/models/pipeline.joblib').predict(df))
col = 0 if np.mean(np.abs(pr[:,0]-y_iron)) <= np.mean(np.abs(pr[:,1]-y_iron)) else 1
BASE_IRON = pr[:, col]
# ---- candidate time (level-neutral pool augmentation, w=0.7) ----
mem = json.loads((Z/'research'/'lineUnion'/'T5_union29_kit'/'model'/'members.json').read_text(encoding='utf-8'))
sc = []
for m in mem:
    pm = np.full(n, np.nan)
    for f in FL:
        a = t_of(m['tag'], m['seed'], f)
        if a is not None: pm[np.asarray(folds[f]['valid'])] = a
    sc.append((float(np.abs(pm[cover]-y_time[cover]).mean()) if np.isfinite(pm[cover]).all() else 9e9, m))
sc.sort(key=lambda t: t[0]); pick = [m for _, m in sc[:16]]
res = []
for f in FL:
    va = np.asarray(folds[f]['valid']); P = P_TIME[f]
    pool = np.mean([t_of(m['tag'], m['seed'], f) for m in pick], axis=0)
    T_new = 0.5*(0.7*MDV[f] + 0.3*P) + 0.5*pool
    T_new = T_new - (T_new.mean() - P.mean())
    ratio = np.clip(T_new / np.maximum(P, 1e-6), 0.9, 1.1)
    final = 0.5*BASE_IRON[va] + 0.5*BASE_IRON[va]*np.power(ratio, 1.5)
    wb = np.abs(y_iron[va]-BASE_IRON[va]).sum()/y_iron[va].sum()
    wf = np.abs(y_iron[va]-final).sum()/y_iron[va].sum()
    res.append((f, float(wb), float(wf), float((wf-wb)/wb*100)))
for f, wb, wf, rel in res: say('B(fixed) fold %s: iron WMAPE %.6f -> %.6f (%+.2f%%)' % (f, wb, wf, rel))
say('B(fixed) pooled %+.2f%% -> implied score delta %+.4f' % (np.mean([r[3] for r in res]), -50*0.035057*np.mean([r[3] for r in res])/100))
