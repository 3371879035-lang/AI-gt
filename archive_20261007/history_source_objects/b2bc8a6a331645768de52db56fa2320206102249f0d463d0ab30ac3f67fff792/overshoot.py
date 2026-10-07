"""Local overshoot test with REAL labels: does extrapolating past the strong iron model along an improving
direction keep helping, or overshoot? Step size matched to the historical direction (mean|d| = 0.542 kg)."""
import os, sys, json, time, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of, REPO
Z = Path("Z:/"); LOGF = Z/"logs"/"overshoot.out.txt"
def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
X, names, Y, parent_t, cover, folds, n = load_all()
y_iron = Y[:, 0]; FL = ("dev0","dev1","dev2")
import pandas as pd, joblib
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import v20y_model  # noqa
df = pd.read_csv(REPO/'work/v20y_final_20260926/data/train_features.csv', encoding='utf-8-sig')
sm = pd.read_csv(REPO/'work/v20y_final_20260926/data/train_samples.csv', encoding='utf-8-sig')
df = df.merge(sm[['sample_id','spout_no']], on='sample_id', how='left')
pr = np.asarray(joblib.load(REPO/'work/v20y_final_20260926/models/pipeline.joblib').predict(df))
col = 0 if np.mean(np.abs(pr[:,0]-y_iron)) <= np.mean(np.abs(pr[:,1]-y_iron)) else 1
STRONG = pr[:, col]
from sklearn.ensemble import HistGradientBoostingRegressor
say('overshoot test: strong = V20Y pipeline; weak = HGB(all features); step scaled to mean|d| = 0.542 kg')
for f in FL:
    tr = np.asarray(folds[f]['train']); va = np.asarray(folds[f]['valid'])
    m = HistGradientBoostingRegressor(loss='absolute_error', max_iter=200, learning_rate=0.06, random_state=7)
    m.fit(X[tr], y_iron[tr]); weak = m.predict(X[va])
    strong = STRONG[va]; yi = y_iron[va]
    d = strong - weak
    scale = 0.542 / max(np.mean(np.abs(d)), 1e-9)
    d = d*scale
    wb = np.abs(yi-strong).sum()/yi.sum()
    out = []
    for k in (1.0, 1.5, 2.5, 3.5, 4.0):
        cand = strong + (k-1.0)*d
        w = np.abs(yi-cand).sum()/yi.sum()
        out.append('k=%.1f %.6f (%+.2f%%)' % (k, w, (w-wb)/wb*100))
    say('%s parent %.6f | ' % (f, wb) + ' | '.join(out))
say('overshoot done')
