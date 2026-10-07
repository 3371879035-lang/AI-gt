"""BOOST world: two-stage residual boosting with the real recipe (a genuine change of learning signal).
Stage 1: train BASE on time. Stage 2: train BASE on the *residual* (time - stage1) using in-fold predictions.
Final = stage1 + stage2 on the held-out rows. Scored vs the six-seed parent on the usual 3 folds."""
import os, sys, json, time, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, r"Z:\driver")
from _common import t_of, REPO
Z = Path("Z:/"); ROOT = Z/"research"/"boost"; ROOT.mkdir(parents=True, exist_ok=True); LOGF = Z/"logs"/"boost_line.out.txt"
def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
frames = core.read_train(REPO/'work/v20y_final_20260926/data'); NAMES = list(core.ALL_FEATURES)
X = frames[NAMES].to_numpy(float); Y = frames[['tap_iron','tap_time_len']].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
FOLDS = {}
for f, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
               ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
               ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[f] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
B6 = [('base', s) for s in (260927,260928,260931,260932,260933,260934)]
def time_of(pred):
    a = np.asarray(pred); return a[:, 1] if a.ndim > 1 and a.shape[1] > 1 else a.ravel()
def run(f, w2):
    tr = np.asarray(FOLDS[f]['train']); va = np.asarray(FOLDS[f]['valid'])
    p1_tr, _ = D.fit_predict(dict(BASE), X[tr], Y[tr], X[tr], seed=262001, feature_names=NAMES)
    p1_va, _ = D.fit_predict(dict(BASE), X[tr], Y[tr], X[va], seed=262001, feature_names=NAMES)
    r_tr = Y[tr].copy(); r_tr[:, 1] = Y[tr, 1] / np.maximum(time_of(p1_tr), 1e-6)   # POSITIVE ratio target (log-space boost)
    p2_va, _ = D.fit_predict(dict(BASE), X[tr], r_tr, X[va], seed=262002, feature_names=NAMES)
    final = time_of(p1_va) * (1.0 + w2*(time_of(p2_va) - 1.0))
    yv = Y[va, 1]; P = np.stack([t_of(t, s, f) for t, s in B6]).mean(0)
    d = np.abs(yv-final) - np.abs(yv-P)
    return float(d.mean()), float(d.mean()/(d.std(ddof=1)/np.sqrt(len(d))))
if __name__ == '__main__':
    for w2 in (1.0, 0.5):
        ds, ts = [], []
        for f in FOLDS:
            d, t = run(f, w2); ds.append(d); ts.append(t)
        say('BOOST w2=%.1f  per-fold %s  pooled %+.5f s  helps %d/3  t %s' % (
            w2, ['%+.4f' % d for d in ds], float(np.mean(ds)), sum(1 for d in ds if d < 0), ['%+.1f' % t for t in ts]))
    say('BOOST done')
