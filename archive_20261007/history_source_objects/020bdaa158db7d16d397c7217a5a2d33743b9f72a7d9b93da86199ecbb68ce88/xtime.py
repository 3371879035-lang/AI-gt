"""Cross-target TIME member: append the (predicted) iron quantity as an extra input feature and train the real
recipe for time. New structure: the time head is conditioned on the iron level. Scored on the 3 dev folds."""
import os, sys, json, time, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of, REPO
Z = Path("Z:/"); LOGF = Z/"logs"/"xtime.out.txt"
def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
def load_mod(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load_mod('dist', REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
frames = core.read_train(REPO/'work/v20y_final_20260926/data'); NAMES = list(core.ALL_FEATURES)
X = frames[NAMES].to_numpy(float); Y = frames[['tap_iron','tap_time_len']].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
import pandas as pd, joblib
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import v20y_model  # noqa
df = pd.read_csv(REPO/'work/v20y_final_20260926/data/train_features.csv', encoding='utf-8-sig')
sm = pd.read_csv(REPO/'work/v20y_final_20260926/data/train_samples.csv', encoding='utf-8-sig')
pr = np.asarray(joblib.load(REPO/'work/v20y_final_20260926/models/pipeline.joblib').predict(df.merge(sm[["sample_id","spout_no"]], on="sample_id", how="left")))
col = 0 if np.mean(np.abs(pr[:,0]-Y[:,0])) <= np.mean(np.abs(pr[:,1]-Y[:,0])) else 1
iron_pred = pr[:, col]
FEAT = np.column_stack([X, iron_pred]); FNAMES = NAMES + ['iron_pred']
FOLDS = {}
for f, src in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
               ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
               ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json')):
    FOLDS[f] = json.loads((REPO/src).read_text(encoding='utf-8'))['fold']
B6 = [('base', s) for s in (260927,260928,260931,260932,260933,260934)]
CFG = dict(BASE); CFG['input_features'] = list(BASE['input_features']) + ['iron_pred']
if __name__ == '__main__':
    ds = []
    for f in ('dev0','dev1','dev2'):
        tr = np.asarray(FOLDS[f]['train']); va = np.asarray(FOLDS[f]['valid'])
        try:
            pred, meta = D.fit_predict(dict(CFG), FEAT[tr], Y[tr], FEAT[va], seed=263001, feature_names=FNAMES)
            a = np.asarray(pred); tt = a[:, 1] if a.ndim > 1 and a.shape[1] > 1 else a.ravel()
            P = np.stack([t_of(t, s, f) for t, s in B6]).mean(0)
            d = float((np.abs(Y[va,1]-tt) - np.abs(Y[va,1]-P)).mean()); ds.append(d)
            say('xtime fold %s delta %+.5f s' % (f, d))
        except Exception as e:
            say('xtime fold %s ERR %s' % (f, str(e)[:100])); ds.append(float('nan'))
    say('xtime pooled %+.5f s  helps %d/3' % (float(np.nanmean(ds)), sum(1 for d in ds if d < 0)))
    say('xtime done')
