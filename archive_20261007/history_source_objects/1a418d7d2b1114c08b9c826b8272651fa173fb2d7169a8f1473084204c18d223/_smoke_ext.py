import sys, json, time, importlib.util
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of, REPO
import numpy as np
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load('distext', r"Z:\research\dist_ext\distribution_ext.py")
sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
frames = core.read_train(REPO/'work/v20y_final_20260926/data'); NAMES = list(core.ALL_FEATURES)
X = frames[NAMES].to_numpy(float); Y = frames[['tap_iron','tap_time_len']].to_numpy(float)
BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
F = json.loads((REPO/'work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json').read_text(encoding='utf-8'))['fold']
tr = np.asarray(F['train']); va = np.asarray(F['valid'])
B6 = [('base', s) for s in (260927,260928,260931,260932,260933,260934)]
P = np.stack([t_of(t, s, 'dev0') for t, s in B6]).mean(0)
y = Y[va, 1]
for tag, mut in (('huber', {'mode': 'huber'}), ('logtime', {'target_scope': 'log_time'})):
    cfg = dict(BASE); cfg.update(mut)
    t0 = time.time()
    try:
        if tag == 'logtime':
            cfg['target_scope'] = 'time'
            Y2 = Y.copy(); Y2[:, 1] = np.log(Y2[:, 1])
            pred, meta = D.fit_predict(cfg, X[tr], Y2[tr], X[va], seed=260991, feature_names=NAMES)
            a = np.asarray(pred).copy()
            if a.ndim == 2 and a.shape[1] > 1: a[:, 1] = np.exp(a[:, 1])
            else: a = np.exp(a)
        else:
            pred, meta = D.fit_predict(cfg, X[tr], Y[tr], X[va], seed=260991, feature_names=NAMES)
            a = np.asarray(pred)
        tt = a[:, 1] if a.ndim > 1 and a.shape[1] > 1 else a.ravel()
        d = np.abs(y - tt) - np.abs(y - P)
        print("%-8s smoke OK in %.0fs  fold-delta vs parent = %+.4f s" % (tag, time.time()-t0, float(d.mean())))
    except Exception as e:
        print("%-8s FAILED: %s" % (tag, str(e)[:140]))
