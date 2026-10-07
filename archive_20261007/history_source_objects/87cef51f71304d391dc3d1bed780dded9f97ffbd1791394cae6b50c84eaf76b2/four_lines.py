"""Four parallel research lines (run: python four_lines.py A|A2|B|C).
A  = Iron bagging (32x bootstrap 80%, geometric aggregation, 50% blend with the strong Iron parent)
A2 = Iron bagging (64x bootstrap, arithmetic aggregation, 50% blend)
B  = Iron cross-target propagation: iron_new = iron_parent*(T_new/T_old)^1.5, 50% blend (V16 mechanism)
C  = level-constrained training: loss += level_lambda*|mean(pred)-mean(target)|/scale (patched ext recipe)
All scored on the 3 dev folds against the true parent (Iron: V20Y pipeline; Time: six-seed mean)."""
import os, sys, json, time, importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
sys.path.insert(0, r"Z:\driver")
from _common import load_all, t_of, REPO
Z = Path("Z:/"); LINE = sys.argv[1] if len(sys.argv) > 1 else "A"
LOGF = Z/"logs"/("four_%s.out.txt" % LINE)
def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m); print(s, flush=True)
    with LOGF.open('a', encoding='utf-8') as fh: fh.write(s+'\n')
X, names, Y, parent_t, cover, folds, n = load_all()
y_time = Y[:, 1]; y_iron = Y[:, 0]
FL = ("dev0","dev1","dev2")
B6 = [("base", s) for s in (260927,260928,260931,260932,260933,260934)]
P_TIME = {f: np.stack([t_of(t, s, f) for t, s in B6]).mean(0) for f in FL}
# strong iron parent for every row (V20Y pipeline, spout_no merged, column 0 = iron)
def iron_parent_all():
    import pandas as pd, joblib
    sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import v20y_model  # noqa
    df = pd.read_csv(REPO/'work/v20y_final_20260926/data/train_features.csv', encoding='utf-8-sig')
    sm = pd.read_csv(REPO/'work/v20y_final_20260926/data/train_samples.csv', encoding='utf-8-sig')
    df = df.merge(sm[['sample_id','spout_no']], on='sample_id', how='left')
    pr = np.asarray(joblib.load(REPO/'work/v20y_final_20260926/models/pipeline.joblib').predict(df))
    col = 0 if np.mean(np.abs(pr[:,0]-y_iron)) <= np.mean(np.abs(pr[:,1]-y_iron)) else 1
    return pr[:, col]
if LINE in ("A", "A2"):
    from sklearn.ensemble import HistGradientBoostingRegressor
    base = iron_parent_all()
    nb = 32 if LINE == "A" else 64
    seeds = [262100 + i for i in range(3)]
    allf = []
    for f in FL:
        tr = np.asarray(folds[f]['train']); va = np.asarray(folds[f]['valid'])
        preds = []
        for b in range(nb):
            rng = np.random.RandomState(9000 + b)
            sel = rng.choice(len(tr), int(0.8*len(tr)), replace=True)
            m = HistGradientBoostingRegressor(loss='absolute_error', max_iter=200, learning_rate=0.06, random_state=7)
            m.fit(X[tr][sel], y_iron[tr][sel]); preds.append(m.predict(X[va]))
        P = np.stack(preds)
        bag = np.exp(np.mean(np.log(np.maximum(P, 1e-6)), axis=0)) if LINE == "A" else P.mean(0)
        final = 0.5*base[va] + 0.5*bag
        wb = np.abs(y_iron[va]-base[va]).sum()/y_iron[va].sum()
        wf = np.abs(y_iron[va]-final).sum()/y_iron[va].sum()
        allf.append((f, float(wb), float(wf), float((wf-wb)/wb*100)))
    for f, wb, wf, rel in allf:
        say('%s fold %s: parent WMAPE %.6f -> bagged %.6f  (%+.2f%%)' % (LINE, f, wb, wf, rel))
    say('%s pooled relative change %+.2f%%  -> implied score delta %+.4f' % (LINE, np.mean([a[3] for a in allf]), -50*0.035057*np.mean([a[3] for a in allf])/100))
elif LINE == "B":
    base = iron_parent_all()
    # improved time = level-neutral pool augmentation at w=0.7, alpha=0.5 (same recipe as T2W07)
    mem = json.loads((Z/'research'/'lineUnion'/'T5_union29_kit'/'model'/'members.json').read_text(encoding='utf-8'))
    sc = []
    for m in mem:
        pm = np.full(n, np.nan)
        for f in FL:
            a = t_of(m['tag'], m['seed'], f)
            if a is not None: pm[np.asarray(folds[f]['valid'])] = a
        v = np.isfinite(pm[cover]).all()
        sc.append((float(np.abs(pm[cover]-y_time[cover]).mean()) if v else 9e9, m))
    sc.sort(key=lambda t: t[0]); pick = sc[:16]
    with np.load(Z/'research'/'lineUnion'/'T5_union29_kit'/'model'/'mdv2_time.npz') as z: mdv2 = z['base_time']
    res = []
    for f in FL:
        va = np.asarray(folds[f]['valid'])
        P = P_TIME[f]
        pool = np.mean([t_of(m['tag'], m['seed'], f) for _, m in pick], axis=0)
        T_new = 0.5*(0.7*mdv2[va] + 0.3*P) + 0.5*pool
        T_new = T_new - (T_new.mean() - P.mean())
        ratio = np.maximum(T_new, 1e-6) / np.maximum(P, 1e-6)
        iron_new = base[va]*np.power(ratio, 1.5)
        final = 0.5*base[va] + 0.5*iron_new
        wb = np.abs(y_iron[va]-base[va]).sum()/y_iron[va].sum()
        wf = np.abs(y_iron[va]-final).sum()/y_iron[va].sum()
        res.append((f, float(wb), float(wf), float((wf-wb)/wb*100)))
    for f, wb, wf, rel in res: say('B fold %s: iron WMAPE %.6f -> propagated %.6f (%+.2f%%)' % (f, wb, wf, rel))
    say('B pooled relative %+.2f%% -> implied score delta %+.4f' % (np.mean([r[3] for r in res]), -50*0.035057*np.mean([r[3] for r in res])/100))
elif LINE == "C":
    ext = Path(r"Z:\research\dist_ext\distribution_ext.py"); t = ext.read_text(encoding='utf-8')
    if 'level_lambda' not in t:
        t = t.replace("        median_loss = torch.mean(torch.abs(median - target) / ls)\n",
                      "        median_loss = torch.mean(torch.abs(median - target) / ls)\n"
                      "        try:\n            median_loss = median_loss + float(p.get('level_lambda', 0.0))*torch.abs(median.mean()-target.mean())/ls.mean()\n        except Exception:\n            pass\n", 1)
        ext.write_text(t, encoding='utf-8'); print('patched ext with level_lambda', flush=True)
    D = importlib.util.spec_from_file_location('distext', ext); M = importlib.util.module_from_spec(D); D.loader.exec_module(M)
    sys.path.insert(0, str(REPO/'work/v20y_final_20260926')); import core
    frames = core.read_train(REPO/'work/v20y_final_20260926/data'); NAMES = list(core.ALL_FEATURES)
    Xi = frames[NAMES].to_numpy(float)
    BASE = json.loads((REPO/'work/structural_dream_20260927_r03_submission/CANDIDATES.json').read_text(encoding='utf-8'))[0]['recipe']
    try: M.DEFAULTS['level_lambda'] = 0.0
    except Exception: pass
    for lam in (0.5, 1.0, 2.0):
        ds = []
        for f in FL:
            tr = np.asarray(folds[f]['train']); va = np.asarray(folds[f]['valid'])
            cfg = dict(BASE); cfg['level_lambda'] = lam
            try:
                pred, meta = M.fit_predict(cfg, Xi[tr], Y[tr], Xi[va], seed=262200, feature_names=NAMES)
                a = np.asarray(pred); tt = a[:, 1] if a.ndim > 1 and a.shape[1] > 1 else a.ravel()
                ds.append(float((np.abs(y_time[va]-tt) - np.abs(y_time[va]-P_TIME[f])).mean()))
            except Exception as e:
                ds.append(float('nan')); say('C lambda=%.1f fold %s ERR %s' % (lam, f, str(e)[:80]))
        say('C level_lambda=%.1f  per-fold %s  pooled %+.5f s' % (lam, ['%+.4f' % d for d in ds], float(np.nanmean(ds))))
    say('C done')
