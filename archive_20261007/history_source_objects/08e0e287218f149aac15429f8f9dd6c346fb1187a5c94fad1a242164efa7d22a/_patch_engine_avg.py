from pathlib import Path
p = Path(r"Z:\driver\dream_engine.py"); t = p.read_text(encoding="utf-8")
old = """    def fit(f):
        cfg = dict(BASE); cfg.update(mut)
        tr = np.asarray(FOLDS[f]['train']); va = np.asarray(FOLDS[f]['valid'])
        try:
            pred, meta = D.fit_predict(cfg, X[tr], Y[tr], X[va], seed=seed, feature_names=NAMES)
            a = np.asarray(pred); return f, (a[:, 1] if a.ndim > 1 and a.shape[1] > 1 else a.ravel())
        except Exception as e:
            return f, ('ERR ' + str(e)[:60])"""
new = """    def fit(f):
        cfg = dict(BASE); cfg.update(mut)
        tr = np.asarray(FOLDS[f]['train']); va = np.asarray(FOLDS[f]['valid'])
        acc, n = None, 0
        for ds in (0, 137):          # two-seed averaging INSIDE each world (member-level variance reduction)
            try:
                pred, meta = D.fit_predict(cfg, X[tr], Y[tr], X[va], seed=seed + ds, feature_names=NAMES)
                a = np.asarray(pred); v = a[:, 1] if a.ndim > 1 and a.shape[1] > 1 else a.ravel()
                acc = v if acc is None else acc + v; n += 1
            except Exception as e:
                last = str(e)[:60]
        if n == 0:
            return f, ('ERR ' + str(last))
        return f, (acc / n)"""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True); print("engine patched: 2-seed averaging per world")
