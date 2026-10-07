from pathlib import Path
p = Path(r"Z:\driver\iron_line.py"); t = p.read_text(encoding="utf-8")
anchor = 'say("IRON start'
add = '''BASE_ALL = None
try:
    import pandas as pd, joblib, sys as _s
    _s.path.insert(0, str(REPO/"work/v20y_final_20260926"))
    import v20y_model  # noqa: F401
    _df = pd.read_csv(REPO/"work/v20y_final_20260926/data/train_features.csv", encoding="utf-8-sig")
    _pipe = joblib.load(REPO/"work/v20y_final_20260926/models/pipeline.joblib")
    BASE_ALL = np.asarray(_pipe.predict(_df)).ravel()
    print("BASELINE = V20Y pipeline, shape", BASE_ALL.shape, flush=True)
except Exception as _e:
    print("pipeline unavailable, falling back to HGB:", str(_e)[:160], flush=True)
'''
assert anchor in t and "BASE_ALL = None" not in t
t = t.replace(anchor, add + anchor, 1)
t = t.replace("            base_va, kind = baseline_fit(X[tr], y[tr], X[va])",
              "            base_va, kind = (BASE_ALL[va], 'v20y_pipeline') if BASE_ALL is not None else baseline_fit(X[tr], y[tr], X[va])", 1)
t = t.replace("            base_tr, _ = baseline_fit(X[tr], y[tr], X[tr])",
              "            base_tr = BASE_ALL[tr] if BASE_ALL is not None else baseline_fit(X[tr], y[tr], X[tr])[0]", 1)
p.write_text(t, encoding="utf-8"); print("iron_line wired to true parent")
