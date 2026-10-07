from pathlib import Path
p = Path(r"Z:\driver\iron_line.py"); t = p.read_text(encoding="utf-8")
old = "def baseline_fit(Xtr, ytr, Xva):"
new = '''def pipeline_predict(df):
    import sys as _s, joblib
    _s.path.insert(0, str(REPO/"work/v20y_final_20260926"))
    import v20y_model  # noqa: F401
    pipe = joblib.load(REPO/"work/v20y_final_20260926/models/pipeline.joblib")
    pr = pipe.predict(df)
    return np.asarray(pr)

def baseline_fit(Xtr, ytr, Xva):'''
assert old in t; t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8"); print("iron_line patched for pipeline path")
