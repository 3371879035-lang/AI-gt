from pathlib import Path
p = Path(r"Z:\driver\iron_line.py"); s = p.read_text(encoding="utf-8")
start = s.index("try:\n    import pandas as pd")
end = s.index("except Exception as _e:")
block = '''try:
    import pandas as pd, joblib, sys as _sys
    _sys.path.insert(0, str(REPO/"work/v20y_final_20260926"))
    import v20y_model  # noqa: F401
    _df = pd.read_csv(REPO/"work/v20y_final_20260926/data/train_features.csv", encoding="utf-8-sig")
    _sm = pd.read_csv(REPO/"work/v20y_final_20260926/data/train_samples.csv", encoding="utf-8-sig")
    _df = _df.merge(_sm[["sample_id", "spout_no"]], on="sample_id", how="left")
    _pipe = joblib.load(REPO/"work/v20y_final_20260926/models/pipeline.joblib")
    BASE_ALL = np.asarray(_pipe.predict(_df)).ravel()
    print("BASELINE = V20Y pipeline, shape", BASE_ALL.shape, flush=True)
'''
s = s[:start] + block + s[end:]
p.write_text(s, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True)
print("py_compile OK")
