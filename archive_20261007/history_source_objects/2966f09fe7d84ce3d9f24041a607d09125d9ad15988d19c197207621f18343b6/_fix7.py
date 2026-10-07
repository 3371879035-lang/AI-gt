from pathlib import Path
p = Path(r"Z:\driver\iron_line.py"); s = p.read_text(encoding="utf-8")
old = "    BASE_ALL = np.asarray(_pipe.predict(_df)).ravel()\n    print(\"BASELINE = V20Y pipeline, shape\", BASE_ALL.shape, flush=True)"
new = '''    _pr = np.asarray(_pipe.predict(_df))
    _truth = np.array([float(r["tap_iron"]) for r in _sm.to_dict("records")])
    if _pr.ndim == 2 and _pr.shape[1] == 2:
        _m0 = float(np.mean(np.abs(_pr[:, 0]-_truth))); _m1 = float(np.mean(np.abs(_pr[:, 1]-_truth)))
        _col = 0 if _m0 <= _m1 else 1
        BASE_ALL = _pr[:, _col].ravel()
        print("BASELINE = V20Y pipeline; iron column %d, MAE %.3f (other col %.3f)" % (_col, min(_m0, _m1), max(_m0, _m1)), flush=True)
    else:
        BASE_ALL = _pr.ravel()
        print("BASELINE = V20Y pipeline single column, shape", BASE_ALL.shape, flush=True)'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True); print("py_compile OK")
