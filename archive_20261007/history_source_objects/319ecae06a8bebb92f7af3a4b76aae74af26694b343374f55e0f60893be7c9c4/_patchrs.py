from pathlib import Path
p = Path(r"Z:\driver\overnight_rs.py"); t = p.read_text(encoding="utf-8")
old = '''            corr = fit_spline(X[tr], np.log(y[tr]), X[va], mut["pressure"], mut["pairs"], mut["nk"])
            w = mut["w"]
            T = np.exp((1-w)*np.log(parent[va]) + w*corr)'''
new = '''            resid = np.log(y[tr]) - np.log(parent[tr])
            pred = fit_spline(X[tr], resid, X[va], mut["pressure"], mut["pairs"], mut["nk"])
            w = mut["w"]
            T = parent[va]*np.exp(w*pred)'''
assert old in t; t = t.replace(old, new, 1)
t = t.replace('mut["w"] = float(rng.choice([0.05, 0.1, 0.15, 0.2, 0.3]))', 'x')
t = t.replace('[0.05, 0.1, 0.15, 0.2, 0.3]', '[0.2, 0.4, 0.6, 0.8, 1.0]')
t = t.replace('for w in (0.2, 0.3)]', 'for w in (0.4, 0.8)]')
p.write_text(t, encoding="utf-8"); print("patched to residual form:", "resid = np.log(y[tr]) - np.log(parent[tr])" in t)
